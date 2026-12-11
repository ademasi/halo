use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, bail};
use clap::Parser;
use halo_hailo::Device;
use halod::Config;
use tokio::sync::{Notify, broadcast};
use tracing::{error, info, warn};

#[derive(Parser)]
#[command(version, about = "Hailo-10H inference server")]
struct Args {
    /// Config file [default: $XDG_CONFIG_HOME/halod/config.json]
    #[arg(long, env = "HALOD_CONFIG")]
    config: Option<PathBuf>,
    /// Use the deterministic fake backend instead of the Hailo device.
    #[arg(long)]
    fake: bool,
    /// Listen address, overriding the config (e.g. 127.0.0.1:0).
    #[arg(long)]
    listen: Option<String>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let (events, _) = broadcast::channel(halod::EVENT_CAPACITY);
    halod::logbus::init(events.clone());

    let path = args.config.unwrap_or_else(Config::default_path);
    let mut cfg = if !path.exists() && args.fake {
        warn!("{} not found, using the built-in default config", path.display());
        Config::default()
    } else {
        Config::load(&path)?
    };
    if let Some(listen) = args.listen {
        cfg.listen = listen;
    }
    if cfg.token.is_empty() {
        if !args.fake {
            bail!(
                "no \"token\" in {}; set one (clients send it as a Bearer token)",
                path.display()
            );
        }
        warn!("no token configured: authentication is disabled (--fake only)");
    }

    // Two halods on the chip can freeze it.
    let _instance = if args.fake { None } else { Some(single_instance()?) };
    let listen = cfg.listen.clone();
    let device = if args.fake {
        halo_hailo::open_fake()
    } else {
        open_hailo_patiently(&listen).await?
    };
    let info = device.info();
    info!(
        "device {} firmware {}{}",
        info.arch,
        info.fw_version,
        if args.fake { " (fake backend)" } else { "" }
    );

    let (app, state) = halod::build(cfg, device.clone(), args.fake, events);
    state.manager.start();

    let listener = tokio::net::TcpListener::bind(&listen)
        .await
        .with_context(|| format!("binding {listen}"))?;
    info!("listening on http://{}", listener.local_addr()?);
    halod::wyoming::start(&state).await?;

    // Close the models first (their requests end aborted), then give SSE
    // clients, which never hang up on their own, 5 s.
    let stopping = Arc::new(Notify::new());
    let signal = {
        let (stopping, manager) = (stopping.clone(), state.manager.clone());
        async move {
            shutdown_signal().await;
            info!("shutting down");
            manager.shutdown(Duration::from_secs(10)).await;
            stopping.notify_one();
        }
    };
    let server =
        axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).with_graceful_shutdown(signal);
    tokio::select! {
        r = server => r?,
        _ = async { stopping.notified().await; tokio::time::sleep(Duration::from_secs(5)).await } => {
            warn!("connections still open 5 s after shutdown, exiting anyway");
        }
        _ = device_lost(device) => {
            // Exit at once: closing models on a lost device only times out.
            error!("lost the connection to the Hailo device; exiting so that a new halod can reopen it");
            std::process::exit(1);
        }
        why = state.manager.recycle_requested() => {
            info!("restarting to free the device ({why}): closing every model");
            state.manager.shutdown(Duration::from_secs(10)).await;
            std::process::exit(halod::manager::EXIT_RECYCLE);
        }
    }
    Ok(())
}

/// Resolves once the device connection is gone for good. Exiting with an
/// error lets systemd (Restart=on-failure) start a halod that works again.
async fn device_lost(device: Arc<dyn Device>) {
    let mut tick = tokio::time::interval(Duration::from_secs(1));
    while !device.lost() {
        tick.tick().await;
    }
}

/// Hold `$XDG_RUNTIME_DIR/halod.lock` for the life of the process; fail if
/// another halod holds it.
fn single_instance() -> anyhow::Result<std::fs::File> {
    use std::io::Write;
    let path = dirs::runtime_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("halod.lock");
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .with_context(|| format!("opening {}", path.display()))?;
    if let Err(e) = file.try_lock() {
        bail!("another halod is running ({} is locked: {e})", path.display());
    }
    file.set_len(0)?;
    writeln!(file, "{}", std::process::id())?;
    Ok(file)
}

/// Waits between attempts at opening the device: right after a halod that
/// wedged the chip exits, opening fails for a while (minutes once, on
/// 2026-10-10). ~5 min in all, then halod exits and systemd tries later.
const OPEN_RETRIES: [u64; 8] = [5, 10, 20, 40, 60, 60, 60, 60];

/// Open the Hailo device, retrying with backoff. Meanwhile a stand-in
/// server on `listen` answers every request with 503 and why (and /health
/// with `npu_available: false`, which flm-transcribe waits on).
async fn open_hailo_patiently(listen: &str) -> anyhow::Result<Arc<dyn Device>> {
    if !cfg!(feature = "hailo") {
        return open_hailo();
    }
    let mut standby: Option<Standby> = None;
    let mut attempt = 0;
    let device = loop {
        let opened = tokio::task::spawn_blocking(open_hailo).await?;
        let e = match opened {
            Ok(device) => break device,
            Err(e) => e,
        };
        let Some(&wait) = OPEN_RETRIES.get(attempt) else {
            return Err(e.context("the Hailo device did not open after ~5 min of retries"));
        };
        attempt += 1;
        let why = format!("the Hailo device does not open yet ({e:#}); retry {attempt} in {wait} s");
        warn!("{why}");
        match &standby {
            Some(s) => *s.why.lock() = why,
            None => standby = Some(Standby::start(listen, why).await?),
        }
        tokio::time::sleep(Duration::from_secs(wait)).await;
    };
    if let Some(s) = standby {
        let _ = s.stop.send(());
        let _ = s.task.await;
    }
    Ok(device)
}

/// The stand-in server while the device does not open.
struct Standby {
    why: Arc<parking_lot::Mutex<String>>,
    stop: tokio::sync::oneshot::Sender<()>,
    task: tokio::task::JoinHandle<()>,
}

impl Standby {
    /// 503 + Retry-After with `why` for everything.
    async fn start(listen: &str, why: String) -> anyhow::Result<Self> {
        use axum::http::{StatusCode, header};
        use axum::response::IntoResponse;
        let msg = Arc::new(parking_lot::Mutex::new(why));
        let shared = msg.clone();
        let app = axum::Router::new()
        .route(
            "/health",
            axum::routing::get(|| async { axum::Json(serde_json::json!({"status": "ok", "npu_available": false})) }),
        )
        .fallback(move || {
            let msg = shared.lock().clone();
            async move {
                let body = serde_json::json!({"error": {"message": format!("halod is starting: {msg}"), "type": "overloaded_error"}});
                (StatusCode::SERVICE_UNAVAILABLE, [(header::RETRY_AFTER, "5")], axum::Json(body)).into_response()
            }
        });
        let listener = tokio::net::TcpListener::bind(listen)
            .await
            .with_context(|| format!("binding {listen}"))?;
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = stopped.await;
                })
                .await;
        });
        Ok(Self { why: msg, stop, task })
    }
}

#[cfg(feature = "hailo")]
fn open_hailo() -> anyhow::Result<Arc<dyn Device>> {
    info!("libhailort {}", halo_hailo::hailort_version()?);
    Ok(halo_hailo::open_hailo()?)
}

#[cfg(not(feature = "hailo"))]
fn open_hailo() -> anyhow::Result<Arc<dyn Device>> {
    bail!("halod was built without the \"hailo\" feature: run with --fake or rebuild with --features hailo")
}

async fn shutdown_signal() {
    let ctrl_c = tokio::signal::ctrl_c();
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("SIGTERM handler");
    tokio::select! {
        _ = ctrl_c => {}
        _ = term.recv() => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn the_standby_server_answers_503_with_the_reason() {
        let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = free.local_addr().unwrap().to_string();
        drop(free);
        let standby = Standby::start(&addr, "device busy".into()).await.unwrap();
        *standby.why.lock() = "device still busy; retry 2 in 10 s".into();
        let http = reqwest::Client::new();
        let health: serde_json::Value = http
            .get(format!("http://{addr}/health"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(health, serde_json::json!({"status": "ok", "npu_available": false}));
        let r = http.get(format!("http://{addr}/halo/status")).send().await.unwrap();
        assert_eq!(r.status(), 503);
        assert_eq!(r.headers()["retry-after"], "5");
        let body: serde_json::Value = r.json().await.unwrap();
        assert_eq!(
            body["error"]["message"],
            "halod is starting: device still busy; retry 2 in 10 s"
        );
        let _ = standby.stop.send(());
        standby.task.await.unwrap();
        // The port is free again for the real server.
        tokio::net::TcpListener::bind(&addr).await.unwrap();
    }

    #[test]
    fn one_instance_at_a_time() {
        let dir = std::env::temp_dir().join(format!("halod-lock-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // SAFETY: tests in this binary do not read the environment concurrently.
        unsafe { std::env::set_var("XDG_RUNTIME_DIR", &dir) };
        let first = single_instance().unwrap();
        let second = single_instance().unwrap_err().to_string();
        assert!(second.starts_with("another halod is running"), "{second}");
        drop(first);
        single_instance().unwrap();
        let _ = std::fs::remove_dir_all(dir);
    }
}
