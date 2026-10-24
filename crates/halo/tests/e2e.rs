//! End to end: the `halo` binary against `halod --fake` on a random port.
//!
//! The server is the workspace's `halod` binary when it sits next to `halo`
//! (`cargo test --workspace` builds it); otherwise the same app runs in
//! process. Routes another branch has not implemented yet (HTTP 501) are
//! reported and skipped, so these tests become complete once merged.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Stdio;

use tempfile::TempDir;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};

const TOKEN: &str = "e2e-token";

struct Server {
    base: String,
    _child: Option<Child>,
    /// Holds the config (binary server) and the client's XDG dirs.
    dir: TempDir,
}

impl Server {
    async fn start() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let halod = Path::new(env!("CARGO_BIN_EXE_halo")).with_file_name("halod");
        if halod.is_file() {
            let cfg = dir.path().join("halod.json");
            std::fs::write(&cfg, format!(r#"{{"listen":"127.0.0.1:0","token":"{TOKEN}"}}"#)).unwrap();
            let mut child = Command::new(&halod)
                .args(["--fake", "--config"])
                .arg(&cfg)
                .env("RUST_LOG", "info")
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .spawn()
                .unwrap();
            let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
            let base = loop {
                let line = lines.next_line().await.unwrap().expect("halod exited before listening");
                if let Some(i) = line.find("listening on http://") {
                    break line[i + "listening on ".len()..].trim().to_owned();
                }
            };
            // Keep draining its log so it never blocks on a full pipe.
            tokio::spawn(async move { while let Ok(Some(_)) = lines.next_line().await {} });
            eprintln!("e2e: halod binary at {base}");
            return Self {
                base,
                _child: Some(child),
                dir,
            };
        }
        let cfg = halod::Config {
            token: TOKEN.into(),
            ..halod::Config::default()
        };
        let (app, state) = halod::fake_app(cfg);
        state.manager.start();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            let svc = app.into_make_service_with_connect_info::<SocketAddr>();
            axum::serve(listener, svc).await.unwrap();
        });
        eprintln!("e2e: halod binary not built, in-process server at {base}");
        Self {
            base,
            _child: None,
            dir,
        }
    }

    /// Run `halo <args>`; returns (success, stdout, stderr).
    async fn halo(&self, args: &[&str]) -> (bool, String, String) {
        self.halo_with_token(args, TOKEN).await
    }

    async fn halo_with_token(&self, args: &[&str], token: &str) -> (bool, String, String) {
        let out = Command::new(env!("CARGO_BIN_EXE_halo"))
            .args(args)
            .env("HALO_SERVER", &self.base)
            .env("HALO_TOKEN", token)
            .env("XDG_CONFIG_HOME", self.dir.path().join("config"))
            .env("XDG_STATE_HOME", self.dir.path().join("state"))
            .env("NO_COLOR", "1")
            .stdin(Stdio::null())
            .output()
            .await
            .unwrap();
        let text = |b: Vec<u8>| String::from_utf8(b).unwrap();
        (out.status.success(), text(out.stdout), text(out.stderr))
    }

    /// Run `halo <args>` with only the config file: no HALO_SERVER/HALO_TOKEN
    /// unless given in `env`.
    async fn halo_with_file(&self, config: &str, args: &[&str], env: &[(&str, &str)]) -> (bool, String, String) {
        let cfg = self.dir.path().join("config/halo/config.json");
        std::fs::create_dir_all(cfg.parent().unwrap()).unwrap();
        std::fs::write(&cfg, config).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&cfg, std::fs::Permissions::from_mode(0o600)).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_halo"))
            .args(args)
            .env_remove("HALO_SERVER")
            .env_remove("HALO_TOKEN")
            .envs(env.iter().copied())
            .env("XDG_CONFIG_HOME", self.dir.path().join("config"))
            .env("XDG_STATE_HOME", self.dir.path().join("state"))
            .env("NO_COLOR", "1")
            .stdin(Stdio::null())
            .output()
            .await
            .unwrap();
        let text = |b: Vec<u8>| String::from_utf8(b).unwrap();
        (out.status.success(), text(out.stdout), text(out.stderr))
    }

    /// False (and a note) when this branch's halod answers 501 on `path`.
    async fn has_route(&self, path: &str) -> bool {
        let resp = reqwest::Client::new()
            .post(format!("{}{path}", self.base))
            .bearer_auth(TOKEN)
            .send()
            .await
            .unwrap();
        let ready = resp.status() != reqwest::StatusCode::NOT_IMPLEMENTED;
        if !ready {
            eprintln!("e2e: SKIPPED {path}: not implemented by this branch's halod yet");
        }
        ready
    }
}

fn write_wav(path: &Path, rate: u32, channels: u16, seconds: u32, beep_at: u32) {
    let spec = hound::WavSpec {
        channels,
        sample_rate: rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec).unwrap();
    for i in 0..rate * seconds {
        let t = i as f32 / rate as f32;
        let loud = (t - beep_at as f32).abs() < 0.5;
        let v = if loud {
            ((t * 440.0 * std::f32::consts::TAU).sin() * 9000.0) as i16
        } else {
            0
        };
        for _ in 0..channels {
            w.write_sample(v).unwrap();
        }
    }
    w.finalize().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn models_load_unload_and_errors() {
    let s = Server::start().await;
    let (ok, out, err) = s.halo(&["models"]).await;
    assert!(ok, "{err}");
    assert!(err.starts_with(&format!("● halo → {}", s.base)), "{err}");
    assert!(
        out.lines().any(|l| l.starts_with("detect") && l.contains("yolov8n")),
        "{out}"
    );

    let (ok, out, _) = s.halo(&["--json", "models"]).await;
    assert!(ok);
    let models: Vec<halo_proto::ModelInfo> = serde_json::from_str(&out).unwrap();
    assert!(models.iter().any(|m| m.id == "whisper-small"));

    let (ok, out, err) = s.halo(&["load", "yolov8n"]).await;
    assert!(ok, "{err}");
    assert_eq!(out, "✓ yolov8n ready\n");
    let (ok, out, _) = s.halo(&["unload", "yolov8n"]).await;
    assert!(ok);
    assert_eq!(out, "✓ yolov8n unloaded\n");
    let (ok, out, _) = s.halo(&["pull", "yolov8n"]).await;
    assert!(ok);
    assert_eq!(out, "✓ yolov8n downloaded\n");
    let (ok, out, _) = s.halo(&["--json", "pull", "yolov8n"]).await;
    assert!(ok);
    let r: halo_proto::ActionResponse = serde_json::from_str(&out).unwrap();
    assert!(r.ok);

    let (ok, _, err) = s.halo(&["load", "no-such-model"]).await;
    assert!(!ok);
    assert!(
        err.lines().last().unwrap().starts_with("✗ http 404 · unknown model"),
        "{err}"
    );
    let (ok, _, err) = s.halo_with_token(&["models"], "wrong").await;
    assert!(!ok);
    assert!(err.contains("✗ http 401 · token refused"), "{err}");
    let (ok, _, err) = s.halo(&[]).await;
    assert!(!ok);
    assert!(err.contains("✗ the dashboard needs a terminal"), "{err}");
}

#[tokio::test(flavor = "multi_thread")]
async fn chat_streams_the_reply() {
    let s = Server::start().await;
    if !s.has_route("/v1/chat/completions").await {
        return;
    }
    let (ok, out, err) = s.halo(&["chat", "one two three"]).await;
    assert!(ok, "{err}");
    assert_eq!(out, "three two one\n");
    assert!(err.lines().any(|l| l.starts_with("✓ ") && l.contains(" tok")), "{err}");

    let (ok, out, err) = s.halo(&["--json", "chat", "a b"]).await;
    assert!(ok, "{err}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "b a");

    let dir = tempfile::tempdir().unwrap();
    let img = dir.path().join("cat.png");
    image::RgbImage::new(64, 48).save(&img).unwrap();
    let (ok, out, err) = s.halo(&["see", img.to_str().unwrap(), "what is it?"]).await;
    assert!(ok, "{err}");
    assert!(out.starts_with("fake image"), "{out}");
}

#[tokio::test(flavor = "multi_thread")]
async fn transcribe_writes_txt_and_srt_and_never_overwrites() {
    let s = Server::start().await;
    if !s.has_route("/v1/audio/transcriptions").await {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let wav = dir.path().join("meeting.wav");
    // 25 s, one beep at 3 s: one non-silent 10 s window.
    write_wav(&wav, 16_000, 1, 25, 3);
    let (ok, out, err) = s.halo(&["transcribe", wav.to_str().unwrap()]).await;
    assert!(ok, "{err}");
    assert_eq!(out, "[00:00:00] fake segment 0\n");
    assert!(err.contains("✓ done: meeting.wav → meeting.txt, meeting.srt"), "{err}");
    let txt = dir.path().join("meeting.txt");
    assert_eq!(std::fs::read_to_string(&txt).unwrap(), "[00:00:00] fake segment 0\n");
    let srt = std::fs::read_to_string(dir.path().join("meeting.srt")).unwrap();
    assert!(srt.starts_with("1\n00:00:00,000 --> "), "{srt}");
    assert!(srt.contains("\nfake segment 0\n"), "{srt}");

    std::fs::write(&txt, "edited by hand\n").unwrap();
    let (ok, out, err) = s.halo(&["transcribe", wav.to_str().unwrap()]).await;
    assert!(ok, "skipping is not a failure: {err}");
    assert!(out.is_empty());
    assert!(
        err.contains("skipped: meeting.wav · meeting.txt, meeting.srt already there"),
        "{err}"
    );
    assert_eq!(std::fs::read_to_string(&txt).unwrap(), "edited by hand\n");

    let (ok, _, err) = s.halo(&["transcribe", "--force", wav.to_str().unwrap()]).await;
    assert!(ok, "{err}");
    assert_eq!(std::fs::read_to_string(&txt).unwrap(), "[00:00:00] fake segment 0\n");

    // Not 16 kHz mono: converted with ffmpeg first. Beep in the 3rd window.
    let stereo = dir.path().join("stereo.wav");
    write_wav(&stereo, 44_100, 2, 25, 22);
    let (ok, out, err) = s.halo(&["--json", "transcribe", stereo.to_str().unwrap()]).await;
    if err.contains("ffmpeg not found") {
        eprintln!("e2e: ffmpeg missing, conversion path not tested");
        return;
    }
    assert!(ok, "{err}");
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["segments"][0]["text"], "fake segment 2");
    assert!((v["duration"].as_f64().unwrap() - 25.0).abs() < 0.1, "{v}");

    let (ok, _, err) = s
        .halo(&["transcribe", dir.path().join("missing.ogg").to_str().unwrap()])
        .await;
    assert!(!ok);
    assert!(err.contains("✗ failed: missing.ogg · no such file"), "{err}");
}

#[tokio::test(flavor = "multi_thread")]
async fn detect_prints_a_table() {
    let s = Server::start().await;
    if !s.has_route("/halo/vision/detect").await {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let img: PathBuf = dir.path().join("street.png");
    image::RgbImage::from_pixel(320, 240, image::Rgb([90, 120, 200]))
        .save(&img)
        .unwrap();
    let (ok, out, err) = s.halo(&["detect", img.to_str().unwrap()]).await;
    assert!(ok, "{err}");
    assert!(err.contains("detection") && err.contains("320×240"), "{err}");
    if let Some(header) = out.lines().next() {
        assert!(header.starts_with("label") && header.ends_with("y2"), "{out}");
    }
    let (ok, out, _) = s.halo(&["--json", "detect", img.to_str().unwrap()]).await;
    assert!(ok);
    let r: halo_proto::DetectResponse = serde_json::from_str(&out).unwrap();
    assert_eq!((r.width, r.height), (320, 240));
}

#[tokio::test(flavor = "multi_thread")]
async fn pose_prints_a_table_and_draws_the_people() {
    let s = Server::start().await;
    let dir = tempfile::tempdir().unwrap();
    let img: PathBuf = dir.path().join("crowd.png");
    image::RgbImage::from_pixel(320, 240, image::Rgb([90, 120, 200]))
        .save(&img)
        .unwrap();
    let (ok, out, err) = s.halo(&["pose", img.to_str().unwrap(), "-s"]).await;
    assert!(ok, "{err}");
    let saved = dir.path().join("crowd.pose.png");
    assert!(
        err.contains("1 person · yolov8m_pose · 320×240") && err.contains(saved.to_str().unwrap()),
        "{err}"
    );
    let lines: Vec<&str> = out.lines().collect();
    assert!(
        lines.len() == 2 && lines[0].starts_with("score") && lines[1].ends_with("15/17"),
        "{out}"
    );
    assert_eq!(image::open(&saved).unwrap().width(), 320);

    let (ok, out, _) = s
        .halo(&["--json", "pose", img.to_str().unwrap(), "--threshold", "0.9"])
        .await;
    assert!(ok);
    let r: halo_proto::PoseResponse = serde_json::from_str(&out).unwrap();
    assert_eq!((r.width, r.height, r.poses.len()), (320, 240, 0));
}

#[tokio::test(flavor = "multi_thread")]
async fn several_servers_in_the_config_file() {
    let s = Server::start().await;
    let down = "http://127.0.0.1:9";
    let config = format!(r#"{{"server": ["{down}", "{}"], "token": "{TOKEN}"}}"#, s.base);
    let (ok, out, err) = s.halo_with_file(&config, &["models"], &[]).await;
    assert!(ok, "{err}");
    assert!(err.starts_with(&format!("● halo → {}\n", s.base)), "{err}");
    assert!(out.contains("yolov8n"), "{out}");

    // One string, as before.
    let config = format!(r#"{{"server": "{}", "token": "{TOKEN}"}}"#, s.base);
    let (ok, _, err) = s.halo_with_file(&config, &["models"], &[]).await;
    assert!(ok, "{err}");

    // HALO_SERVER replaces the list: no probing, no fallback.
    let config = format!(r#"{{"server": ["{}"], "token": "{TOKEN}"}}"#, s.base);
    let (ok, _, err) = s
        .halo_with_file(&config, &["models", "--ids"], &[("HALO_SERVER", down)])
        .await;
    assert!(!ok);
    assert!(err.ends_with(&format!("✗ halod unreachable at {down}\n")), "{err}");
}
