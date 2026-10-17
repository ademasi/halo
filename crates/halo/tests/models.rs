//! `halo models` / `halo load` against an in-process halod on the fake backend.

use std::net::SocketAddr;

use halo::api::Client;
use halo::commands;
use halo::out::Out;

async fn spawn_halod() -> String {
    let cfg = halod::Config {
        token: "tok".into(),
        ..halod::Config::default()
    };
    let (app, state) = halod::fake_app(cfg);
    state.manager.start();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>())
            .await
            .unwrap();
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn models_lists_the_catalog() {
    let base = spawn_halod().await;
    let client = Client::new(&base, Some("tok".into())).unwrap();
    let mut out = Out::capture(false);
    commands::models(&client, &mut out).await.unwrap();
    let text = out.stdout_text();
    assert!(
        text.lines()
            .any(|l| l.starts_with("asr") && l.contains("whisper-base") && l.contains("unloaded")),
        "{text}"
    );

    let mut out = Out::capture(true);
    commands::models(&client, &mut out).await.unwrap();
    let models: Vec<halo_proto::ModelInfo> = serde_json::from_str(&out.stdout_text()).unwrap();
    assert!(models.iter().any(|m| m.id == "yolov8n"));

    let mut out = Out::capture(false);
    commands::model_action(&client, "yolov8n", "load", &mut out)
        .await
        .unwrap();
    assert_eq!(out.stdout_text(), "✓ yolov8n ready\n");
    let mut out = Out::capture(false);
    commands::model_action(&client, "yolov8n", "pull", &mut out)
        .await
        .unwrap();
    assert_eq!(out.stdout_text(), "✓ yolov8n ready\n");
    let mut out = Out::capture(false);
    let err = commands::model_action(&client, "nope", "load", &mut out)
        .await
        .unwrap_err();
    assert!(err.to_string().starts_with("http 404 · unknown model"), "{err}");
}

#[tokio::test]
async fn bad_token_is_reported() {
    let base = spawn_halod().await;
    let client = Client::new(&base, Some("wrong".into())).unwrap();
    let err = client.status().await.unwrap_err().to_string();
    assert!(err.starts_with("http 401 · token refused"), "{err}");
}

#[tokio::test]
async fn events_stream_status_then_model_changes() {
    use futures::StreamExt;
    use halo_proto::{Event, ModelState};

    let base = spawn_halod().await;
    let client = Client::new(&base, Some("tok".into())).unwrap();
    let mut events = client.events().await.unwrap();
    let first = events.next().await.unwrap().unwrap();
    assert!(matches!(first, Event::Status(_)), "{first:?}");
    client.model_action("yolov8n", "load").await.unwrap();
    let mut states = Vec::new();
    while let Some(ev) = events.next().await {
        if let Event::Model(m) = ev.unwrap()
            && m.id == "yolov8n"
        {
            states.push(m.state.clone());
            if m.state == ModelState::Ready {
                break;
            }
        }
    }
    assert_eq!(states, [ModelState::Loading, ModelState::Ready]);
}

/// A fake halod that does what systemd does with exit 75: once it decides
/// to restart, the server shuts down and a fresh one takes the same port.
async fn spawn_restarting_halod() -> String {
    spawn_restarting_halod_with(halod::Config::default()).await
}

async fn spawn_restarting_halod_with(base: halod::Config) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let mut listener = Some(listener);
        loop {
            let cfg = halod::Config {
                token: "tok".into(),
                ..base.clone()
            };
            let (app, state) = halod::fake_app(cfg);
            state.manager.start();
            let l = match listener.take() {
                Some(l) => l,
                None => tokio::net::TcpListener::bind(addr).await.unwrap(),
            };
            let manager = state.manager.clone();
            axum::serve(l, app.into_make_service_with_connect_info::<SocketAddr>())
                .with_graceful_shutdown(async move {
                    manager.recycle_requested().await;
                })
                .await
                .unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        }
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn unloading_a_pinned_model_says_that_it_comes_back() {
    let mut cfg = halod::Config::default();
    cfg.models.iter_mut().find(|m| m.id == "qwen3-vl-2b").unwrap().pinned = true;
    let base = spawn_restarting_halod_with(cfg).await;
    let client = Client::new(&base, Some("tok".into())).unwrap();
    commands::model_action(&client, "qwen3-vl-2b", "load", &mut Out::capture(false))
        .await
        .unwrap();
    let mut out = Out::capture(false);
    commands::model_action(&client, "qwen3-vl-2b", "unload", &mut out)
        .await
        .unwrap();
    let text = out.stdout_text();
    assert!(
        text.ends_with(" s, nothing loaded, qwen3-vl-2b pinned: loading again\n")
            || text.ends_with(" s, qwen3-vl-2b loaded\n"),
        "{text}"
    );
}

#[tokio::test]
async fn unloading_a_genai_model_waits_for_halod_to_restart() {
    let base = spawn_restarting_halod().await;
    let client = Client::new(&base, Some("tok".into())).unwrap();
    let before = client.status().await.unwrap();
    let mut out = Out::capture(false);
    commands::model_action(&client, "qwen3-vl-2b", "load", &mut out)
        .await
        .unwrap();
    assert_eq!(out.stdout_text(), "✓ qwen3-vl-2b ready\n");

    // A second language model is refused, not swapped in.
    let mut out = Out::capture(false);
    let err = commands::model_action(&client, "qwen3-1.7b", "load", &mut out)
        .await
        .unwrap_err();
    assert!(
        err.to_string()
            .starts_with("http 409 · qwen3-vl-2b is loaded; unload it first"),
        "{err}"
    );

    for _ in 0..2 {
        let mut out = Out::capture(false);
        commands::model_action(&client, "qwen3-vl-2b", "unload", &mut out)
            .await
            .unwrap();
        let text = out.stdout_text();
        assert!(
            text.starts_with("✓ qwen3-vl-2b unloaded · halod restarted in "),
            "{text}"
        );
        assert!(text.ends_with(" s, nothing loaded\n"), "{text}");
        let after = client.status().await.unwrap();
        assert_ne!(after.started_at, before.started_at);
        assert!(after.restarting.is_none());
        // The fresh process loads it again on the next request.
        let v = client
            .chat(&serde_json::json!({"messages": [{"role": "user", "content": "a b"}]}))
            .await
            .unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "b a");
    }
}
