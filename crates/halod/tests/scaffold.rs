//! Scaffold contract tests on the fake backend: auth, status, and every job
//! kind through the manager.

use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use halo_hailo::{AsrOptions, Finish, GenParams};
use halo_proto::{DetectResponse, Event, ModelKind, ModelState, RequestState, Status, VisionTask};
use halod::Config;
use halod::manager::{Job, JobEvent, JobOutput, ManagerError};
use http_body_util::BodyExt;
use tower::ServiceExt;

fn config() -> Config {
    Config {
        token: "secret".into(),
        ..Config::default()
    }
}

async fn get(app: axum::Router, path: &str, auth: Option<(&str, &str)>) -> (StatusCode, serde_json::Value) {
    let mut req = Request::get(path);
    if let Some((k, v)) = auth {
        req = req.header(k, v);
    }
    let resp = app.oneshot(req.body(Body::empty()).unwrap()).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null),
    )
}

fn user(text: &str) -> String {
    serde_json::json!({"role": "user", "content": text}).to_string()
}

#[tokio::test]
async fn health_is_open_everything_else_needs_the_token() {
    let (app, _) = halod::fake_app(config());
    let (s, body) = get(app.clone(), "/health", None).await;
    assert_eq!((s, body), (StatusCode::OK, serde_json::json!({"status": "ok"})));

    let (s, body) = get(app.clone(), "/halo/status", None).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    assert_eq!(body["error"]["type"], "authentication_error");

    let (s, _) = get(app.clone(), "/halo/status", Some(("authorization", "Bearer wrong"))).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);

    let (s, body) = get(app.clone(), "/halo/status", Some(("authorization", "Bearer secret"))).await;
    assert_eq!(s, StatusCode::OK);
    let status: Status = serde_json::from_value(body).unwrap();
    assert_eq!(status.device.arch, "FAKE");
    assert_eq!(status.models.len(), Config::default().models.len());
    assert!(status.models.iter().all(|m| m.state == ModelState::Unloaded));

    let (s, _) = get(app, "/halo/status", Some(("x-api-key", "secret"))).await;
    assert_eq!(s, StatusCode::OK);
}

#[tokio::test]
async fn anthropic_routes_get_anthropic_auth_errors() {
    let (app, _) = halod::fake_app(config());
    let req = Request::post("/v1/messages").body(Body::empty()).unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    let body: serde_json::Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["type"], "error");
}

#[tokio::test]
async fn asr_job_streams_segments_and_progress() {
    let (_, state) = halod::fake_app(config());
    let mut pcm = vec![0.0f32; 16_000 * 25];
    pcm[16_000 * 3] = 0.5;
    let job = Job::Asr {
        pcm,
        opts: AsrOptions::default(),
    };
    let mut h = state.manager.submit("whisper-small", job, "test".into()).await.unwrap();
    let mut events = Vec::new();
    while let Some(ev) = h.events.recv().await {
        events.push(ev);
    }
    assert!(matches!(events[0], JobEvent::Started));
    assert!(matches!(&events[1], JobEvent::Segment(s) if s.text == "fake segment 0"));
    let Some(JobEvent::Done(JobOutput::Asr(segs))) = events.last() else {
        panic!("{events:?}")
    };
    assert_eq!(segs.len(), 1);

    let status = state.manager.status();
    let rec = &status.recent[0];
    assert_eq!(
        (rec.state, rec.kind, rec.progress),
        (RequestState::Done, ModelKind::Asr, Some(1.0))
    );
    assert_eq!(rec.audio_s, Some(25.0));
    assert!(rec.rtf.is_some());
}

#[tokio::test]
async fn chat_vlm_count_and_vision_jobs() {
    let (_, state) = halod::fake_app(config());
    let m = &state.manager;

    let job = Job::Chat {
        messages: vec![user("one two three")],
        tools: vec![],
        params: GenParams::default(),
        frames: vec![],
    };
    let mut h = m.submit("qwen3-vl-2b", job, "t".into()).await.unwrap();
    let mut text = String::new();
    let mut done = None;
    while let Some(ev) = h.events.recv().await {
        match ev {
            JobEvent::Delta(d) => text.push_str(&d),
            JobEvent::Done(JobOutput::Chat(stats)) => done = Some(stats),
            _ => {}
        }
    }
    assert_eq!(text, "three two one");
    assert_eq!(done.unwrap().finish, Finish::Stop);

    let mut png = Vec::new();
    image::RgbImage::new(64, 48)
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .unwrap();
    let vlm = m.resolve("gpt-4o", true).unwrap();
    assert_eq!(vlm, "qwen3-vl-2b");
    let job = Job::Chat {
        messages: vec![user("what?")],
        tools: vec![],
        params: GenParams::default(),
        frames: vec![png],
    };
    let h = m.submit(&vlm, job, "t".into()).await.unwrap();
    assert!(matches!(h.finish().await.unwrap(), JobOutput::Chat(_)));
    assert_eq!(m.frame_shape(&vlm), Some((288, 512, 3)));

    let h = m
        .submit(
            "qwen3-vl-2b",
            Job::CountTokens {
                messages: vec![user("a b")],
                tools: vec![],
            },
            "t".into(),
        )
        .await
        .unwrap();
    assert!(matches!(h.finish().await.unwrap(), JobOutput::Tokens(5)));

    let job = Job::Vision {
        task: VisionTask::Detect,
        image: image::RgbImage::new(320, 240),
        threshold: None,
        top_k: None,
    };
    let out = m
        .submit("yolov8n", job, "t".into())
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    let JobOutput::Vision(v) = out else { panic!() };
    let det: DetectResponse = serde_json::from_value(v).unwrap();
    assert_eq!(det.detections.len(), 2);
}

#[tokio::test]
async fn wrong_kind_unknown_model_and_resolve() {
    let (_, state) = halod::fake_app(config());
    let m = &state.manager;
    let job = Job::CountTokens {
        messages: vec![],
        tools: vec![],
    };
    assert!(matches!(
        m.submit("yolov8n", job, "t".into()).await,
        Err(ManagerError::WrongKind { .. })
    ));
    let job = Job::CountTokens {
        messages: vec![],
        tools: vec![],
    };
    let err = m.submit("nope", job, "t".into()).await.err().unwrap();
    assert_eq!(err.status_code(), StatusCode::NOT_FOUND);
    assert_eq!(m.resolve("whisper-1", false).unwrap(), "whisper-small");
    assert_eq!(m.resolve("claude-sonnet-4-5", false).unwrap(), "qwen3-vl-2b");
    assert_eq!(m.resolve("llama3.2-1b", true).unwrap(), "qwen3-vl-2b");
    assert_eq!(m.default_for(ModelKind::Face).as_deref(), Some("scrfd_10g"));
    assert_eq!(m.max_context("qwen3-vl-2b"), Some(2048));
    assert_eq!(m.max_context("yolov8n"), None);
}

#[tokio::test]
async fn dropping_the_handle_aborts_and_load_unload_cycle() {
    let (_, state) = halod::fake_app(config());
    let m = &state.manager;
    let mut events = state.events.subscribe();

    let long = "w ".repeat(400);
    let job = Job::Chat {
        messages: vec![user(&long)],
        tools: vec![],
        params: GenParams::default(),
        frames: vec![],
    };
    let mut h = m.submit("qwen3-vl-2b", job, "t".into()).await.unwrap();
    while !matches!(h.events.recv().await, Some(JobEvent::Delta(_))) {}
    drop(h);
    let rec = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Ok(Event::Request(r)) = events.recv().await
                && r.state.is_finished()
            {
                return r;
            }
        }
    })
    .await
    .unwrap();
    assert_eq!(rec.state, RequestState::Aborted);

    let info = m.pull("yolov8n").await.unwrap();
    assert_eq!(info.state, ModelState::Unloaded);
    let info = m.load("yolov8n").await.unwrap();
    assert_eq!(info.state, ModelState::Ready);
    let (info, why) = m.unload("yolov8n").await.unwrap();
    assert_eq!((info.state, why), (ModelState::Unloaded, None));
    // A GenAI model is only freed by a fresh process.
    let (info, why) = m.unload("qwen3-vl-2b").await.unwrap();
    assert_eq!(
        (info.state, why.as_deref()),
        (ModelState::Ready, Some("unload qwen3-vl-2b"))
    );
    assert!(!m.abort("req_missing"));
}
