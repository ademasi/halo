//! The client against a small mock of halod.s wire formats: streamed
//! chat chunks, streamed transcription segments (with a failure mid-stream
//! to exercise resume), detection and pose, and the choice between several
//! servers. Independent of halod's progress.

use std::io::Cursor;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::{Multipart, State};
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use halo::api::Client;
use halo::commands::{self, ChatOpts, TranscribeOpts};
use halo::out::Out;
use halo_proto::{DetectResponse, Detection, Pose, PoseResponse};
use serde_json::{Value, json};

/// Form fields and audio seconds of one transcription request.
type Call = (Vec<(String, String)>, f32);

#[derive(Default)]
struct Mock {
    calls: Mutex<Vec<Call>>,
    /// Fail the next transcription after this many segments.
    fail_after: Mutex<Option<usize>>,
    chat_bodies: Mutex<Vec<Value>>,
    /// `/health` calls, and how long each takes to answer.
    health: AtomicUsize,
    health_delay_ms: AtomicU64,
}

fn sse(events: &[String]) -> Response {
    let body: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
    ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
}

/// One segment per started 5 s of the uploaded audio, `seg N`.
async fn transcriptions(State(m): State<Arc<Mock>>, mut form: Multipart) -> Response {
    let (mut fields, mut wav) = (Vec::new(), Vec::new());
    while let Some(f) = form.next_field().await.unwrap() {
        let name = f.name().unwrap().to_owned();
        if name == "file" {
            wav = f.bytes().await.unwrap().to_vec();
        } else {
            fields.push((name, f.text().await.unwrap()));
        }
    }
    let reader = hound::WavReader::new(Cursor::new(wav)).unwrap();
    let secs = reader.duration() as f32 / reader.spec().sample_rate as f32;
    m.calls.lock().unwrap().push((fields, secs));
    let fail_after = m.fail_after.lock().unwrap().take();
    let mut events = Vec::new();
    for i in 0..(secs / 5.0).ceil() as usize {
        if fail_after == Some(i) {
            events.push(json!({"error": {"message": "device busy"}}).to_string());
            return sse(&events);
        }
        let start = i as f32 * 5.0;
        let seg = json!({"id": i, "start": start, "end": (start + 5.0).min(secs), "text": format!(" seg {i}")});
        events.push(seg.to_string());
    }
    events.push("[DONE]".into());
    sse(&events)
}

async fn chat(State(m): State<Arc<Mock>>, Json(body): Json<Value>) -> Response {
    m.chat_bodies.lock().unwrap().push(body.clone());
    if body["stream"] != true {
        return Json(json!({"choices": [{"message": {"role": "assistant", "content": "Hello world"}}]}))
            .into_response();
    }
    let chunk =
        |content: &str| json!({"choices": [{"index": 0, "delta": {"content": content}, "finish_reason": null}]});
    sse(&[
        chunk("Hello").to_string(),
        chunk(" world").to_string(),
        json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}).to_string(),
        json!({"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 2}}).to_string(),
        "[DONE]".into(),
    ])
}

async fn detect(Json(body): Json<Value>) -> Json<DetectResponse> {
    assert!(body["image"].as_str().unwrap().starts_with("data:image/png;base64,"));
    Json(DetectResponse {
        model: body["model"].as_str().unwrap_or("yolov8n").into(),
        width: 32,
        height: 16,
        ms: 1.5,
        detections: vec![Detection {
            label: "cat".into(),
            class_id: 15,
            score: 0.875,
            bbox: [1.0, 2.0, 30.0, 15.0],
        }],
    })
}

/// One person whose keypoints all sit at the centre, the left ear (3) hidden.
async fn pose(Json(body): Json<Value>) -> Json<PoseResponse> {
    assert!(body["image"].as_str().unwrap().starts_with("data:image/png;base64,"));
    let mut keypoints = [[16.0, 8.0, 0.9]; 17];
    keypoints[3][2] = 0.1;
    Json(PoseResponse {
        model: body["model"].as_str().unwrap_or("yolov8m_pose").into(),
        width: 32,
        height: 16,
        ms: 2.5,
        poses: vec![Pose {
            score: 0.75,
            bbox: [4.0, 1.0, 28.0, 15.0],
            keypoints,
        }],
    })
}

async fn health(State(m): State<Arc<Mock>>) -> Json<Value> {
    m.health.fetch_add(1, Ordering::Relaxed);
    let delay = m.health_delay_ms.load(Ordering::Relaxed);
    tokio::time::sleep(Duration::from_millis(delay)).await;
    Json(json!({"status": "ok"}))
}

/// A mock halod: its base URL, its state and the task serving it (abort it
/// and new connections are refused). `close`: one request per connection,
/// so nothing stays pooled after the abort.
async fn spawn_mock(close: bool) -> (String, Arc<Mock>, tokio::task::JoinHandle<()>) {
    let mock = Arc::new(Mock::default());
    let mut app = Router::new()
        .route("/health", get(health))
        .route("/v1/audio/transcriptions", post(transcriptions))
        .route("/v1/chat/completions", post(chat))
        .route("/halo/vision/detect", post(detect))
        .route("/halo/vision/pose", post(pose))
        .with_state(mock.clone());
    if close {
        app = app.layer(axum::middleware::map_response(|mut r: Response| async {
            r.headers_mut().insert(header::CONNECTION, "close".parse().unwrap());
            r
        }));
    }
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr: SocketAddr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (format!("http://{addr}"), mock, task)
}

async fn serve() -> (Client, Arc<Mock>) {
    let (base, mock, _) = spawn_mock(false).await;
    (Client::new(&base, Some("t".into())).unwrap(), mock)
}

/// A local URL that refuses connections.
fn closed_port() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    format!("http://{}", listener.local_addr().unwrap())
}

fn write_wav(path: &std::path::Path, seconds: u32) {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec).unwrap();
    for i in 0..16_000 * seconds {
        w.write_sample(((i % 100) as i16 - 50) * 100).unwrap();
    }
    w.finalize().unwrap();
}

#[tokio::test]
async fn transcription_resumes_after_a_failure() {
    let (client, mock) = serve().await;
    let dir = tempfile::tempdir().unwrap();
    let state = dir.path().join("state");
    let wav = dir.path().join("meeting.wav");
    write_wav(&wav, 22);
    let opts = TranscribeOpts {
        files: vec![wav.clone()],
        lang: Some("fr".into()),
        ..Default::default()
    };

    *mock.fail_after.lock().unwrap() = Some(2);
    let mut out = Out::capture(false);
    let err = commands::transcribe_with_state(&client, &opts, &state, &mut out)
        .await
        .unwrap_err();
    assert!(err.is::<halo::out::Reported>(), "already reported line by line: {err}");
    assert_eq!(out.stdout_text(), "[00:00:00] seg 0\n[00:00:05] seg 1\n");
    assert!(
        out.stderr_text()
            .contains("✗ failed: meeting.wav · device busy · 0:10 kept, resumes next run"),
        "{}",
        out.stderr_text()
    );
    assert!(!dir.path().join("meeting.txt").exists(), "no output until complete");
    let (fields, secs) = mock.calls.lock().unwrap()[0].clone();
    assert_eq!(secs, 22.0);
    let field = |k: &str| fields.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
    assert_eq!(field("model"), Some("whisper"));
    assert_eq!(field("language"), Some("fr"));
    assert_eq!(field("stream"), Some("true"));
    assert_eq!(field("response_format"), Some("verbose_json"));

    // Second run: only the remaining 12 s are sent; times are shifted back.
    let mut out = Out::capture(false);
    commands::transcribe_with_state(&client, &opts, &state, &mut out)
        .await
        .unwrap();
    let (_, secs) = mock.calls.lock().unwrap()[1].clone();
    assert!((secs - 12.0).abs() < 0.05, "resumed upload is {secs} s");
    assert!(out.stderr_text().contains("↷ resuming meeting.wav at 0:10"));
    let txt = std::fs::read_to_string(dir.path().join("meeting.txt")).unwrap();
    assert_eq!(
        txt,
        "[00:00:00] seg 0\n[00:00:05] seg 1\n[00:00:10] seg 0\n[00:00:15] seg 1\n[00:00:20] seg 2\n"
    );
    let srt = std::fs::read_to_string(dir.path().join("meeting.srt")).unwrap();
    assert!(srt.contains("5\n00:00:20,000 --> 00:00:22,000\nseg 2\n"), "{srt}");
    assert!(
        !halo::transcript::Partial::path(&state, &wav).exists(),
        "partial removed when done"
    );
}

#[tokio::test]
async fn several_files_one_failing() {
    let (client, mock) = serve().await;
    let dir = tempfile::tempdir().unwrap();
    let (a, b) = (dir.path().join("a.wav"), dir.path().join("b.wav"));
    write_wav(&a, 3);
    write_wav(&b, 3);
    *mock.fail_after.lock().unwrap() = Some(0);
    let opts = TranscribeOpts {
        files: vec![a, b, dir.path().join("c.wav")],
        ..Default::default()
    };
    let mut out = Out::capture(true);
    let err = commands::transcribe_with_state(&client, &opts, &dir.path().join("s"), &mut out)
        .await
        .unwrap_err();
    assert_eq!(err.to_string(), "2 of 3 files failed, 1 done");
    let stderr = out.stderr_text();
    assert!(stderr.contains("✗ failed: a.wav · device busy\n"), "{stderr}");
    assert!(stderr.contains("✓ done: b.wav → b.txt, b.srt"), "{stderr}");
    assert!(stderr.contains("✗ failed: c.wav · no such file"), "{stderr}");
    // --json: one object per finished file on stdout.
    let v: Value = serde_json::from_str(out.stdout_text().trim()).unwrap();
    assert_eq!(v["segments"][0]["text"], " seg 0");
    assert!(v["txt"].as_str().unwrap().ends_with("b.txt"));
}

#[tokio::test]
async fn chat_streams_and_reports_the_token_limit() {
    let (client, mock) = serve().await;
    let opts = ChatOpts {
        prompt: "hi".into(),
        max_tokens: Some(2),
        ..Default::default()
    };
    let mut out = Out::capture(false);
    commands::chat(&client, &opts, &mut out).await.unwrap();
    assert_eq!(out.stdout_text(), "Hello world\n");
    let stderr = out.stderr_text();
    assert!(stderr.starts_with("✓ 2 tok"), "{stderr}");
    assert!(stderr.contains("stopped at the token limit"), "{stderr}");
    let body = mock.chat_bodies.lock().unwrap()[0].clone();
    assert_eq!(body["stream"], true);
    assert_eq!(body["max_tokens"], 2);
    assert_eq!(body["messages"][0]["content"], "hi");

    let mut out = Out::capture(true);
    commands::chat(&client, &opts, &mut out).await.unwrap();
    let v: Value = serde_json::from_str(&out.stdout_text()).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "Hello world");
}

#[tokio::test]
async fn detect_table_and_json() {
    let (client, _) = serve().await;
    let dir = tempfile::tempdir().unwrap();
    let img = dir.path().join("x.png");
    image::RgbImage::new(32, 16).save(&img).unwrap();
    let mut out = Out::capture(false);
    commands::detect(&client, &img, Some("yolov11s".into()), Some(0.5), None, &mut out)
        .await
        .unwrap();
    assert_eq!(
        out.stdout_text(),
        "label  score     x1    y1    x2    y2\ncat     0.88      1     2    30    15\n"
    );
    assert_eq!(out.stderr_text(), "✓ 1 detection · yolov11s · 32×16 · 1.5 ms\n");

    // --save: the same output plus the annotated copy, named on the ✓ line.
    let dst = dir.path().join("x.detect.png");
    let mut out = Out::capture(false);
    commands::detect(&client, &img, Some("yolov11s".into()), None, Some(&dst), &mut out)
        .await
        .unwrap();
    assert_eq!(
        out.stderr_text(),
        format!("✓ 1 detection · yolov11s · 32×16 · 1.5 ms → {}\n", dst.display())
    );
    let saved = image::open(&dst).unwrap().to_rgb8();
    assert_eq!(saved.width(), 32, "the stats strip only adds rows");
    assert!(saved.height() > 16);
    assert_ne!(saved.get_pixel(1, 10), &image::Rgb([0, 0, 0]), "the box's left edge");

    // With --json, stdout stays pure JSON and the file is still written.
    std::fs::remove_file(&dst).unwrap();
    let mut out = Out::capture(true);
    commands::detect(&client, &img, Some("yolov11s".into()), None, Some(&dst), &mut out)
        .await
        .unwrap();
    let v: Value = serde_json::from_str(&out.stdout_text()).unwrap();
    assert_eq!(v["detections"][0]["label"], "cat");
    assert!(dst.exists());
}

#[tokio::test]
async fn pose_table_and_json() {
    let (client, _) = serve().await;
    let dir = tempfile::tempdir().unwrap();
    let img = dir.path().join("x.png");
    image::RgbImage::new(32, 16).save(&img).unwrap();
    let mut out = Out::capture(false);
    commands::pose(&client, &img, None, Some(0.5), None, &mut out)
        .await
        .unwrap();
    assert_eq!(
        out.stdout_text(),
        "score     x1    y1    x2    y2  keypoints\n 0.75      4     1    28    15  16/17\n"
    );
    assert_eq!(out.stderr_text(), "✓ 1 person · yolov8m_pose · 32×16 · 2.5 ms\n");

    // --save: the annotated copy, named on the ✓ line.
    let dst = dir.path().join("x.pose.png");
    let mut out = Out::capture(false);
    commands::pose(&client, &img, Some("yolov8s_pose".into()), None, Some(&dst), &mut out)
        .await
        .unwrap();
    assert_eq!(
        out.stderr_text(),
        format!("✓ 1 person · yolov8s_pose · 32×16 · 2.5 ms → {}\n", dst.display())
    );
    let saved = image::open(&dst).unwrap().to_rgb8();
    assert_eq!(saved.width(), 32, "the stats strip only adds rows");
    assert!(saved.height() > 16);
    assert_ne!(saved.get_pixel(4, 10), &image::Rgb([0, 0, 0]), "the box's left edge");
    assert_ne!(saved.get_pixel(16, 8), &image::Rgb([0, 0, 0]), "the keypoints' dot");

    let mut out = Out::capture(true);
    commands::pose(&client, &img, None, None, None, &mut out).await.unwrap();
    let v: Value = serde_json::from_str(&out.stdout_text()).unwrap();
    assert_eq!(v["poses"][0]["keypoints"].as_array().unwrap().len(), 17);
    assert_eq!(out.stderr_text(), "");
}

#[tokio::test]
async fn unreachable_server_is_one_clear_error() {
    let client = Client::new("http://127.0.0.1:9", None).unwrap();
    let t0 = std::time::Instant::now();
    let err = client.status().await.unwrap_err().to_string();
    assert_eq!(err, "halod unreachable at http://127.0.0.1:9");
    assert!(
        t0.elapsed() >= std::time::Duration::from_secs(4),
        "a restart is waited out"
    );
    let client = client.reconnect_for(std::time::Duration::ZERO);
    let err = client.status_once().await.unwrap_err().to_string();
    assert_eq!(err, "halod unreachable at http://127.0.0.1:9");
}

#[tokio::test]
async fn a_503_with_retry_after_is_retried() {
    let left = Arc::new(Mutex::new(2));
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let left = left.clone();
            async move {
                let mut left = left.lock().unwrap();
                if *left > 0 {
                    *left -= 1;
                    let busy = Json(json!({"error": {"message": "restarting"}}));
                    return (
                        axum::http::StatusCode::SERVICE_UNAVAILABLE,
                        [(header::RETRY_AFTER, "0")],
                        busy,
                    )
                        .into_response();
                }
                Json(json!({"choices": [{"message": {"content": "ok"}}]})).into_response()
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = Client::new(&format!("http://{addr}"), None).unwrap();
    let v = client.chat(&json!({"messages": []})).await.unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "ok");
}

#[tokio::test]
async fn several_servers_use_the_first_that_answers() {
    let (lan, lan_mock, _) = spawn_mock(false).await;
    let (vpn, vpn_mock, _) = spawn_mock(false).await;
    let client = Client::with_servers(vec![lan.clone(), vpn.clone()], None).unwrap();
    assert_eq!(client.base(), lan, "the first until picked");
    let t0 = Instant::now();
    client.pick().await;
    assert_eq!(client.base(), lan);
    assert!(t0.elapsed() < Duration::from_millis(100), "{:?}", t0.elapsed());
    assert_eq!(lan_mock.health.load(Ordering::Relaxed), 1);
    assert_eq!(
        vpn_mock.health.load(Ordering::Relaxed),
        0,
        "a fast LAN costs no VPN request"
    );

    // The first refuses: the second is probed at once, without waiting.
    let down = closed_port();
    let client = Client::with_servers(vec![down, vpn.clone()], None).unwrap();
    let t0 = Instant::now();
    client.pick().await;
    assert_eq!(client.base(), vpn);
    assert!(t0.elapsed() < Duration::from_millis(100), "{:?}", t0.elapsed());
    let v = client.chat(&json!({"messages": []})).await.unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "Hello world");
    assert_eq!(vpn_mock.chat_bodies.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn a_slow_server_loses_to_one_that_answered() {
    let (lan, lan_mock, _) = spawn_mock(false).await;
    let (vpn, vpn_mock, _) = spawn_mock(false).await;
    lan_mock.health_delay_ms.store(1500, Ordering::Relaxed);
    let client = Client::with_servers(vec![lan.clone(), vpn.clone()], None).unwrap();
    let t0 = Instant::now();
    client.pick().await;
    assert_eq!(client.base(), vpn);
    let took = t0.elapsed();
    assert!(
        took >= Duration::from_millis(250) && took < Duration::from_millis(1000),
        "{took:?}"
    );

    // Nothing answers within the patience: the first answer after it wins,
    // even from the less preferred server.
    vpn_mock.health_delay_ms.store(500, Ordering::Relaxed);
    let client = Client::with_servers(vec![lan, vpn.clone()], None).unwrap();
    let t0 = Instant::now();
    client.pick().await;
    assert_eq!(client.base(), vpn);
    assert!(t0.elapsed() < Duration::from_millis(1200), "{:?}", t0.elapsed());
}

#[tokio::test]
async fn when_no_server_answers_errors_name_them_all() {
    let (a, b) = (closed_port(), closed_port());
    let client = Client::with_servers(vec![a.clone(), b.clone()], None)
        .unwrap()
        .reconnect_for(Duration::ZERO);
    let t0 = Instant::now();
    client.pick().await;
    assert_eq!(client.base(), a, "the first, so errors name it");
    assert!(
        t0.elapsed() < Duration::from_millis(250),
        "no wait for the patience: {:?}",
        t0.elapsed()
    );
    let err = client.status().await.unwrap_err().to_string();
    assert_eq!(err, format!("halod unreachable at {a} (also tried {b})"));
    // A single poll does not probe.
    let err = client.status_once().await.unwrap_err().to_string();
    assert_eq!(err, format!("halod unreachable at {a}"));
}

#[tokio::test]
async fn a_server_that_goes_away_mid_session_is_left_for_the_next() {
    let (lan, _, lan_task) = spawn_mock(true).await;
    let (vpn, vpn_mock, _) = spawn_mock(false).await;
    let client = Client::with_servers(vec![lan.clone(), vpn.clone()], None).unwrap();
    client.pick().await;
    assert_eq!(client.base(), lan);
    let other = client.clone().reconnect_for(Duration::ZERO);

    lan_task.abort();
    let _ = lan_task.await;
    let v = client.chat(&json!({"messages": []})).await.unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "Hello world");
    assert_eq!(client.base(), vpn);
    assert_eq!(other.base(), vpn, "every clone follows");
    assert_eq!(vpn_mock.chat_bodies.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn an_upload_that_cannot_connect_moves_the_next_file() {
    let (vpn, _, _) = spawn_mock(false).await;
    let down = closed_port();
    // Not picked: the first server is in use, as when it vanishes mid-run.
    let client = Client::with_servers(vec![down.clone(), vpn.clone()], None).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let (a, b) = (dir.path().join("a.wav"), dir.path().join("b.wav"));
    write_wav(&a, 3);
    write_wav(&b, 3);
    let opts = TranscribeOpts {
        files: vec![a, b],
        ..Default::default()
    };
    let mut out = Out::capture(false);
    let err = commands::transcribe_with_state(&client, &opts, &dir.path().join("s"), &mut out)
        .await
        .unwrap_err();
    assert_eq!(err.to_string(), "1 of 2 files failed, 1 done");
    let stderr = out.stderr_text();
    assert!(
        stderr.contains(&format!(
            "✗ failed: a.wav · halod unreachable at {down}, switched to {vpn}"
        )),
        "{stderr}"
    );
    assert!(stderr.contains("✓ done: b.wav → b.txt, b.srt"), "{stderr}");
}
