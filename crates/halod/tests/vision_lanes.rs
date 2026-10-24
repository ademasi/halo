//! Vision requests over HTTP on a scripted device whose net holds every
//! frame for a while: concurrent requests, and the images of one request,
//! spread over the net's lanes.

mod manager_common;

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use halo_proto::{DetectResponse, VisionResults};
use halod::AppState;
use http_body_util::BodyExt;
use manager_common::*;
use serde_json::{Value, json};
use tower::ServiceExt;

const JOB: Duration = Duration::from_millis(150);

fn app(device: Arc<TestDevice>) -> axum::Router {
    let cfg = Arc::new(halod::Config {
        token: "secret".into(),
        ..llm_config(&["a"])
    });
    let (events, _) = tokio::sync::broadcast::channel(halod::EVENT_CAPACITY);
    let manager = halod::Manager::with_options(cfg.clone(), device, events.clone(), test_options());
    halod::routes::router(AppState {
        token: "secret".into(),
        cfg,
        manager,
        events,
    })
}

async fn detect(app: &axum::Router, body: Value) -> (StatusCode, Value) {
    let req = Request::post("/halo/vision/detect")
        .header("authorization", "Bearer secret")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

fn png() -> String {
    let mut out = Vec::new();
    image::RgbImage::new(64, 48)
        .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .unwrap();
    STANDARD.encode(out)
}

#[tokio::test]
async fn the_images_of_one_request_share_the_lanes() {
    let device = Arc::new(TestDevice {
        job_time: JOB,
        ..TestDevice::default()
    });
    let app = app(device.clone());
    // Load first, so that the timing below is inference only.
    let (s, v) = detect(&app, json!({ "model": "yolo1", "image": png() })).await;
    assert_eq!(s, StatusCode::OK, "{v}");

    let t0 = Instant::now();
    let (s, v) = detect(&app, json!({ "model": "yolo1", "images": vec![png(); 8] })).await;
    let took = t0.elapsed();
    assert_eq!(s, StatusCode::OK, "{v}");
    let r: VisionResults<DetectResponse> = serde_json::from_value(v).unwrap();
    assert_eq!(r.results.len(), 8);
    assert!(r.results.iter().all(|d| d.model == "yolo1" && d.width == 64));
    // Four lanes: two rounds of four, where one lane would take eight.
    assert_eq!(device.most_inferring.load(Ordering::SeqCst), 4);
    assert!(took < JOB * 6, "{took:?}");
}

#[tokio::test]
async fn concurrent_requests_share_the_lanes() {
    let device = Arc::new(TestDevice {
        job_time: JOB,
        ..TestDevice::default()
    });
    let app = app(device.clone());
    let (s, _) = detect(&app, json!({ "model": "yolo1", "image": png() })).await;
    assert_eq!(s, StatusCode::OK);

    let t0 = Instant::now();
    let requests = (0..4).map(|_| detect(&app, json!({ "model": "yolo1", "image": png() })));
    for (s, v) in futures::future::join_all(requests).await {
        assert_eq!(s, StatusCode::OK, "{v}");
        let d: DetectResponse = serde_json::from_value(v).unwrap();
        assert_eq!(d.detections.len(), 2);
    }
    assert_eq!(device.most_inferring.load(Ordering::SeqCst), 4);
    assert!(t0.elapsed() < JOB * 3, "{:?}", t0.elapsed());
}
