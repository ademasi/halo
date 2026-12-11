//! `/halo/*` control routes and the shape of the `/halo/events` SSE stream.

mod manager_common;

use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use halo_proto::{ActionResponse, Event, ModelKind, ModelState, RequestState, Status};
use halod::Config;
use http_body_util::BodyExt;
use manager_common::*;
use tower::ServiceExt;

const AUTH: &str = "Bearer secret";

fn app() -> (axum::Router, halod::AppState) {
    halod::fake_app(Config {
        token: "secret".into(),
        ..Config::default()
    })
}

async fn call(app: &axum::Router, method: &str, path: &str) -> (StatusCode, serde_json::Value) {
    let req = Request::builder()
        .method(method)
        .uri(path)
        .header(header::AUTHORIZATION, AUTH)
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).unwrap())
}

async fn raw(app: &axum::Router, method: &str, path: &str) -> axum::response::Response {
    let req = Request::builder()
        .method(method)
        .uri(path)
        .header(header::AUTHORIZATION, AUTH)
        .body(Body::empty())
        .unwrap();
    app.clone().oneshot(req).await.unwrap()
}

#[tokio::test]
async fn model_actions_and_abort() {
    let (app, _) = app();
    let (s, body) = call(&app, "POST", "/halo/models/yolov8n/load").await;
    assert_eq!(s, StatusCode::OK);
    let r: ActionResponse = serde_json::from_value(body).unwrap();
    assert!(r.ok);
    assert_eq!(r.model.unwrap().state, ModelState::Ready);

    let (s, body) = call(&app, "GET", "/halo/status").await;
    assert_eq!(s, StatusCode::OK);
    let status: Status = serde_json::from_value(body).unwrap();
    let m = status.models.iter().find(|m| m.id == "yolov8n").unwrap();
    assert!(m.loaded_since.is_some() && m.host_mb > 0);

    let (s, body) = call(&app, "POST", "/halo/models/yolov8n/unload").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(body["model"]["state"], "unloaded");

    let (s, body) = call(&app, "POST", "/halo/models/yolov8n/pull").await;
    assert_eq!((s, body["ok"].as_bool()), (StatusCode::OK, Some(true)));

    let (s, body) = call(&app, "POST", "/halo/models/nope/load").await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_eq!(body["error"]["type"], "not_found_error");

    let (s, _) = call(&app, "POST", "/halo/models/yolov8n/explode").await;
    assert_eq!(s, StatusCode::NOT_FOUND);

    let (s, body) = call(&app, "POST", "/halo/requests/req_nope/abort").await;
    assert_eq!((s, body["ok"].as_bool()), (StatusCode::NOT_FOUND, Some(false)));

    // A second LLM/VLM: 409, and the SDKs are told not to retry.
    let (s, _) = call(&app, "POST", "/halo/models/qwen3-vl-2b/load").await;
    assert_eq!(s, StatusCode::OK);
    let resp = raw(&app, "POST", "/halo/models/qwen3-1.7b/load").await;
    assert_eq!(resp.status(), StatusCode::CONFLICT);
    assert_eq!(resp.headers()["x-should-retry"], "false");

    // Unloading it restarts halod: 202, then 503s with Retry-After.
    let (s, body) = call(&app, "POST", "/halo/models/qwen3-vl-2b/unload").await;
    assert_eq!(s, StatusCode::ACCEPTED);
    let r: ActionResponse = serde_json::from_value(body).unwrap();
    assert!(r.ok && r.restarting, "{r:?}");
    assert!(r.message.contains("restarts to free the chip"), "{}", r.message);
    let (_, body) = call(&app, "GET", "/halo/status").await;
    assert_eq!(body["restarting"], "unload qwen3-vl-2b");
    let resp = raw(&app, "POST", "/halo/models/yolov8n/load").await;
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(resp.headers()["retry-after"], "5");
}

#[tokio::test]
async fn pose_nets_are_listed_and_unload_in_process_like_other_vision_nets() {
    let (app, _) = app();
    let (_, body) = call(&app, "GET", "/halo/status").await;
    let status: Status = serde_json::from_value(body).unwrap();
    let pose: Vec<&str> = status
        .models
        .iter()
        .filter(|m| m.kind == ModelKind::Pose)
        .map(|m| m.id.as_str())
        .collect();
    assert_eq!(pose, ["yolov8m_pose", "yolov8s_pose"]);
    let (s, body) = call(&app, "GET", "/v1/models/yolov8s_pose").await;
    assert_eq!((s, &body["kind"]), (StatusCode::OK, &serde_json::json!("pose")));

    let (s, body) = call(&app, "POST", "/halo/models/yolov8s_pose/load").await;
    assert_eq!(
        (s, &body["model"]["state"]),
        (StatusCode::OK, &serde_json::json!("ready"))
    );
    // A vision net: unloaded on the spot (200), no restart of halod.
    let (s, body) = call(&app, "POST", "/halo/models/yolov8s_pose/unload").await;
    assert_eq!(s, StatusCode::OK);
    let r: ActionResponse = serde_json::from_value(body).unwrap();
    assert!(r.ok && !r.restarting, "{r:?}");
    assert_eq!(r.model.unwrap().state, ModelState::Unloaded);
}

#[tokio::test]
async fn abort_route_stops_a_running_chat() {
    let (app, state) = app();
    let job = chat(&"w ".repeat(300));
    let mut h = state.manager.submit("qwen3-vl-2b", job, "t".into()).await.unwrap();
    first_delta(&mut h).await;
    let (s, body) = call(&app, "POST", &format!("/halo/requests/{}/abort", h.id)).await;
    assert_eq!((s, body["ok"].as_bool()), (StatusCode::OK, Some(true)));
    h.finish().await.unwrap();
    assert_eq!(state.manager.status().recent[0].state, RequestState::Aborted);
}

/// Reads `event:`/`data:` SSE messages off a response body.
struct SseReader {
    body: Body,
    buf: String,
}

impl SseReader {
    async fn next(&mut self) -> (String, String) {
        loop {
            if let Some(end) = self.buf.find("\n\n") {
                let msg: String = self.buf.drain(..end + 2).collect();
                let (mut name, mut data) = (String::new(), String::new());
                for line in msg.lines() {
                    if let Some(v) = line.strip_prefix("event:") {
                        name = v.trim().to_owned();
                    } else if let Some(v) = line.strip_prefix("data:") {
                        data.push_str(v.trim_start());
                    }
                }
                if !name.is_empty() {
                    return (name, data);
                }
                continue;
            }
            let frame = tokio::time::timeout(Duration::from_secs(5), self.body.frame())
                .await
                .expect("an SSE message within 5 s")
                .expect("stream still open")
                .unwrap();
            if let Ok(bytes) = frame.into_data() {
                self.buf.push_str(std::str::from_utf8(&bytes).unwrap());
            }
        }
    }

    /// Next event, parsed, skipping events `keep` rejects.
    async fn next_where(&mut self, keep: impl Fn(&Event) -> bool) -> Event {
        loop {
            let (name, data) = self.next().await;
            let ev = Event::from_sse(&name, &data).unwrap_or_else(|e| panic!("{name}: {e}: {data}"));
            if keep(&ev) {
                return ev;
            }
        }
    }
}

#[tokio::test]
async fn events_stream_status_model_and_request_events() {
    let (app, state) = app();
    let req = Request::get("/halo/events")
        .header(header::AUTHORIZATION, AUTH)
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()[header::CONTENT_TYPE].to_str().unwrap(),
        "text/event-stream"
    );
    let mut sse = SseReader {
        body: resp.into_body(),
        buf: String::new(),
    };

    // A snapshot first, so a dashboard can draw right away.
    let (name, data) = sse.next().await;
    assert_eq!(name, "status");
    let first: Status = serde_json::from_str(&data).unwrap();
    assert_eq!(first.device.arch, "FAKE");

    // Model state changes, in order.
    let (s, _) = call(&app, "POST", "/halo/models/scrfd_10g/load").await;
    assert_eq!(s, StatusCode::OK);
    let is_scrfd = |e: &Event| matches!(e, Event::Model(m) if m.id == "scrfd_10g");
    let Event::Model(loading) = sse.next_where(is_scrfd).await else {
        unreachable!()
    };
    assert_eq!(loading.state, ModelState::Loading);
    let Event::Model(ready) = sse.next_where(is_scrfd).await else {
        unreachable!()
    };
    assert_eq!(ready.state, ModelState::Ready);

    // Request lifecycle: created (queued), running, done.
    let h = state
        .manager
        .submit("qwen3-vl-2b", chat("a b"), "peer".into())
        .await
        .unwrap();
    let id = h.id.clone();
    h.finish().await.unwrap();
    let mut seen = Vec::new();
    while seen.last() != Some(&RequestState::Done) {
        if let Event::Request(r) = sse.next_where(|e| matches!(e, Event::Request(r) if r.id == id)).await {
            seen.push(r.state);
        }
    }
    assert_eq!(seen.first(), Some(&RequestState::Queued));
    assert!(seen.contains(&RequestState::Running), "{seen:?}");

    // Once started, the manager adds a status snapshot every second.
    state.manager.start();
    let ev = sse.next_where(|e| matches!(e, Event::Status(_))).await;
    let Event::Status(s) = ev else { unreachable!() };
    assert!(s.recent.iter().any(|r| r.id == id));
}

#[tokio::test]
async fn status_shows_the_device_budget_and_a_model_too_big_gets_409() {
    let (app, _) = halod::fake_app(Config {
        token: "secret".into(),
        device_network_groups: 4,
        network_group_reserve: 1,
        ..Config::default()
    });
    let (s, body) = call(&app, "POST", "/halo/models/yolov8n/load").await;
    assert_eq!(s, StatusCode::OK, "{body}");
    let (_, body) = call(&app, "GET", "/halo/status").await;
    let status: Status = serde_json::from_value(body).unwrap();
    let d = &status.device;
    assert_eq!((d.network_groups_used, d.network_groups_max), (1, 3));
    assert!(d.mem_free_mb.is_some_and(|f| f > 7000), "{d:?}");
    let qwen = status.models.iter().find(|m| m.id == "qwen3-vl-2b").unwrap();
    assert_eq!(qwen.network_groups, 3);

    // 1 + 3 of the 3 halod may use, and yolov8n was used just now.
    let (s, body) = call(&app, "POST", "/halo/models/qwen3-vl-2b/load").await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert!(
        body.to_string().contains(
            "device full: qwen3-vl-2b needs 3 network groups, 1 of 3 are in use (yolov8n 1 in use); \
             models in use hold the rest, retry once they are idle"
        ),
        "{body}"
    );

    let (app, _) = halod::fake_app(Config {
        token: "secret".into(),
        device_network_groups: 2,
        ..Config::default()
    });
    let (s, body) = call(&app, "POST", "/halo/models/qwen3-vl-2b/load").await;
    assert_eq!(s, StatusCode::CONFLICT, "{body}");
    assert!(
        body.to_string().contains(
            "device full: qwen3-vl-2b needs 3 network groups, 0 of 2 are in use; that is more than the device has"
        ),
        "{body}"
    );
}
