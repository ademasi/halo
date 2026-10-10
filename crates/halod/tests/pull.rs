//! `pull` against a local HTTP server that honours `Range`.

mod manager_common;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use halo_proto::{Event, ModelKind, ModelState};
use halod::Config;
use halod::config::ModelSpec;
use halod::manager::{Manager, ManagerError};
use manager_common::*;
use parking_lot::Mutex;
use tokio::sync::broadcast;

const SIZE: usize = 300_000;

fn body() -> Vec<u8> {
    (0..SIZE).map(|i| (i * 7 % 251) as u8).collect()
}

#[derive(Clone, Default)]
struct Server {
    /// The `Range` header of every request (None when absent).
    ranges: Arc<Mutex<Vec<Option<String>>>>,
}

async fn blob(State(s): State<Server>, headers: HeaderMap) -> Response {
    let range = headers.get(header::RANGE).map(|v| v.to_str().unwrap().to_owned());
    s.ranges.lock().push(range.clone());
    let data = body();
    let Some(range) = range else {
        return data.into_response();
    };
    let start: usize = range
        .strip_prefix("bytes=")
        .and_then(|r| r.strip_suffix('-'))
        .unwrap()
        .parse()
        .unwrap();
    if start >= SIZE {
        return (
            StatusCode::RANGE_NOT_SATISFIABLE,
            [(header::CONTENT_RANGE, format!("bytes */{SIZE}"))],
        )
            .into_response();
    }
    (
        StatusCode::PARTIAL_CONTENT,
        [(header::CONTENT_RANGE, format!("bytes {start}-{}/{SIZE}", SIZE - 1))],
        data[start..].to_vec(),
    )
        .into_response()
}

async fn serve() -> (SocketAddr, Server) {
    let server = Server::default();
    let app = Router::new()
        .route("/blob/{name}", get(blob))
        .with_state(server.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (addr, server)
}

struct Setup {
    m: Arc<Manager>,
    events: broadcast::Receiver<Event>,
    dir: PathBuf,
    server: Server,
}

async fn setup() -> Setup {
    let (addr, server) = serve().await;
    let dir = temp_dir("pull");
    let spec = |id: &str, url: Option<String>| ModelSpec {
        url,
        ..ModelSpec::new(id, ModelKind::Llm, &format!("{id}.hef"))
    };
    let cfg = Config {
        models_dir: dir.clone(),
        models: vec![
            spec("m", Some(format!("http://{addr}/blob/m.hef"))),
            spec("gone", Some(format!("http://{addr}/missing/gone.hef"))),
            spec("nourl", None),
        ],
        default_chat: "m".into(),
        default_vlm: "m".into(),
        default_asr: "m".into(),
        ..Config::default()
    };
    let opts = halod::manager::Options {
        assume_present: false,
        ..test_options()
    };
    let (m, tx) = manager(cfg, halo_hailo::open_fake(), opts);
    Setup {
        m,
        events: tx.subscribe(),
        dir,
        server,
    }
}

#[tokio::test]
async fn pull_downloads_reports_progress_and_makes_the_model_loadable() {
    let mut s = setup().await;
    assert_eq!(state_of(&s.m, "m"), ModelState::Absent);
    let err = s.m.load("m").await.unwrap_err();
    assert!(matches!(err, ManagerError::Absent(_)), "{err:?}");
    assert_eq!(err.status_code(), StatusCode::CONFLICT);

    let info = s.m.pull("m").await.unwrap();
    assert_eq!(info.host_mb, halod::config::STREAMED_HEF_MB, "llm default");
    assert_eq!(info.state, ModelState::Unloaded);
    assert_eq!(std::fs::read(s.dir.join("m.hef")).unwrap(), body());
    assert!(!s.dir.join("m.hef.part").exists());
    assert_eq!(*s.server.ranges.lock(), [None]);

    let mut states = Vec::new();
    while let Ok(ev) = s.events.try_recv() {
        if let Event::Model(i) = ev {
            states.push(i.state.name());
        }
    }
    assert_eq!(states.first(), Some(&"downloading"), "{states:?}");
    assert_eq!(states.last(), Some(&"unloaded"), "{states:?}");

    assert_eq!(s.m.load("m").await.unwrap().state, ModelState::Ready);
    // Already there: no second download.
    s.m.pull("m").await.unwrap();
    assert_eq!(s.server.ranges.lock().len(), 1);
}

#[tokio::test]
async fn pull_resumes_a_partial_download() {
    let s = setup().await;
    std::fs::write(s.dir.join("m.hef.part"), &body()[..100_000]).unwrap();
    s.m.pull("m").await.unwrap();
    assert_eq!(*s.server.ranges.lock(), [Some("bytes=100000-".to_owned())]);
    assert_eq!(std::fs::read(s.dir.join("m.hef")).unwrap(), body());
}

#[tokio::test]
async fn pull_of_a_complete_part_file_just_renames_it() {
    let s = setup().await;
    std::fs::write(s.dir.join("m.hef.part"), body()).unwrap();
    s.m.pull("m").await.unwrap();
    assert_eq!(*s.server.ranges.lock(), [Some(format!("bytes={SIZE}-"))]);
    assert_eq!(std::fs::read(s.dir.join("m.hef")).unwrap(), body());
}

#[tokio::test]
async fn failed_pulls_leave_an_error_and_no_file() {
    let s = setup().await;
    let err = s.m.pull("gone").await.unwrap_err();
    assert!(matches!(err, ManagerError::Pull(_)), "{err:?}");
    assert_eq!(err.status_code(), StatusCode::BAD_GATEWAY);
    assert!(err.to_string().contains("404"), "{err}");
    let ModelState::Error { msg } = state_of(&s.m, "gone") else {
        panic!("{:?}", state_of(&s.m, "gone"))
    };
    assert!(msg.starts_with("pull failed"), "{msg}");
    assert!(!s.dir.join("gone.hef").exists());
    // Loading it again notices the file is missing.
    assert!(matches!(s.m.load("gone").await, Err(ManagerError::Absent(_))));
    assert_eq!(state_of(&s.m, "gone"), ModelState::Absent);

    let err = s.m.pull("nourl").await.unwrap_err();
    assert_eq!(err.status_code(), StatusCode::BAD_REQUEST);
    assert!(matches!(s.m.pull("nope").await, Err(ManagerError::UnknownModel(_))));
}

#[tokio::test]
async fn concurrent_pulls_download_once() {
    let s = setup().await;
    let (a, b) = tokio::join!(s.m.pull("m"), s.m.pull("m"));
    assert!(a.is_ok() && b.is_ok());
    assert_eq!(s.server.ranges.lock().len(), 1);
}

#[tokio::test]
async fn a_hef_copied_in_by_hand_is_picked_up() {
    let s = setup().await;
    std::fs::write(s.dir.join("nourl.hef"), b"hef").unwrap();
    let info = tokio::time::timeout(Duration::from_secs(5), s.m.load("nourl"))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(info.state, ModelState::Ready);
}

/// Real HTTPS download of the smallest zoo HEF (2.6 MB). Needs the internet:
/// `cargo test -p halod --test pull -- --ignored`.
#[tokio::test]
#[ignore]
async fn pull_from_the_hailo_model_zoo() {
    let dir = temp_dir("zoo");
    let cfg = Config {
        models_dir: dir.clone(),
        ..Config::default()
    };
    let opts = halod::manager::Options {
        assume_present: false,
        ..test_options()
    };
    let (m, _) = manager(cfg, halo_hailo::open_fake(), opts);
    let info = m.pull("arcface_mobilefacenet").await.unwrap();
    assert_eq!(info.state, ModelState::Unloaded);
    let len = std::fs::metadata(dir.join("arcface_mobilefacenet.hef")).unwrap().len();
    assert_eq!(len, 2_666_496);
    std::fs::remove_dir_all(dir).unwrap();
}
