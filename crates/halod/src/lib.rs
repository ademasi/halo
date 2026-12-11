//! halod: owns the Hailo-10H, manages models and serves the HTTP APIs.
//! `main.rs` is a thin wrapper around [`build`]; tests use [`fake_app`].

pub mod audio_decode;
pub mod auth;
pub mod chat;
pub mod config;
pub mod logbus;
pub mod manager;
pub mod routes;
pub mod state;
pub mod toolcall;
pub mod wyoming;

use std::sync::Arc;

use axum::Router;
use halo_hailo::Device;
use halo_proto::Event;
use tokio::sync::broadcast;

pub use config::Config;
pub use manager::Manager;
pub use state::AppState;

/// Capacity of the event bus behind `/halo/events`.
pub const EVENT_CAPACITY: usize = 1024;

/// Wire config, device and event bus into the router and its state.
/// Call `state.manager.start()` from inside the runtime to load pinned models
/// and start the status ticker.
pub fn build(cfg: Config, device: Arc<dyn Device>, fake: bool, events: broadcast::Sender<Event>) -> (Router, AppState) {
    let cfg = Arc::new(cfg);
    let manager = Manager::new(cfg.clone(), device, events.clone(), fake);
    let state = AppState {
        token: cfg.token.as_str().into(),
        cfg,
        manager,
        events,
    };
    (routes::router(state.clone()), state)
}

/// The app on the fake backend with a fresh event bus (for tests).
pub fn fake_app(cfg: Config) -> (Router, AppState) {
    let (events, _) = broadcast::channel(EVENT_CAPACITY);
    build(cfg, halo_hailo::open_fake(), true, events)
}
