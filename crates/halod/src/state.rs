use std::sync::Arc;

use halo_proto::Event;
use tokio::sync::broadcast;

use crate::config::Config;
use crate::manager::Manager;

/// Shared by every handler.
#[derive(Clone)]
pub struct AppState {
    pub cfg: Arc<Config>,
    /// API token; empty = authentication disabled (only allowed with --fake).
    pub token: Arc<str>,
    pub manager: Arc<Manager>,
    /// Event bus behind `GET /halo/events`.
    pub events: broadcast::Sender<Event>,
}
