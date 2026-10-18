//! One-shot commands. Each writes through [`Out`](crate::out::Out), so tests
//! capture exactly what a user would see.

mod chat;
mod models;
mod transcribe;
mod vision;

pub use chat::{ChatOpts, chat};
pub use models::{model_action, model_line, models};
pub use transcribe::{TranscribeOpts, transcribe, transcribe_with_state};
pub use vision::{data_uri, detect, detect_table, pose, pose_table};

use futures::{Stream, StreamExt};

/// The next item of an optional stream; pending forever without one, so a
/// `select!` branch on it simply never fires.
async fn next_of<S: Stream + Unpin>(stream: &mut Option<S>) -> Option<S::Item> {
    match stream {
        Some(s) => s.next().await,
        None => std::future::pending().await,
    }
}

/// Resolves on SIGINT (Ctrl-C), SIGTERM or SIGHUP (terminal closed), so a
/// command can stop cleanly: cursor shown again, temp files removed,
/// partial transcripts kept.
struct Interrupt(Vec<tokio::signal::unix::Signal>);

impl Interrupt {
    fn new() -> Self {
        use tokio::signal::unix::{SignalKind, signal};
        let kinds = [SignalKind::interrupt(), SignalKind::terminate(), SignalKind::hangup()];
        Self(kinds.into_iter().filter_map(|k| signal(k).ok()).collect())
    }

    async fn recv(&mut self) {
        if self.0.is_empty() {
            return std::future::pending().await;
        }
        let waits = self.0.iter_mut().map(|s| Box::pin(s.recv()));
        futures::future::select_all(waits).await;
    }
}
