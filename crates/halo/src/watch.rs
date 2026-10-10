//! A light `/halo/status` poll that one-shot commands run while they wait
//! for an answer, to show what the server is doing meanwhile: loading the
//! model on its first request, or restarting to free the chip.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use halo_proto::{ModelKind, ModelState};
use tokio::task::JoinHandle;

use crate::api::Client;

/// What the last poll saw.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Seen {
    /// Models being loaded, with their kind.
    pub loading: Vec<(String, ModelKind)>,
    /// Why halod is restarting, while it is (or while it does not answer
    /// after having said so).
    pub restarting: Option<String>,
}

impl Seen {
    /// The first model of one of `kinds` that is loading.
    pub fn loading_of(&self, kinds: &[ModelKind]) -> Option<&str> {
        self.loading
            .iter()
            .find(|(_, k)| kinds.contains(k))
            .map(|(id, _)| id.as_str())
    }
}

/// Polls until dropped.
pub struct Watch {
    seen: Arc<Mutex<Seen>>,
    task: JoinHandle<()>,
    pub started: Instant,
}

impl Watch {
    pub fn start(client: &Client, every: Duration) -> Self {
        let seen = Arc::new(Mutex::new(Seen::default()));
        let (client, shared) = (client.clone(), seen.clone());
        let task = tokio::spawn(async move {
            loop {
                match client.status_once().await {
                    Ok(s) => {
                        let loading = s
                            .models
                            .iter()
                            .filter(|m| m.state == ModelState::Loading)
                            .map(|m| (m.id.clone(), m.kind))
                            .collect();
                        *shared.lock().unwrap_or_else(PoisonError::into_inner) = Seen {
                            loading,
                            restarting: s.restarting,
                        };
                    }
                    // Gone between two processes: keep the last reason.
                    Err(_) => shared.lock().unwrap_or_else(PoisonError::into_inner).loading.clear(),
                }
                tokio::time::sleep(every).await;
            }
        });
        Self {
            seen,
            task,
            started: Instant::now(),
        }
    }

    pub fn seen(&self) -> Seen {
        self.seen.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        self.task.abort();
    }
}
