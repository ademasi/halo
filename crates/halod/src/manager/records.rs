//! Request records: the active ones plus the last [`KEEP`] finished.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use halo_proto::{RequestRecord, RequestState, now_ms};

pub const KEEP: usize = 200;
/// Minimum gap between two progress events of one request.
const EMIT_EVERY: Duration = Duration::from_millis(250);

pub struct Active {
    pub record: RequestRecord,
    pub abort: Arc<AtomicBool>,
    pub running_since: Option<Instant>,
    last_emit: Option<Instant>,
}

#[derive(Default)]
pub struct Records {
    active: Vec<Active>,
    recent: VecDeque<RequestRecord>,
}

impl Records {
    pub fn add(&mut self, record: RequestRecord, abort: Arc<AtomicBool>) {
        self.active.push(Active {
            record,
            abort,
            running_since: None,
            last_emit: None,
        });
    }

    pub fn get_mut(&mut self, id: &str) -> Option<&mut Active> {
        self.active.iter_mut().find(|a| a.record.id == id)
    }

    /// Abort flag and model of an active request.
    pub fn abort_target(&self, id: &str) -> Option<(Arc<AtomicBool>, String)> {
        self.active
            .iter()
            .find(|a| a.record.id == id)
            .map(|a| (a.abort.clone(), a.record.model.clone()))
    }

    /// Apply `f`; returns the record if an event is due (always when `force`).
    pub fn update(&mut self, id: &str, force: bool, f: impl FnOnce(&mut Active)) -> Option<RequestRecord> {
        let a = self.get_mut(id)?;
        f(a);
        let due = force || a.last_emit.is_none_or(|t| t.elapsed() >= EMIT_EVERY);
        due.then(|| {
            a.last_emit = Some(Instant::now());
            a.record.clone()
        })
    }

    /// Move to the finished list.
    pub fn finish(&mut self, id: &str, state: RequestState, error: Option<String>) -> Option<RequestRecord> {
        let i = self.active.iter().position(|a| a.record.id == id)?;
        let mut r = self.active.remove(i).record;
        r.state = state;
        r.error = error;
        r.finished_at = Some(now_ms());
        self.recent.push_front(r.clone());
        self.recent.truncate(KEEP);
        Some(r)
    }

    pub fn active(&self) -> Vec<RequestRecord> {
        self.active.iter().map(|a| a.record.clone()).collect()
    }

    pub fn recent(&self) -> Vec<RequestRecord> {
        self.recent.iter().cloned().collect()
    }
}
