//! A loaded model's FIFO job queue, shared between the async side (push,
//! abort, sweep) and the model's OS thread (blocking pop).

use std::collections::VecDeque;

use parking_lot::{Condvar, Mutex};

use super::worker::Work;

#[derive(Default)]
pub(super) struct Queue {
    state: Mutex<State>,
    ready: Condvar,
}

#[derive(Default)]
struct State {
    items: VecDeque<Work>,
    closed: bool,
}

impl Queue {
    /// Append a job; gives it back if the queue is closed.
    pub fn push(&self, work: Work) -> Result<(), Box<Work>> {
        let mut s = self.state.lock();
        if s.closed {
            return Err(Box::new(work));
        }
        s.items.push_back(work);
        self.ready.notify_one();
        Ok(())
    }

    /// Next job, blocking. None once the queue is closed and drained.
    pub fn pop(&self) -> Option<Work> {
        let mut s = self.state.lock();
        loop {
            if let Some(w) = s.items.pop_front() {
                return Some(w);
            }
            if s.closed {
                return None;
            }
            self.ready.wait(&mut s);
        }
    }

    /// Refuse new jobs; the thread finishes the queued ones, then exits.
    pub fn close(&self) {
        self.state.lock().closed = true;
        self.ready.notify_all();
    }

    pub fn len(&self) -> usize {
        self.state.lock().items.len()
    }

    pub fn remove(&self, id: &str) -> Option<Work> {
        let mut s = self.state.lock();
        let i = s.items.iter().position(|w| w.id == id)?;
        s.items.remove(i)
    }

    /// Take out the jobs whose client has gone away.
    pub fn take_abandoned(&self) -> Vec<Work> {
        let mut s = self.state.lock();
        let (gone, keep): (VecDeque<_>, VecDeque<_>) =
            std::mem::take(&mut s.items).into_iter().partition(|w| w.tx.is_closed());
        s.items = keep;
        gone.into()
    }
}
