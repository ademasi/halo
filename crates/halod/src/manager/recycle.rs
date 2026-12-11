//! Restarting halod to free the device.
//!
//! Measured on the Hailo-10H (HailoRT 5.4.0, 2026-10-10): inside one
//! process, an LLM/VLM opened after another one was closed fails
//! (HAILO_COMMUNICATION_CLOSED while its HEF streams in, or
//! HAILO_SHUTDOWN_EVENT_SIGNALED), even when it is the same model minutes
//! later, and the chip can stay degraded until the process exits. Closing a
//! GenAI model (Whisper, LLM, VLM) also gives back almost none of its device
//! memory (Qwen2.5-1.5B: 70 of 2500 MB); only the process exiting does. The
//! first GenAI load of a fresh process always works, and classic nets
//! (vision nets, manifest ASR models) load and unload normally (HailoRT 5.5,
//! 2026-12-11: but every model keeps its network groups until the process
//! exits, see `budget`).
//!
//! So halod never closes a GenAI model while it runs. When the chip should
//! be freed (an explicit unload, every GenAI model idle for
//! `genai_idle_recycle_s`, a load that only fits after a restart (see
//! `budget`), a failed GenAI load or a model thread panic), the manager
//! notes why; new requests then get 503 with Retry-After, and once nothing
//! runs [`Manager::recycle_requested`] resolves. `main` closes every model
//! and exits with [`EXIT_RECYCLE`]; systemd starts a fresh halod with
//! nothing loaded but the pinned models.

use std::time::Duration;

use halo_proto::{Event, ModelState, now_ms};
use tracing::info;

use super::{Inner, Manager};

/// Exit status of a restart to free the device (EX_TEMPFAIL). The unit
/// restarts on it (`RestartForceExitStatus=75`).
pub const EXIT_RECYCLE: i32 = 75;

impl Inner {
    /// Decide to restart. The first reason sticks; dashboards hear of it at
    /// once through a `status` event.
    pub(super) fn request_recycle(&self, why: String) {
        {
            let mut pending = self.recycle.lock();
            if pending.is_some() {
                return;
            }
            info!("halod will restart to free the device: {why}");
            *pending = Some(why);
        }
        self.emit(Event::Status(self.status()));
    }

    pub(super) fn restarting(&self) -> Option<String> {
        self.recycle.lock().clone()
    }

    /// The idle trigger, called by the sweep: every loaded GenAI model idle
    /// for `genai_idle_recycle_s`, none pinned, and no request or load under
    /// way. A pinned ASR/LLM/VLM of either backend (a pinned Cohere too)
    /// keeps halod up: the restart would cost it a reload of seconds.
    pub(super) fn check_idle_recycle(&self) {
        let Some(after) = self.cfg.genai_idle_recycle() else {
            return;
        };
        let now = now_ms();
        let slots = self.slots.lock();
        let pinned_speech_or_language = slots
            .iter()
            .any(|s| s.spec.pinned && s.spec.kind.is_genai() && s.worker.is_some());
        let mut genai = slots.iter().filter(|s| s.genai && s.worker.is_some()).peekable();
        if pinned_speech_or_language || genai.peek().is_none() {
            return;
        }
        let idle = genai.all(|s| {
            !s.spec.pinned
                && s.state == ModelState::Ready
                && s.queue_len() == 0
                && now.saturating_sub(s.last_used.unwrap_or(0)) >= after.as_millis() as u64
        });
        let moving = slots
            .iter()
            .any(|s| matches!(s.state, ModelState::Loading | ModelState::Unloading | ModelState::Busy));
        drop(slots);
        if idle && !moving && self.records.lock().active().is_empty() {
            self.request_recycle(format!("idle for {}", humantime::format_duration(after)));
        }
    }
}

impl Manager {
    /// Resolves, with the reason, once a restart was decided and nothing
    /// runs or loads any more.
    pub async fn recycle_requested(&self) -> String {
        let inner = &self.inner;
        loop {
            tokio::time::sleep(Duration::from_millis(200)).await;
            let Some(why) = inner.restarting() else {
                continue;
            };
            let loading = inner.slots.lock().iter().any(|s| s.state == ModelState::Loading);
            if !loading && inner.records.lock().active().is_empty() {
                return why;
            }
        }
    }

    /// Why halod is about to restart, if it is.
    pub fn restarting(&self) -> Option<String> {
        self.inner.restarting()
    }
}
