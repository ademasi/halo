//! Loading, unloading, the RAM guard, the one-LLM rule, idle unload of
//! classic nets and pinned models. The device budget is in `budget`.

use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use halo_hailo::Error;
use halo_proto::{ModelState, RequestState, now_ms};
use tokio::sync::{oneshot, watch};
use tracing::{info, warn};

use super::failures;
use super::queue::Queue;
use super::worker::{self, Work};
use super::{Inner, MAX_QUEUED, MAX_RETRY_DELAY, ManagerError, Worker};

/// How often a job with patience looks for room in a full queue.
const QUEUE_POLL: Duration = Duration::from_millis(10);

impl Inner {
    /// Load `model` if needed and append `work` to its queue. A full queue
    /// refuses the job, at once or once it stayed full for `patience`.
    pub(super) async fn enqueue(
        self: &Arc<Self>,
        model: &str,
        work: Work,
        patience: Duration,
    ) -> Result<(), ManagerError> {
        let lock = self.lock_of(model)?;
        let deadline = Instant::now() + patience;
        loop {
            let guard = lock.lock().await;
            if let Err(e) = self.load_locked(model).await {
                self.finish_record(&work.id, RequestState::Failed, Some(e.to_string()), |_| {});
                return Err(e);
            }
            if work.abort.load(std::sync::atomic::Ordering::Relaxed) || work.tx.is_closed() {
                self.cancel_queued(model, work);
                return Ok(());
            }
            let queued = self.queue_of(model).map_or(0, |q| q.len());
            if queued >= MAX_QUEUED {
                let restarting = self.restarting();
                if restarting.is_none() && Instant::now() < deadline {
                    drop(guard);
                    tokio::time::sleep(QUEUE_POLL).await;
                    continue;
                }
                let e = match restarting {
                    Some(why) => ManagerError::Restarting(why),
                    None => ManagerError::QueueFull {
                        model: model.into(),
                        queued,
                    },
                };
                self.finish_record(&work.id, RequestState::Failed, Some(e.to_string()), |_| {});
                return Err(e);
            }
            let pushed = match self.queue_of(model) {
                Some(q) => q.push(work),
                None => Err(Box::new(work)),
            };
            if let Err(work) = pushed {
                let e = ManagerError::from(Error::Runtime(format!("model {model} is not running")));
                self.finish_record(&work.id, RequestState::Failed, Some(e.to_string()), |_| {});
                return Err(e);
            }
            self.emit_model(model);
            return Ok(());
        }
    }

    pub(super) async fn load(self: &Arc<Self>, id: &str) -> Result<(), ManagerError> {
        let lock = self.lock_of(id)?;
        let _guard = lock.lock().await;
        self.load_locked(id).await
    }

    /// Unload a classic net; for a loaded GenAI model decide to restart
    /// instead and return why (see `recycle`).
    pub(super) async fn unload(self: &Arc<Self>, id: &str) -> Result<Option<String>, ManagerError> {
        let (genai, loaded) = self
            .with_slot(id, |s| (s.genai, s.worker.is_some() || s.state == ModelState::Loading))
            .ok_or_else(|| ManagerError::UnknownModel(id.into()))?;
        if genai {
            if !loaded {
                return Ok(None);
            }
            let why = format!("unload {id}");
            self.request_recycle(why.clone());
            return Ok(Some(why));
        }
        self.close(id).await;
        Ok(None)
    }

    /// Close a model in this process, after its queued jobs: classic nets,
    /// and every model when halod exits.
    pub(super) async fn close(self: &Arc<Self>, id: &str) {
        let Ok(lock) = self.lock_of(id) else { return };
        let _guard = lock.lock().await;
        self.unload_locked(id).await;
    }

    /// Refuse loads while halod is about to restart or the device is stuck.
    fn check_open(&self) -> Result<(), ManagerError> {
        if let Some(why) = self.restarting() {
            return Err(ManagerError::Restarting(why));
        }
        match self.health.error() {
            Some(msg) => Err(ManagerError::DeviceUnavailable(msg)),
            None => Ok(()),
        }
    }

    /// The caller holds the model's lock.
    async fn load_locked(self: &Arc<Self>, id: &str) -> Result<(), ManagerError> {
        let (kind, genai, hef, host_mb, loaded) = self
            .with_slot(id, |s| {
                (s.spec.kind, s.genai, s.hef.clone(), s.host_mb, s.worker.is_some())
            })
            .ok_or_else(|| ManagerError::UnknownModel(id.into()))?;
        if loaded {
            return Ok(());
        }
        self.check_present(id)?;
        self.check_open()?;
        let _gate = self.load_gate.lock().await;
        self.check_open()?;
        if kind.is_generative() {
            self.check_llm_slot(id)?;
        }
        self.refresh_footprint(id).await;
        self.fit_device(id).await?;
        self.make_room(id, host_mb).await?;

        // From here it counts as on the device until the restart, even if
        // the load fails: a failure can come after some of its nets were
        // configured, and those stay.
        self.with_slot(id, |s| s.configured = true);
        self.set_state(id, ModelState::Loading);
        let t0 = Instant::now();
        let (ready_tx, ready_rx) = oneshot::channel();
        let (exit_tx, exit_rx) = watch::channel(());
        let queue = Arc::new(Queue::default());
        let (lanes, net_options) = self
            .with_slot(id, |s| (s.spec.lanes(), s.spec.net_options()))
            .unwrap_or_default();
        let thread = worker::Thread {
            inner: Arc::downgrade(self),
            device: self.device.clone(),
            model: id.into(),
            kind,
            hef,
            lanes,
            net_options,
            ready: ready_tx,
            queue: queue.clone(),
            exited: exit_tx,
        };
        let spawned = std::thread::Builder::new()
            .name(format!("m:{id}"))
            .spawn(move || thread.run());
        let result = match spawned {
            Ok(_) => ready_rx
                .await
                .unwrap_or_else(|_| Err(Error::Runtime("model thread panicked".into()))),
            Err(e) => Err(Error::Runtime(format!("cannot spawn model thread: {e}"))),
        };
        let failed_loads = self.opts.failed_loads.as_deref();
        match result {
            Ok(opened) => {
                if genai {
                    failures::record(failed_loads, false);
                }
                self.with_slot(id, |s| {
                    s.worker = Some(Worker { queue, exited: exit_rx });
                    s.frame_shape = opened.frame_shape;
                    s.max_context = opened.max_context;
                    s.loaded_since = Some(now_ms());
                    s.last_used = Some(now_ms());
                    s.state = ModelState::Ready;
                    s.device_mb = super::device_mb_estimate(&s.spec, &s.hef);
                });
                self.emit_model(id);
                let secs = t0.elapsed().as_secs_f32();
                if kind.is_vision_net() {
                    let queue = opened
                        .device_queue
                        .map(|q| format!(", device queue {q}"))
                        .unwrap_or_default();
                    info!("loaded {id} in {secs:.1} s ({} lanes{queue})", opened.lanes);
                } else {
                    info!("loaded {id} in {secs:.1} s");
                }
                Ok(())
            }
            Err(e) => {
                warn!("loading {id} failed: {e}");
                self.set_state(id, ModelState::Error { msg: e.to_string() });
                // A failed GenAI load can leave the chip degraded until the
                // process exits; the next try belongs to a fresh halod.
                if genai && matches!(e, Error::Runtime(_)) {
                    failures::record(failed_loads, true);
                    let why = format!("loading {id} failed: {e}");
                    self.request_recycle(why.clone());
                    return Err(ManagerError::Restarting(why));
                }
                Err(e.into())
            }
        }
    }

    /// Fails with `Absent` unless the HEF is on disk; keeps the state in sync
    /// with files that appeared or vanished since start.
    fn check_present(&self, id: &str) -> Result<(), ManagerError> {
        let (state, hef) = self
            .with_slot(id, |s| (s.state.clone(), s.hef.clone()))
            .ok_or_else(|| ManagerError::UnknownModel(id.into()))?;
        if matches!(state, ModelState::Downloading { .. }) {
            return Err(ManagerError::Absent(id.into()));
        }
        let present = if self.opts.assume_present {
            state != ModelState::Absent
        } else {
            hef.exists()
        };
        match (present, state == ModelState::Absent) {
            (true, true) => self.set_state(id, ModelState::Unloaded),
            (false, false) => self.set_state(id, ModelState::Absent),
            _ => {}
        }
        if present {
            Ok(())
        } else {
            Err(ManagerError::Absent(id.into()))
        }
    }

    /// Count the model's network groups and estimate its device memory
    /// again, from its files as they are now (pulled, replaced).
    async fn refresh_footprint(&self, id: &str) {
        let Some((spec, hef)) = self.with_slot(id, |s| (s.spec.clone(), s.hef.clone())) else {
            return;
        };
        let device = self.device.clone();
        let counted = tokio::task::spawn_blocking(move || {
            (
                super::network_groups_of(&*device, &spec, &hef),
                super::device_mb_estimate(&spec, &hef),
            )
        })
        .await;
        if let Ok((network_groups, device_mb)) = counted {
            self.with_slot(id, |s| {
                s.network_groups = network_groups;
                s.device_mb = device_mb;
            });
        }
    }

    /// RAM guard: unload idle models, least recently used first, until
    /// loading `need_mb` leaves `min_free_mb`; refuse if that is not enough.
    async fn make_room(self: &Arc<Self>, id: &str, need_mb: u64) -> Result<(), ManagerError> {
        if !self.opts.ram_guard {
            return Ok(());
        }
        let min_free_mb = self.cfg.min_free_mb;
        let mut tried = Vec::new();
        loop {
            let (available_mb, _) = (self.opts.meminfo)();
            if available_mb >= need_mb + min_free_mb {
                return Ok(());
            }
            // Only classic nets: closing a GenAI model frees nothing.
            let victim = self
                .slots
                .lock()
                .iter()
                .filter(|s| s.is_idle() && !s.genai)
                .filter(|s| s.spec.id != id && !tried.contains(&s.spec.id))
                .min_by_key(|s| s.last_used.unwrap_or(0))
                .map(|s| s.spec.id.clone());
            let Some(victim) = victim else {
                let e = ManagerError::OutOfMemory {
                    model: id.into(),
                    need_mb,
                    available_mb,
                    min_free_mb,
                };
                warn!("{e}");
                return Err(e);
            };
            info!("unloading idle {victim} to make room for {id} ({available_mb} MB available, {need_mb} MB needed)");
            self.unload_if_idle(&victim).await;
            tried.push(victim);
        }
    }

    /// The device holds one LLM/VLM, and one cannot follow another in the
    /// same process: refuse `id` while another one is loaded. The caller
    /// holds the load gate, so no other load is under way.
    fn check_llm_slot(&self, id: &str) -> Result<(), ManagerError> {
        let holder = self
            .slots
            .lock()
            .iter()
            .find(|s| s.spec.id != id && s.spec.kind.is_generative() && s.worker.is_some())
            .map(|s| s.spec.id.clone());
        match holder {
            Some(holder) => Err(ManagerError::LlmSlotTaken {
                model: id.into(),
                holder,
            }),
            None => Ok(()),
        }
    }

    /// Unload `id` if it is still idle and nobody else is loading/unloading
    /// or queueing on it. True if it was unloaded.
    async fn unload_if_idle(&self, id: &str) -> bool {
        let Ok(lock) = self.lock_of(id) else {
            return false;
        };
        let Ok(_guard) = lock.try_lock() else {
            return false;
        };
        if !self.with_slot(id, |s| s.is_idle()).unwrap_or(false) {
            return false;
        }
        self.unload_locked(id).await;
        true
    }

    /// Close the queue, let the lanes finish what is queued, wait for them to
    /// release the model. The caller holds the model's lock.
    async fn unload_locked(&self, id: &str) {
        let worker = self
            .with_slot(id, |s| s.worker.as_ref().map(|w| (w.queue.clone(), w.exited.clone())))
            .flatten();
        let Some((queue, mut exited)) = worker else {
            return;
        };
        self.set_state(id, ModelState::Unloading);
        queue.close();
        // Err once every lane's thread dropped its sender, i.e. has exited.
        let _ = exited.changed().await;
        self.with_slot(id, |s| {
            s.worker = None;
            s.running = 0;
            s.loaded_since = None;
            s.frame_shape = None;
            s.max_context = None;
            s.state = ModelState::Unloaded;
        });
        self.emit_model(id);
        info!("unloaded {id}");
    }

    /// Periodic housekeeping: drop queued jobs whose client went away,
    /// unload vision nets idle for `vision_idle_unload_s` and manifest ASR
    /// models idle for `genai_idle_recycle_s`, and restart once the GenAI
    /// models have been idle long enough.
    pub(super) fn sweep(self: &Arc<Self>) {
        let queues: Vec<_> = self
            .slots
            .lock()
            .iter()
            .filter_map(|s| s.worker.as_ref().map(|w| (s.spec.id.clone(), w.queue.clone())))
            .collect();
        for (model, queue) in queues {
            for work in queue.take_abandoned() {
                self.cancel_queued(&model, work);
            }
        }

        self.check_idle_recycle();
        let (vision, asr) = (self.cfg.vision_idle_unload(), self.cfg.genai_idle_recycle());
        let now = now_ms();
        let expired: Vec<String> = self
            .slots
            .lock()
            .iter()
            .filter(|s| s.is_idle() && !s.genai)
            .filter(|s| {
                let after = if s.spec.kind.is_vision_net() { vision } else { asr };
                after.is_some_and(|a| now.saturating_sub(s.last_used.unwrap_or(0)) >= a.as_millis() as u64)
            })
            .map(|s| s.spec.id.clone())
            .collect();
        for id in expired {
            let inner = self.clone();
            tokio::spawn(async move {
                if inner.unload_if_idle(&id).await {
                    info!("{id} was idle, unloaded it");
                }
            });
        }
    }
}

/// Load a pinned model, retrying with backoff while the device is busy, the
/// host is short of memory or the runtime fails; gives up on errors a retry
/// cannot fix (missing or bad HEF). A pinned GenAI model first waits out
/// the GenAI loads that failed in earlier processes (see `failures`).
pub(super) async fn load_pinned(inner: Weak<Inner>, id: String) {
    let Some(strong) = inner.upgrade() else { return };
    let mut delay = strong.opts.retry_delay;
    let failed = match strong.with_slot(&id, |s| s.genai) {
        Some(true) => failures::count(strong.opts.failed_loads.as_deref()),
        _ => 0,
    };
    drop(strong);
    let wait = failures::hold_back(failed, delay);
    if !wait.is_zero() {
        warn!(
            "{failed} GenAI load(s) failed in a row before this start; loading pinned {id} in {} s",
            wait.as_secs_f32()
        );
        tokio::time::sleep(wait).await;
    }
    loop {
        let Some(strong) = inner.upgrade() else { return };
        let err = match strong.load(&id).await {
            Ok(()) => return,
            Err(e) => e,
        };
        drop(strong);
        let retry = matches!(
            err,
            ManagerError::OutOfMemory { .. }
                | ManagerError::DeviceUnavailable(_)
                | ManagerError::DeviceFull { permanent: false, .. }
                | ManagerError::Backend(Error::DeviceBusy | Error::Runtime(_))
        );
        if !retry {
            warn!("pinned model {id} not loaded: {err}");
            if let (ManagerError::DeviceFull { msg, .. }, Some(strong)) = (&err, inner.upgrade()) {
                strong.set_state(&id, ModelState::Error { msg: msg.clone() });
            }
            return;
        }
        warn!(
            "pinned model {id} not loaded ({err}), retrying in {} s",
            delay.as_secs_f32()
        );
        tokio::time::sleep(delay).await;
        delay = (delay * 2).min(MAX_RETRY_DELAY);
    }
}
