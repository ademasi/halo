//! Model manager: the catalog, loading and unloading, one FIFO queue per
//! loaded model with one OS thread per lane (vision nets have
//! `concurrency` lanes, every other model one), and the request records the
//! dashboard shows.
//!
//! Models load on their first request. Classic nets (vision nets, and ASR
//! models given as a manifest of nets: Cohere, Parakeet) unload when idle.
//! HailoRT GenAI models (Whisper, LLM, VLM) are never unloaded inside a
//! running halod: on the Hailo-10H a GenAI model opened after another one
//! was closed fails to load and can leave the chip degraded, and closing one
//! gives almost none of its device memory back. To free the chip halod
//! restarts instead (see `recycle`). The device takes one LLM/VLM at a time;
//! a request for a second one is refused with 409, never swapped in. A load
//! must fit the device's network groups and memory, which any model keeps
//! from its first load until the restart (see `budget`).
//!
//! Locking: `slots` and `records` are short parking_lot locks, never held
//! across an await (lock order slots → queue). Each model also has an async
//! lock that serializes its load, unload and enqueue, and `load_gate` lets
//! one model load at a time so the RAM guard and the device budget see the
//! previous load's cost.

mod budget;
mod failures;
mod health;
mod lifecycle;
mod pull;
mod queue;
mod records;
mod recycle;
mod sys;
mod worker;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use halo_hailo::{AsrOptions, Device, GenParams, GenStats, Segment};
use halo_proto::{
    DeviceStatus, Event, ModelInfo, ModelKind, ModelState, RequestRecord, RequestState, Status, VisionTask,
    WyomingStatus, now_ms,
};
use parking_lot::Mutex;
use tokio::sync::{broadcast, mpsc, watch};
use tracing::{info, warn};

use crate::config::{Config, ModelSpec, STREAMED_HEF_MB};
use health::{Change, HANG_AFTER, Health};
use queue::Queue;
use records::Records;

pub use recycle::EXIT_RECYCLE;
pub use sys::{meminfo, rss_mb};

/// Context of llm/vlm models until a loaded model reports its own.
pub const DEFAULT_CONTEXT: u32 = 2048;
/// Buffered events per job before the model thread waits for the client.
const JOB_EVENT_BUFFER: usize = 256;
/// Requests waiting for one model beyond which new ones get 503 (each may
/// hold an hour of decoded audio).
pub const MAX_QUEUED: usize = 32;
/// The device memory is read along with every this-many temperature reads.
const MEMORY_READ_EVERY: u32 = 10;

/// An encoded image (JPEG/PNG/WebP bytes) for the VLM; the manager decodes
/// it and resizes it to the model's frame shape.
pub type FrameInput = Vec<u8>;

/// Work for one model.
pub enum Job {
    /// 16 kHz mono audio of any length (the backend chunks it).
    Asr {
        pcm: Vec<f32>,
        opts: AsrOptions,
    },
    /// `messages`/`tools`: JSON strings as described on [`halo_hailo::Llm`].
    /// Non-empty `frames` need a vlm model.
    Chat {
        messages: Vec<String>,
        tools: Vec<String>,
        params: GenParams,
        frames: Vec<FrameInput>,
    },
    /// `image` is the original image; the response JSON is in its pixels.
    Vision {
        task: VisionTask,
        image: image::RgbImage,
        threshold: Option<f32>,
        top_k: Option<u32>,
    },
    CountTokens {
        messages: Vec<String>,
        tools: Vec<String>,
    },
}

impl Job {
    fn fits(&self, kind: ModelKind) -> bool {
        match self {
            Job::Asr { .. } => kind == ModelKind::Asr,
            Job::Chat { frames, .. } => kind == ModelKind::Vlm || (kind == ModelKind::Llm && frames.is_empty()),
            Job::CountTokens { .. } => kind.is_generative(),
            Job::Vision { task, .. } => task.model_kind() == kind,
        }
    }
}

/// What a [`JobHandle`] receives, in order: `Started` once the job leaves the
/// queue, then `Segment`/`Progress` (asr) or `Delta` (chat), then exactly one
/// `Done` or `Failed`. A job aborted while still queued only gets
/// `Failed(Aborted)`.
#[derive(Debug, Clone)]
pub enum JobEvent {
    Started,
    Segment(Segment),
    Progress(f32),
    Delta(String),
    Done(JobOutput),
    Failed(halo_hailo::Error),
}

#[derive(Debug, Clone)]
pub enum JobOutput {
    Asr(Vec<Segment>),
    /// `finish == Finish::Aborted` when the job was aborted mid-generation.
    Chat(GenStats),
    /// The endpoint's response body (`DetectResponse`, `FacesResponse`, …).
    Vision(serde_json::Value),
    Tokens(u32),
}

/// A submitted job. Dropping it (e.g. the HTTP client went away) aborts the
/// job at the next chunk/token, or within a tick while it is still queued.
pub struct JobHandle {
    /// Request id, as in `RequestRecord::id` and `POST /halo/requests/{id}/abort`.
    pub id: String,
    pub events: mpsc::Receiver<JobEvent>,
}

impl JobHandle {
    /// Wait for the outcome, discarding intermediate events.
    pub async fn finish(mut self) -> Result<JobOutput, halo_hailo::Error> {
        while let Some(ev) = self.events.recv().await {
            match ev {
                JobEvent::Done(out) => return Ok(out),
                JobEvent::Failed(e) => return Err(e),
                _ => {}
            }
        }
        Err(halo_hailo::Error::Runtime(
            "model thread stopped without an answer".into(),
        ))
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ManagerError {
    #[error("unknown model \"{0}\"")]
    UnknownModel(String),
    #[error("model {model} is a {kind} model and cannot serve this request")]
    WrongKind { model: String, kind: ModelKind },
    #[error("model {0} is not downloaded (POST /halo/models/{0}/pull)")]
    Absent(String),
    #[error(
        "not enough memory to load {model}: it needs ~{need_mb} MB, {available_mb} MB are available and {min_free_mb} MB must stay free"
    )]
    OutOfMemory {
        model: String,
        need_mb: u64,
        available_mb: u64,
        min_free_mb: u64,
    },
    /// Downloading a HEF failed (network, HTTP status, disk).
    #[error("pull failed: {0}")]
    Pull(String),
    /// halod restarts to free the device (see `recycle`); retry shortly.
    #[error("halod is restarting ({0}); retry in a few seconds")]
    Restarting(String),
    /// The device holds one LLM/VLM at a time and halod does not swap them.
    #[error("{holder} is loaded; unload it first (halod restarts to free the chip), then {model} can load")]
    LlmSlotTaken { model: String, holder: String },
    /// The model's network groups or device memory do not fit beside the
    /// models on the device, and a restart may not make room (see `budget`).
    /// `permanent`: it cannot fit beside the pinned models.
    #[error("{msg}")]
    DeviceFull {
        model: String,
        msg: String,
        permanent: bool,
    },
    /// The device stopped answering (see `health`).
    #[error("{0}")]
    DeviceUnavailable(String),
    #[error("{model} already has {queued} requests waiting; retry later")]
    QueueFull { model: String, queued: usize },
    #[error(transparent)]
    Backend(#[from] halo_hailo::Error),
}

impl ManagerError {
    pub fn status_code(&self) -> StatusCode {
        use halo_hailo::Error as E;
        match self {
            Self::UnknownModel(_) => StatusCode::NOT_FOUND,
            Self::WrongKind { .. } | Self::Backend(E::ContextOverflow { .. } | E::Unsupported(_)) => {
                StatusCode::BAD_REQUEST
            }
            Self::Absent(_) | Self::LlmSlotTaken { .. } | Self::DeviceFull { permanent: true, .. } => {
                StatusCode::CONFLICT
            }
            Self::OutOfMemory { .. }
            | Self::DeviceFull { permanent: false, .. }
            | Self::Restarting(_)
            | Self::DeviceUnavailable(_)
            | Self::QueueFull { .. }
            | Self::Backend(E::DeviceBusy) => StatusCode::SERVICE_UNAVAILABLE,
            Self::Pull(_) => StatusCode::BAD_GATEWAY,
            Self::Backend(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    /// OpenAI-style error `type`.
    pub fn error_type(&self) -> &'static str {
        match self.status_code() {
            StatusCode::NOT_FOUND => "not_found_error",
            StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
            s if s.is_client_error() => "invalid_request_error",
            _ => "server_error",
        }
    }
}

/// `(MemAvailable, MemTotal)` of the host in MB.
pub type MemInfoFn = Arc<dyn Fn() -> (u64, u64) + Send + Sync>;

/// Behaviour beyond the config. [`Manager::new`] derives it from `fake`;
/// tests build their own for [`Manager::with_options`].
#[derive(Clone)]
pub struct Options {
    /// Every HEF counts as downloaded and pulls are simulated.
    pub assume_present: bool,
    /// Before a load, unload idle models and refuse if MemAvailable −
    /// host_mb would drop below `min_free_mb`.
    pub ram_guard: bool,
    pub meminfo: MemInfoFn,
    /// Period of the idle sweep, and of device temperature reads while the
    /// device answers.
    pub tick: Duration,
    /// First retry delay for pinned loads (doubles up to [`MAX_RETRY_DELAY`]).
    pub retry_delay: Duration,
    /// File that counts failed GenAI loads across restarts, so that pinned
    /// GenAI loads back off (see `failures`); None = not counted.
    pub failed_loads: Option<PathBuf>,
    /// A model used this recently counts as in use for the device budget,
    /// so that a restart for room does not take down one serving a stream
    /// of requests in the gap between two of them (see `budget`).
    pub evict_grace: Duration,
}

/// Default [`Options::evict_grace`]: the `Retry-After` of the 503 that a
/// refusal for it gets.
pub const EVICT_GRACE: Duration = Duration::from_secs(5);

/// Longest wait between two attempts at loading a pinned model.
pub const MAX_RETRY_DELAY: Duration = Duration::from_secs(300);

impl Options {
    /// On the fake backend every model counts as downloaded, pulls are
    /// simulated, the RAM guard is off and failed loads are not counted.
    pub fn new(fake: bool) -> Self {
        let runtime_dir = dirs::runtime_dir().unwrap_or_else(std::env::temp_dir);
        Self {
            assume_present: fake,
            ram_guard: !fake,
            meminfo: Arc::new(meminfo),
            tick: Duration::from_secs(1),
            retry_delay: Duration::from_secs(5),
            failed_loads: (!fake).then(|| runtime_dir.join("halod.failed-loads")),
            evict_grace: EVICT_GRACE,
        }
    }
}

pub struct Manager {
    inner: Arc<Inner>,
}

struct Slot {
    spec: ModelSpec,
    hef: PathBuf,
    host_mb: u64,
    /// Estimated device memory once loaded.
    device_mb: u64,
    /// Network groups it configures on the device.
    network_groups: u32,
    /// HailoRT GenAI (Whisper, LLM, VLM): only a restart closes it.
    genai: bool,
    /// Loaded at least once since halod started: its network groups and
    /// most of its device memory stay taken until the process exits, loaded
    /// or not (see `budget`).
    configured: bool,
    state: ModelState,
    worker: Option<Worker>,
    /// Requests its lanes are running.
    running: u32,
    last_used: Option<u64>,
    loaded_since: Option<u64>,
    tok_per_s: Option<f32>,
    frame_shape: Option<(u32, u32, u32)>,
    max_context: Option<u32>,
}

/// The async side's handle on a model's threads.
struct Worker {
    queue: Arc<Queue>,
    /// Closed when every lane's thread has exited (model released).
    exited: watch::Receiver<()>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.queue.close();
    }
}

struct Inner {
    cfg: Arc<Config>,
    device: Arc<dyn Device>,
    events: broadcast::Sender<Event>,
    opts: Options,
    started: Instant,
    slots: Mutex<Vec<Slot>>,
    /// Per model: serializes load, unload and enqueue.
    locks: HashMap<String, Arc<tokio::sync::Mutex<()>>>,
    /// Per model: one pull at a time; a second caller waits for the first.
    pulls: HashMap<String, Arc<tokio::sync::Mutex<()>>>,
    load_gate: tokio::sync::Mutex<()>,
    records: Mutex<Records>,
    http: OnceLock<reqwest::Client>,
    /// Why halod restarts, once it was decided (see `recycle`).
    recycle: Mutex<Option<String>>,
    health: Health,
    /// Last `(used, total)` device memory reading, and temperature reads
    /// since it.
    device_memory: Mutex<(Option<(u64, u64)>, u32)>,
    /// Unix ms.
    started_at: u64,
    /// The Wyoming listener, shown in the status.
    wyoming: Mutex<Option<WyomingStatus>>,
}

impl Manager {
    pub fn new(cfg: Arc<Config>, device: Arc<dyn Device>, events: broadcast::Sender<Event>, fake: bool) -> Arc<Self> {
        Self::with_options(cfg, device, events, Options::new(fake))
    }

    pub fn with_options(
        cfg: Arc<Config>,
        device: Arc<dyn Device>,
        events: broadcast::Sender<Event>,
        opts: Options,
    ) -> Arc<Self> {
        for w in cfg.warnings() {
            warn!("config: {w}");
        }
        let slots = cfg
            .models
            .iter()
            .map(|spec| {
                let hef = cfg.hef_path(spec);
                let present = opts.assume_present || hef.exists();
                Slot {
                    host_mb: spec
                        .host_mb
                        .unwrap_or_else(|| host_mb_estimate(&*device, spec.kind, &hef)),
                    device_mb: device_mb_estimate(spec, &hef),
                    network_groups: network_groups_of(&*device, spec, &hef),
                    genai: halo_hailo::is_genai(spec.kind, &hef),
                    configured: false,
                    state: if present {
                        ModelState::Unloaded
                    } else {
                        ModelState::Absent
                    },
                    spec: spec.clone(),
                    hef,
                    worker: None,
                    running: 0,
                    last_used: None,
                    loaded_since: None,
                    tok_per_s: None,
                    frame_shape: None,
                    max_context: None,
                }
            })
            .collect();
        let per_model = || cfg.models.iter().map(|m| (m.id.clone(), Arc::default())).collect();
        let inner = Inner {
            locks: per_model(),
            pulls: per_model(),
            cfg,
            device,
            events,
            started: Instant::now(),
            slots: Mutex::new(slots),
            load_gate: tokio::sync::Mutex::new(()),
            records: Mutex::new(Records::default()),
            http: OnceLock::new(),
            recycle: Mutex::new(None),
            health: Health::new(opts.tick),
            device_memory: Mutex::new((None, MEMORY_READ_EVERY)),
            opts,
            started_at: now_ms(),
            wyoming: Mutex::new(None),
        };
        Arc::new(Self { inner: Arc::new(inner) })
    }

    /// Start background work: the 1 s `status` event, the device health
    /// check, the idle sweep (vision unloads, idle restarts, abandoned jobs)
    /// and pinned-model loads (retried while the device is busy or stuck, or
    /// memory is short). Call once, inside the tokio runtime.
    pub fn start(&self) {
        let weak = Arc::downgrade(&self.inner);
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(Duration::from_secs(1));
            loop {
                tick.tick().await;
                let Some(inner) = weak.upgrade() else { break };
                if inner.events.receiver_count() > 0 {
                    inner.emit(Event::Status(inner.status()));
                }
            }
        });
        let weak = Arc::downgrade(&self.inner);
        tokio::spawn(async move {
            loop {
                let Some(inner) = weak.upgrade() else { break };
                inner.check_device().await;
                let delay = inner.health.next_delay();
                drop(inner);
                tokio::time::sleep(delay).await;
            }
        });
        let weak = Arc::downgrade(&self.inner);
        tokio::spawn(async move {
            let Some(period) = weak.upgrade().map(|i| i.opts.tick) else {
                return;
            };
            let mut tick = tokio::time::interval(period);
            loop {
                tick.tick().await;
                let Some(inner) = weak.upgrade() else { break };
                inner.sweep();
            }
        });
        let weak = Arc::downgrade(&self.inner);
        tokio::spawn(async move {
            if let Some(inner) = weak.upgrade() {
                inner.check_pinned_fit().await;
            }
        });
        for spec in self.inner.cfg.models.iter().filter(|m| m.pinned) {
            tokio::spawn(lifecycle::load_pinned(Arc::downgrade(&self.inner), spec.id.clone()));
        }
    }

    /// Queue `job` on `model` (a catalog id, see [`Manager::resolve`]),
    /// loading the model first if needed. Returns once the job is queued; a
    /// full queue refuses it with [`ManagerError::QueueFull`].
    pub async fn submit(&self, model: &str, job: Job, peer: String) -> Result<JobHandle, ManagerError> {
        self.submit_waiting(model, job, peer, Duration::ZERO).await
    }

    /// [`Manager::submit`], but a full queue is waited out for up to
    /// `patience` before the job is refused. For the images of one request:
    /// the earlier ones drain the queue the later ones wait for, and failing
    /// the request would throw their results away.
    pub async fn submit_waiting(
        &self,
        model: &str,
        job: Job,
        peer: String,
        patience: Duration,
    ) -> Result<JobHandle, ManagerError> {
        let inner = &self.inner;
        let kind = inner
            .kind_of(model)
            .ok_or_else(|| ManagerError::UnknownModel(model.into()))?;
        if !job.fits(kind) {
            return Err(ManagerError::WrongKind {
                model: model.into(),
                kind,
            });
        }
        if let Some(why) = inner.restarting() {
            return Err(ManagerError::Restarting(why));
        }
        let id = format!("req_{}", uuid::Uuid::new_v4().simple());
        let abort = Arc::new(AtomicBool::new(false));
        if !matches!(job, Job::CountTokens { .. }) {
            let mut record = RequestRecord::new(&id, kind, model, peer);
            if let Job::Asr { pcm, .. } = &job {
                record.audio_s = Some(pcm.len() as f32 / 16_000.0);
            }
            inner.records.lock().add(record.clone(), abort.clone());
            inner.emit(Event::Request(record));
        }
        let (tx, events) = mpsc::channel(JOB_EVENT_BUFFER);
        let work = worker::Work {
            id: id.clone(),
            job,
            tx,
            abort,
        };
        let (inner, model) = (inner.clone(), model.to_owned());
        detached(async move { inner.enqueue(&model, work, patience).await }).await?;
        Ok(JobHandle { id, events })
    }

    /// Map a requested model name to a catalog id: exact id or alias first
    /// (case-insensitive); then names with `whisper` or `transcribe` →
    /// `default_asr`; anything else (`gpt-*`, `claude-*`, empty, unknown) →
    /// `default_chat`, or `default_vlm` when the request has images (also
    /// when the named model is a text-only llm).
    pub fn resolve(&self, requested: &str, has_images: bool) -> Result<String, ManagerError> {
        let cfg = &self.inner.cfg;
        let requested = requested.trim();
        let named = cfg.models.iter().find(|m| {
            m.id.eq_ignore_ascii_case(requested) || m.aliases.iter().any(|a| a.eq_ignore_ascii_case(requested))
        });
        let lower = requested.to_ascii_lowercase();
        let id = match named {
            Some(m) if has_images && m.kind == ModelKind::Llm => cfg.default_vlm.clone(),
            Some(m) => m.id.clone(),
            None if lower.contains("whisper") || lower.contains("transcribe") => cfg.default_asr.clone(),
            None if has_images => cfg.default_vlm.clone(),
            None => cfg.default_chat.clone(),
        };
        cfg.model(&id)
            .map(|m| m.id.clone())
            .ok_or_else(|| ManagerError::UnknownModel(requested.into()))
    }

    /// Default model for a kind: the configured default for asr/llm/vlm,
    /// otherwise the first catalog model of that kind.
    pub fn default_for(&self, kind: ModelKind) -> Option<String> {
        let cfg = &self.inner.cfg;
        let configured = match kind {
            ModelKind::Asr => Some(&cfg.default_asr),
            ModelKind::Llm => Some(&cfg.default_chat),
            ModelKind::Vlm => Some(&cfg.default_vlm),
            _ => None,
        };
        configured
            .and_then(|id| cfg.model(id))
            .or_else(|| cfg.models.iter().find(|m| m.kind == kind))
            .map(|m| m.id.clone())
    }

    pub fn models(&self) -> Vec<ModelInfo> {
        self.inner.slots.lock().iter().map(Slot::info).collect()
    }

    pub fn status(&self) -> Status {
        self.inner.status()
    }

    pub async fn load(&self, id: &str) -> Result<ModelInfo, ManagerError> {
        let (inner, owned) = (self.inner.clone(), id.to_owned());
        detached(async move { inner.load(&owned).await }).await?;
        self.inner.info(id)
    }

    /// Unload a classic net (vision, manifest ASR) after its queued
    /// requests. A GenAI model (Whisper, LLM, VLM) is never closed inside a
    /// running halod: unloading one makes halod restart once nothing runs
    /// (see `recycle`), and the second value is why it restarts.
    pub async fn unload(&self, id: &str) -> Result<(ModelInfo, Option<String>), ManagerError> {
        let (inner, owned) = (self.inner.clone(), id.to_owned());
        let restarting = detached(async move { inner.unload(&owned).await }).await?;
        Ok((self.inner.info(id)?, restarting))
    }

    /// Download the HEF from the catalog `url` if it is not on disk
    /// (simulated with `assume_present`). Progress goes out as `model` events.
    pub async fn pull(&self, id: &str) -> Result<ModelInfo, ManagerError> {
        let (inner, owned) = (self.inner.clone(), id.to_owned());
        detached(async move { inner.pull(&owned).await }).await?;
        self.inner.info(id)
    }

    /// Abort a queued or running request. False if it is not active.
    /// A queued request leaves its queue at once.
    pub fn abort(&self, request_id: &str) -> bool {
        let inner = &self.inner;
        let Some((flag, model)) = inner.records.lock().abort_target(request_id) else {
            return false;
        };
        flag.store(true, Ordering::Relaxed);
        if let Some(work) = inner.queue_of(&model).and_then(|q| q.remove(request_id)) {
            inner.cancel_queued(&model, work);
        }
        true
    }

    /// Abort every active request and close every loaded model, so the
    /// runtime releases them on the device instead of the process just
    /// exiting with them open. Gives up waiting after `timeout`.
    pub async fn shutdown(&self, timeout: Duration) {
        let active: Vec<String> = self.inner.records.lock().active().into_iter().map(|r| r.id).collect();
        for id in &active {
            self.abort(id);
        }
        let loaded: Vec<String> = self
            .inner
            .slots
            .lock()
            .iter()
            .filter(|s| s.worker.is_some())
            .map(|s| s.spec.id.clone())
            .collect();
        let unloads = loaded.iter().map(|id| self.inner.close(id));
        if tokio::time::timeout(timeout, futures::future::join_all(unloads))
            .await
            .is_err()
        {
            tracing::warn!("models still closing after {} s, exiting anyway", timeout.as_secs());
        }
    }

    /// Show the Wyoming listener in the status (None: it is off).
    pub fn set_wyoming(&self, status: Option<WyomingStatus>) {
        *self.inner.wyoming.lock() = status;
    }

    /// Change the Wyoming listener's status shown, if it is on.
    pub fn update_wyoming(&self, f: impl FnOnce(&mut WyomingStatus)) {
        if let Some(w) = self.inner.wyoming.lock().as_mut() {
            f(w);
        }
    }

    /// (h, w, c) VLM input frame, known once the model is loaded.
    pub fn frame_shape(&self, model: &str) -> Option<(u32, u32, u32)> {
        self.inner.with_slot(model, |s| s.frame_shape).flatten()
    }

    /// Token context of an llm/vlm: the loaded model's value, else
    /// [`DEFAULT_CONTEXT`]. None for other kinds.
    pub fn max_context(&self, model: &str) -> Option<u32> {
        self.inner.with_slot(model, |s| s.context()).flatten()
    }
}

/// RAM a load needs when the catalog does not say (see `ModelSpec::host_mb`).
fn host_mb_estimate(device: &dyn Device, kind: ModelKind, hef: &Path) -> u64 {
    if kind.is_generative() {
        STREAMED_HEF_MB
    } else {
        device.host_mb_estimate(hef)
    }
}

/// Device memory a model takes once loaded: the catalog's `device_mb`, else
/// its HEFs' size × 1.1 + 30 MB (see `ModelSpec::device_mb`).
fn device_mb_estimate(spec: &ModelSpec, hef: &Path) -> u64 {
    spec.device_mb.unwrap_or_else(|| {
        let hefs = halo_hailo::manifest_hefs(hef).unwrap_or_else(|| vec![hef.to_path_buf()]);
        let bytes: u64 = hefs.iter().map(|h| std::fs::metadata(h).map_or(0, |m| m.len())).sum();
        bytes / (1024 * 1024) * 11 / 10 + 30
    })
}

/// Network groups a model configures: the catalog's `network_groups`, else
/// counted in its HEFs, else (files not there yet, or a backend that cannot
/// read them) a manifest's nets or the usual figure for its kind.
fn network_groups_of(device: &dyn Device, spec: &ModelSpec, hef: &Path) -> u32 {
    spec.network_groups
        .filter(|&n| n > 0)
        .or_else(|| device.network_groups(hef))
        .unwrap_or_else(|| match halo_hailo::manifest_hefs(hef) {
            Some(nets) => nets.len() as u32,
            None => match spec.kind {
                ModelKind::Vlm => 3,
                ModelKind::Llm | ModelKind::Asr => 2,
                _ => 1,
            },
        })
}

/// Run `f` as its own task, so it completes even when the caller (an HTTP
/// handler whose client hung up) is dropped halfway.
async fn detached<T: Send + 'static>(
    f: impl Future<Output = Result<T, ManagerError>> + Send + 'static,
) -> Result<T, ManagerError> {
    tokio::spawn(f)
        .await
        .unwrap_or_else(|e| Err(halo_hailo::Error::Runtime(format!("manager task failed: {e}")).into()))
}

impl Slot {
    fn context(&self) -> Option<u32> {
        self.spec
            .kind
            .is_generative()
            .then(|| self.max_context.unwrap_or(DEFAULT_CONTEXT))
    }

    /// Holds network groups on the device: configured since the start, or
    /// being configured.
    fn on_device(&self) -> bool {
        self.configured || self.worker.is_some() || self.state == ModelState::Loading
    }

    fn queue_len(&self) -> usize {
        self.worker.as_ref().map_or(0, |w| w.queue.len())
    }

    /// Loaded, not pinned, nothing running or queued.
    fn is_idle(&self) -> bool {
        !self.spec.pinned && self.state == ModelState::Ready && self.worker.is_some() && self.queue_len() == 0
    }

    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: self.spec.id.clone(),
            kind: self.spec.kind,
            state: self.state.clone(),
            aliases: self.spec.aliases.clone(),
            pinned: self.spec.pinned,
            host_mb: self.host_mb,
            device_mb: self.device_mb,
            network_groups: self.network_groups,
            context_length: self.context(),
            last_used: self.last_used,
            loaded_since: self.loaded_since,
            queue_len: self.queue_len() as u32,
            tok_per_s: self.tok_per_s,
        }
    }
}

impl Inner {
    fn emit(&self, ev: Event) {
        let _ = self.events.send(ev);
    }

    fn emit_record(&self, record: Option<RequestRecord>) {
        if let Some(r) = record {
            self.emit(Event::Request(r));
        }
    }

    fn with_slot<R>(&self, id: &str, f: impl FnOnce(&mut Slot) -> R) -> Option<R> {
        self.slots.lock().iter_mut().find(|s| s.spec.id == id).map(f)
    }

    fn kind_of(&self, id: &str) -> Option<ModelKind> {
        self.with_slot(id, |s| s.spec.kind)
    }

    fn queue_of(&self, id: &str) -> Option<Arc<Queue>> {
        self.with_slot(id, |s| s.worker.as_ref().map(|w| w.queue.clone()))
            .flatten()
    }

    fn lock_of(&self, id: &str) -> Result<Arc<tokio::sync::Mutex<()>>, ManagerError> {
        self.locks
            .get(id)
            .cloned()
            .ok_or_else(|| ManagerError::UnknownModel(id.into()))
    }

    fn info(&self, id: &str) -> Result<ModelInfo, ManagerError> {
        self.with_slot(id, |s| s.info())
            .ok_or_else(|| ManagerError::UnknownModel(id.into()))
    }

    fn emit_model(&self, id: &str) {
        if let Some(info) = self.with_slot(id, |s| s.info()) {
            self.emit(Event::Model(info));
        }
    }

    fn set_state(&self, id: &str, state: ModelState) {
        self.with_slot(id, |s| s.state = state);
        self.emit_model(id);
    }

    fn status(&self) -> Status {
        let (available, total) = (self.opts.meminfo)();
        let info = self.device.info();
        let (temperature_c, error) = self.health.snapshot();
        let slots = self.slots.lock();
        let models = slots.iter().map(Slot::info).collect();
        let on_device = || slots.iter().filter(|s| s.on_device());
        let mem_used_est_mb = on_device().map(|s| s.device_mb).sum();
        let network_groups_used = on_device().map(|s| s.network_groups).sum();
        drop(slots);
        let reading = self.device_memory.lock().0;
        let mem_free_mb = self.device_free_mb(reading, mem_used_est_mb).map(|f| f.max(0) as u64);
        let records = self.records.lock();
        Status {
            version: env!("CARGO_PKG_VERSION").into(),
            uptime_s: self.started.elapsed().as_secs(),
            pid: std::process::id(),
            started_at: self.started_at,
            rss_mb: rss_mb(),
            restarting: self.restarting(),
            device: DeviceStatus {
                arch: info.arch,
                fw: info.fw_version,
                temperature_c,
                host_mem_available_mb: available,
                host_mem_total_mb: total,
                mem_used_est_mb,
                mem_used_mb: reading.map(|(used, _)| used),
                mem_total_mb: reading.map(|(_, total)| total).or_else(|| self.device.memory_mb()),
                network_groups_used,
                network_groups_max: self.cfg.network_group_budget(),
                mem_free_mb,
                error,
            },
            models,
            active: records.active(),
            recent: records.recent(),
            wyoming: self.wyoming.lock().clone(),
        }
    }

    /// One temperature read, off the async threads. A read that blocks for
    /// [`HANG_AFTER`] flags the device before it returns.
    async fn check_device(&self) {
        let device = self.device.clone();
        let mut read = tokio::task::spawn_blocking(move || device.temperature_c());
        let reading = match tokio::time::timeout(HANG_AFTER, &mut read).await {
            Ok(r) => r.ok().flatten(),
            Err(_) => {
                self.report(self.health.hanging(HANG_AFTER));
                read.await.ok().flatten()
            }
        };
        self.report(self.health.record(reading));
        let due = {
            let mut m = self.device_memory.lock();
            m.1 += 1;
            reading.is_some() && m.1 >= MEMORY_READ_EVERY
        };
        if due {
            let device = self.device.clone();
            let read = tokio::task::spawn_blocking(move || device.memory_reading_mb());
            if let Ok(memory) = tokio::time::timeout(HANG_AFTER, read).await {
                *self.device_memory.lock() = (memory.ok().flatten(), 0);
            }
        }
    }

    /// Log a health change once and push a fresh status.
    fn report(&self, change: Option<Change>) {
        match change {
            None => return,
            Some(Change::Stuck(msg)) => warn!("{msg}"),
            Some(Change::Recovered) => info!("hailo device answering again"),
        }
        self.emit(Event::Status(self.status()));
    }

    /// A job that never ran: aborted, or its client went away while queued.
    fn cancel_queued(&self, model: &str, work: worker::Work) {
        let why = if work.tx.is_closed() {
            "client went away while queued"
        } else {
            "aborted while queued"
        };
        self.finish_record(&work.id, RequestState::Aborted, Some(why.into()), |_| {});
        let _ = work.tx.try_send(JobEvent::Failed(halo_hailo::Error::Aborted));
        self.emit_model(model);
    }

    // --- called from model threads ---

    fn job_started(&self, model: &str, id: &str) {
        self.with_slot(model, |s| {
            s.running += 1;
            if s.state == ModelState::Ready {
                s.state = ModelState::Busy;
            }
        });
        self.emit_model(model);
        let r = self.records.lock().update(id, true, |a| {
            a.record.state = RequestState::Running;
            a.running_since = Some(Instant::now());
        });
        self.emit_record(r);
    }

    fn job_progress(&self, id: &str, progress: Option<f32>, completion_tokens: Option<u32>) {
        let r = self.records.lock().update(id, false, |a| {
            if progress.is_some() {
                a.record.progress = progress;
            }
            if let Some(n) = completion_tokens {
                a.record.completion_tokens = Some(n);
                let secs = a.running_since.map_or(0.0, |t| t.elapsed().as_secs_f32());
                a.record.tok_per_s = (secs > 0.0).then(|| n as f32 / secs);
            }
        });
        self.emit_record(r);
    }

    /// Final record update (`f` runs first) and move to the finished list.
    fn finish_record(&self, id: &str, state: RequestState, error: Option<String>, f: impl FnOnce(&mut RequestRecord)) {
        let mut records = self.records.lock();
        records.update(id, true, |a| f(&mut a.record));
        let r = records.finish(id, state, error);
        drop(records);
        self.emit_record(r);
    }

    fn job_finished(&self, model: &str, tok_per_s: Option<f32>) {
        self.with_slot(model, |s| {
            s.running = s.running.saturating_sub(1);
            if s.state == ModelState::Busy && s.running == 0 {
                s.state = ModelState::Ready;
            }
            s.last_used = Some(now_ms());
            if tok_per_s.is_some() {
                s.tok_per_s = tok_per_s;
            }
        });
        self.emit_model(model);
    }
}
