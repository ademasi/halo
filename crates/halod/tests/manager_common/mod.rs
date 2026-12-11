//! Shared helpers for the manager tests: a scriptable device, catalogs and
//! waiting on manager state.
#![allow(dead_code)]

use std::ops::ControlFlow;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use halo_hailo::fake::{FakeDevice, FakeNet};
use halo_hailo::{
    Asr, Device, DeviceInfo, Error, Finish, Frame, GenParams, GenStats, Llm, Net, NetOptions, Result, Tensor, Vlm,
};
use halo_proto::{Event, ModelKind, ModelState};
use halod::Config;
use halod::config::ModelSpec;
use halod::manager::{Manager, MemInfoFn, Options};
use parking_lot::Mutex;
use tokio::sync::broadcast;

/// LLMs that log `start <model> <tag>` / `end <model> <tag>` around each
/// generation (tag = last message's content) and hold the model for
/// `job_time`; a prompt of `panic` panics. Vision nets log `start <model>` /
/// `end <model>` and hold for `job_time` too, and open any number of lanes.
/// Everything else is the fake backend.
pub struct TestDevice {
    pub log: Arc<Mutex<Vec<String>>>,
    /// Open LLMs and nets (incremented on open, decremented on drop); a
    /// net's further lanes are not counted here.
    pub live: Arc<AtomicI64>,
    /// Open lanes beyond each net's first.
    pub lanes: Arc<AtomicI64>,
    /// Lanes inferring right now, and the most there ever were at once.
    pub inferring: Arc<AtomicI64>,
    pub most_inferring: Arc<AtomicI64>,
    pub opens: AtomicU32,
    /// Fail this many opens with `DeviceBusy` first.
    pub busy_opens: AtomicU32,
    pub open_error: Option<Error>,
    pub open_time: Duration,
    pub job_time: Duration,
    /// While false, temperature reads fail like on a wedged chip.
    pub responding: Arc<AtomicBool>,
    pub temperature_reads: Arc<AtomicU32>,
    /// What `memory_reading_mb` answers, plus `memory_per_live_mb` in use
    /// for every open LLM and net (`live`).
    pub memory: Option<(u64, u64)>,
    pub memory_per_live_mb: u64,
}

impl Default for TestDevice {
    fn default() -> Self {
        Self {
            log: Arc::default(),
            live: Arc::default(),
            lanes: Arc::default(),
            inferring: Arc::default(),
            most_inferring: Arc::default(),
            opens: AtomicU32::new(0),
            busy_opens: AtomicU32::new(0),
            open_error: None,
            open_time: Duration::ZERO,
            job_time: Duration::from_millis(60),
            responding: Arc::new(AtomicBool::new(true)),
            temperature_reads: Arc::default(),
            memory: None,
            memory_per_live_mb: 0,
        }
    }
}

impl Device for TestDevice {
    fn info(&self) -> DeviceInfo {
        FakeDevice.info()
    }

    fn temperature_c(&self) -> Option<f32> {
        self.temperature_reads.fetch_add(1, Ordering::SeqCst);
        self.responding.load(Ordering::SeqCst).then_some(50.0)
    }

    fn memory_reading_mb(&self) -> Option<(u64, u64)> {
        let live = self.live.load(Ordering::SeqCst).max(0) as u64;
        self.memory
            .map(|(used, total)| (used + live * self.memory_per_live_mb, total))
    }

    fn open_asr(&self, hef: &Path) -> Result<Box<dyn Asr>> {
        FakeDevice.open_asr(hef)
    }

    fn open_llm(&self, hef: &Path) -> Result<Box<dyn Llm>> {
        self.opens.fetch_add(1, Ordering::SeqCst);
        std::thread::sleep(self.open_time);
        // Opens are serialized by the manager's load gate.
        let busy = self.busy_opens.load(Ordering::SeqCst);
        if busy > 0 {
            self.busy_opens.store(busy - 1, Ordering::SeqCst);
            return Err(Error::DeviceBusy);
        }
        if let Some(e) = &self.open_error {
            return Err(e.clone());
        }
        self.live.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(TestLlm {
            name: hef.file_stem().unwrap().to_string_lossy().into_owned(),
            log: self.log.clone(),
            live: self.live.clone(),
            job_time: self.job_time,
        }))
    }

    fn open_vlm(&self, hef: &Path) -> Result<Box<dyn Vlm>> {
        FakeDevice.open_vlm(hef)
    }

    fn open_net(&self, hef: &Path, _o: &NetOptions) -> Result<Box<dyn Net>> {
        self.live.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(TestNet {
            name: hef.file_stem().unwrap().to_string_lossy().into_owned(),
            inner: FakeNet::for_hef(hef),
            log: self.log.clone(),
            open: self.live.clone(),
            lanes: self.lanes.clone(),
            inferring: self.inferring.clone(),
            most_inferring: self.most_inferring.clone(),
            job_time: self.job_time,
        }))
    }

    fn host_mb_estimate(&self, _hef: &Path) -> u64 {
        100
    }

    fn memory_mb(&self) -> Option<u64> {
        Some(8192)
    }
}

struct TestNet {
    name: String,
    inner: FakeNet,
    log: Arc<Mutex<Vec<String>>>,
    /// The counter this net or lane is counted in (`live` or `lanes`).
    open: Arc<AtomicI64>,
    lanes: Arc<AtomicI64>,
    inferring: Arc<AtomicI64>,
    most_inferring: Arc<AtomicI64>,
    job_time: Duration,
}

impl Drop for TestNet {
    fn drop(&mut self) {
        self.open.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Net for TestNet {
    fn input_shape(&self) -> (u32, u32, u32) {
        self.inner.input_shape()
    }

    fn open_lane(&self) -> Result<Box<dyn Net>> {
        self.lanes.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(TestNet {
            name: self.name.clone(),
            inner: FakeNet {
                kind: self.inner.kind,
                nms: self.inner.nms,
            },
            log: self.log.clone(),
            open: self.lanes.clone(),
            lanes: self.lanes.clone(),
            inferring: self.inferring.clone(),
            most_inferring: self.most_inferring.clone(),
            job_time: self.job_time,
        }))
    }

    fn infer(&mut self, frame: &Frame) -> Result<Vec<Tensor>> {
        let now = self.inferring.fetch_add(1, Ordering::SeqCst) + 1;
        self.most_inferring.fetch_max(now, Ordering::SeqCst);
        self.log.lock().push(format!("start {}", self.name));
        std::thread::sleep(self.job_time);
        self.log.lock().push(format!("end {}", self.name));
        self.inferring.fetch_sub(1, Ordering::SeqCst);
        self.inner.infer(frame)
    }
}

struct TestLlm {
    name: String,
    log: Arc<Mutex<Vec<String>>>,
    live: Arc<AtomicI64>,
    job_time: Duration,
}

impl Drop for TestLlm {
    fn drop(&mut self) {
        self.live.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Llm for TestLlm {
    fn generate(
        &mut self,
        messages: &[String],
        _tools: &[String],
        _p: &GenParams,
        sink: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<GenStats> {
        let last: serde_json::Value = serde_json::from_str(messages.last().unwrap()).unwrap();
        let tag = last["content"].as_str().unwrap_or("").to_owned();
        assert_ne!(tag, "panic", "asked to panic");
        self.log.lock().push(format!("start {} {tag}", self.name));
        let _ = sink("x");
        std::thread::sleep(self.job_time);
        self.log.lock().push(format!("end {} {tag}", self.name));
        Ok(GenStats {
            prompt_tokens: 1,
            completion_tokens: 1,
            finish: Finish::Stop,
        })
    }

    fn count_tokens(&mut self, _messages: &[String], _tools: &[String]) -> Result<u32> {
        Ok(1)
    }

    fn max_context(&self) -> u32 {
        2048
    }
}

/// A catalog of llm models `ids` (HEF `<id>.hef`, 100 MB each), defaults on
/// the first, and detection nets `yolo1`, `yolo2`, `yolo3`.
pub fn llm_config(ids: &[&str]) -> Config {
    Config {
        default_chat: ids[0].into(),
        default_vlm: ids[0].into(),
        default_asr: ids[0].into(),
        models: ids
            .iter()
            .map(|id| (id, ModelKind::Llm))
            .chain(
                [
                    ("yolo1", ModelKind::Detect),
                    ("yolo2", ModelKind::Detect),
                    ("yolo3", ModelKind::Detect),
                ]
                .iter()
                .map(|(id, k)| (id, *k)),
            )
            .map(|(id, kind)| ModelSpec {
                host_mb: Some(100),
                device_mb: Some(1000),
                ..ModelSpec::new(id, kind, &format!("{id}.hef"))
            })
            .collect(),
        ..Config::default()
    }
}

/// The device budget's catalog: `qwen` (a VLM, GenAI: 3 network groups),
/// the nets `yolo1..3` (1 each), the manifest ASR models `cohere` (14) and
/// `fluid` (9), both pinned, and `whisper` (GenAI ASR: 2). 100 MB of device
/// memory each, so only the network groups bind.
pub fn budget_config() -> Config {
    let mut cfg = llm_config(&["qwen"]);
    cfg.models[0].kind = ModelKind::Vlm;
    let asr = |id: &str, hef: &str, network_groups, pinned| ModelSpec {
        host_mb: Some(100),
        network_groups,
        pinned,
        ..ModelSpec::new(id, ModelKind::Asr, hef)
    };
    cfg.models.push(asr("cohere", "cohere/cohere.json", Some(14), true));
    cfg.models.push(asr("fluid", "fluid/parakeet.json", Some(9), true));
    cfg.models.push(asr("whisper", "whisper.hef", None, false));
    for m in &mut cfg.models {
        m.device_mb = Some(100);
    }
    cfg
}

/// A detection job on a blank image that fills the nets' 640×640 input
/// across, so the letterbox only pads it: an upscale costs tens of ms in a
/// debug build, and the timing tests run several at once.
pub fn detect() -> halod::manager::Job {
    halod::manager::Job::Vision {
        task: halo_proto::VisionTask::Detect,
        image: image::RgbImage::new(640, 480),
        threshold: None,
        top_k: None,
    }
}

/// Fast housekeeping, files assumed present, no RAM guard.
pub fn test_options() -> Options {
    Options {
        assume_present: true,
        ram_guard: false,
        meminfo: Arc::new(|| (4000u64, 8000u64)) as MemInfoFn,
        tick: Duration::from_millis(50),
        retry_delay: Duration::from_millis(20),
        failed_loads: None,
        evict_grace: Duration::ZERO,
    }
}

pub fn manager(cfg: Config, device: Arc<dyn Device>, opts: Options) -> (Arc<Manager>, broadcast::Sender<Event>) {
    let (events, _) = broadcast::channel(halod::EVENT_CAPACITY);
    let m = Manager::with_options(Arc::new(cfg), device, events.clone(), opts);
    (m, events)
}

pub fn user(text: &str) -> String {
    serde_json::json!({"role": "user", "content": text}).to_string()
}

pub fn chat(text: &str) -> halod::manager::Job {
    halod::manager::Job::Chat {
        messages: vec![user(text)],
        tools: vec![],
        params: GenParams::default(),
        frames: vec![],
    }
}

pub fn state_of(m: &Manager, id: &str) -> ModelState {
    m.models().into_iter().find(|i| i.id == id).unwrap().state
}

/// Poll `f` every 10 ms until it holds; panics after `timeout`.
pub async fn wait_for(what: &str, timeout: Duration, mut f: impl FnMut() -> bool) {
    let t0 = Instant::now();
    while !f() {
        assert!(t0.elapsed() < timeout, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// A unique empty directory under the system temp dir.
pub fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("halod-{name}-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Wait for the first text delta of a job.
pub async fn first_delta(h: &mut halod::manager::JobHandle) {
    loop {
        match h.events.recv().await {
            Some(halod::manager::JobEvent::Delta(_)) => return,
            Some(_) => {}
            None => panic!("job ended before its first delta"),
        }
    }
}
