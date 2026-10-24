//! A loaded model's OS threads: the first opens the model (and a vision
//! net's other lanes, each served by a thread of its own), then every lane
//! takes jobs from the model's FIFO queue, one at a time per lane, until the
//! queue is closed and drained.

use std::any::Any;
use std::ops::ControlFlow;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use halo_hailo::{Asr, AsrEvent, Device, Error, Finish, Llm, Net, NetOptions, Result, Vlm};
use halo_proto::{ModelKind, RequestState};
use tokio::sync::mpsc::error::TrySendError;
use tokio::sync::{mpsc, oneshot, watch};
use tracing::warn;

use super::queue::Queue;
use super::{Inner, Job, JobEvent, JobOutput};

/// How long the final event of a job waits for room in a full buffer. A
/// client that reads drains it in microseconds; one that stopped reading
/// without hanging up must not hold the model.
const FINAL_SEND_TIMEOUT: Duration = Duration::from_secs(1);

pub(super) struct Work {
    pub id: String,
    pub job: Job,
    pub tx: mpsc::Sender<JobEvent>,
    pub abort: Arc<AtomicBool>,
}

pub(super) struct Opened {
    pub frame_shape: Option<(u32, u32, u32)>,
    pub max_context: Option<u32>,
    /// Lanes serving the queue.
    pub lanes: usize,
    /// Frames the device queues for a vision net, if it says.
    pub device_queue: Option<usize>,
}

enum Model {
    Asr(Box<dyn Asr>),
    Llm(Box<dyn Llm>),
    Vlm(Box<dyn Vlm>),
    Net(Box<dyn Net>),
}

pub(super) struct Thread {
    pub inner: Weak<Inner>,
    pub device: Arc<dyn Device>,
    pub model: String,
    pub kind: ModelKind,
    pub hef: PathBuf,
    /// Lanes wanted (vision nets; 1 for everything else).
    pub lanes: usize,
    pub net_options: NetOptions,
    pub ready: oneshot::Sender<Result<Opened>>,
    pub queue: Arc<Queue>,
    /// Dropped when the thread ends, after the model is closed; every lane's
    /// thread holds a clone.
    pub exited: watch::Sender<()>,
}

/// What one lane's thread needs to serve the queue.
struct Lane {
    inner: Weak<Inner>,
    model: String,
    queue: Arc<Queue>,
    exited: watch::Sender<()>,
}

impl Lane {
    fn serve(self, mut model: Model) {
        while let Some(work) = self.queue.pop() {
            let Some(inner) = self.inner.upgrade() else { break };
            execute(&inner, &self.model, &mut model, work);
        }
        drop(model);
        drop(self.exited);
    }
}

impl Thread {
    fn open(&self) -> Result<Model> {
        let device = &*self.device;
        match self.kind {
            ModelKind::Asr => device.open_asr(&self.hef).map(Model::Asr),
            ModelKind::Llm => device.open_llm(&self.hef).map(Model::Llm),
            ModelKind::Vlm => device.open_vlm(&self.hef).map(Model::Vlm),
            _ => device.open_net(&self.hef, &self.net_options).map(Model::Net),
        }
    }

    /// Start a thread for each further lane of a vision net; returns how many
    /// run. A lane that does not open or start leaves the net with fewer.
    fn start_lanes(&self, net: &dyn Net) -> usize {
        let mut started = 0;
        for i in 2..=self.lanes {
            let lane = match net.open_lane() {
                Ok(lane) => lane,
                Err(e) => {
                    if !matches!(e, Error::Unsupported(_)) {
                        warn!("{}: lane {i} did not open: {e}", self.model);
                    }
                    break;
                }
            };
            let serve = Lane {
                inner: self.inner.clone(),
                model: self.model.clone(),
                queue: self.queue.clone(),
                exited: self.exited.clone(),
            };
            let spawned = std::thread::Builder::new()
                .name(format!("m:{}#{i}", self.model))
                .spawn(move || serve.serve(Model::Net(lane)));
            if let Err(e) = spawned {
                warn!("{}: cannot start the thread of lane {i}: {e}", self.model);
                break;
            }
            started += 1;
        }
        started
    }

    pub fn run(self) {
        let model = match self.open() {
            Ok(m) => m,
            Err(e) => {
                let _ = self.ready.send(Err(e));
                return;
            }
        };
        let (frame_shape, max_context) = match &model {
            Model::Llm(m) => (None, Some(m.max_context())),
            Model::Vlm(m) => (Some(m.frame_shape()), Some(m.max_context())),
            Model::Asr(_) | Model::Net(_) => (None, None),
        };
        let (lanes, device_queue) = match &model {
            Model::Net(net) => (1 + self.start_lanes(net.as_ref()), net.device_queue()),
            _ => (1, None),
        };
        let info = Opened {
            frame_shape,
            max_context,
            lanes,
            device_queue,
        };
        let serve = Lane {
            inner: self.inner,
            model: self.model,
            queue: self.queue,
            exited: self.exited,
        };
        if self.ready.send(Ok(info)).is_err() {
            // Nobody will close the queue: let the other lanes go too.
            serve.queue.close();
            return;
        }
        serve.serve(model);
    }
}

/// Hand `ev` to the request's client, waiting while its buffer is full,
/// but not for a request that was cancelled meanwhile (a client that
/// stopped reading must not hold the model). False once it is gone.
fn send(tx: &mpsc::Sender<JobEvent>, mut ev: JobEvent, cancelled: &dyn Fn() -> bool) -> bool {
    loop {
        match tx.try_send(ev) {
            Ok(()) => return true,
            Err(TrySendError::Closed(_)) => return false,
            Err(TrySendError::Full(back)) if !cancelled() => {
                ev = back;
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(TrySendError::Full(_)) => return false,
        }
    }
}

/// The last event of a job: worth waiting for even after an abort (the
/// chat routes abort on a stop sequence and still read the stats), but not
/// forever.
fn send_final(tx: &mpsc::Sender<JobEvent>, ev: JobEvent) {
    let t0 = Instant::now();
    let _ = send(tx, ev, &|| t0.elapsed() > FINAL_SEND_TIMEOUT);
}

fn panic_message(panic: &(dyn Any + Send)) -> String {
    panic
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".into())
}

fn execute(inner: &Inner, model_id: &str, model: &mut Model, work: Work) {
    inner.emit_model(model_id);
    if work.abort.load(Ordering::Relaxed) || work.tx.is_closed() {
        inner.cancel_queued(model_id, work);
        return;
    }
    let Work { id, job, tx, abort } = work;
    let cancelled = || abort.load(Ordering::Relaxed) || tx.is_closed();
    inner.job_started(model_id, &id);
    send(&tx, JobEvent::Started, &cancelled);
    let t0 = Instant::now();
    let genai = !matches!(model, Model::Net(_));
    // A panic fails this request, not halod. A GenAI model may be left
    // mid-generation, so halod restarts once nothing else runs.
    let result = catch_unwind(AssertUnwindSafe(|| {
        run_job(inner, model_id, &id, model, job, &tx, &cancelled)
    }))
    .unwrap_or_else(|panic| {
        let msg = panic_message(&*panic);
        tracing::error!("{model_id}: request {id} panicked: {msg}");
        if genai {
            inner.request_recycle(format!("{model_id} panicked"));
        }
        Err(Error::Runtime(format!("internal error in {model_id}: {msg}")))
    });
    let secs = t0.elapsed().as_secs_f32();

    let mut tok_per_s = None;
    match &result {
        Ok(JobOutput::Chat(stats)) => {
            let rate = (secs > 0.0).then(|| stats.completion_tokens as f32 / secs);
            tok_per_s = rate;
            let state = if stats.finish == Finish::Aborted {
                RequestState::Aborted
            } else {
                RequestState::Done
            };
            inner.finish_record(&id, state, None, |r| {
                r.prompt_tokens = Some(stats.prompt_tokens);
                r.completion_tokens = Some(stats.completion_tokens);
                r.tok_per_s = rate;
            });
        }
        Ok(JobOutput::Asr(_)) => inner.finish_record(&id, RequestState::Done, None, |r| {
            r.progress = Some(1.0);
            r.rtf = r.audio_s.filter(|&a| a > 0.0).map(|a| secs / a);
        }),
        Ok(_) => inner.finish_record(&id, RequestState::Done, None, |_| {}),
        Err(Error::Aborted) => inner.finish_record(&id, RequestState::Aborted, None, |_| {}),
        Err(e) => inner.finish_record(&id, RequestState::Failed, Some(e.to_string()), |_| {}),
    }
    send_final(
        &tx,
        match result {
            Ok(out) => JobEvent::Done(out),
            Err(e) => JobEvent::Failed(e),
        },
    );
    inner.job_finished(model_id, tok_per_s);
}

fn run_job(
    inner: &Inner,
    model_id: &str,
    id: &str,
    model: &mut Model,
    job: Job,
    tx: &mpsc::Sender<JobEvent>,
    cancelled: &dyn Fn() -> bool,
) -> Result<JobOutput> {
    let flow = |sent: bool| {
        if sent && !cancelled() {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    };
    let mut tokens = 0u32;
    let mut on_delta = |d: &str| {
        tokens += 1;
        inner.job_progress(id, None, Some(tokens));
        flow(send(tx, JobEvent::Delta(d.to_owned()), cancelled))
    };
    match (model, job) {
        (Model::Asr(asr), Job::Asr { pcm, opts }) => {
            let segments = asr.transcribe(&pcm, &opts, &mut |ev| {
                let sent = match ev {
                    AsrEvent::Segment(s) => send(tx, JobEvent::Segment(s.clone()), cancelled),
                    AsrEvent::Progress(p) => {
                        inner.job_progress(id, Some(p), None);
                        send(tx, JobEvent::Progress(p), cancelled)
                    }
                };
                flow(sent)
            })?;
            Ok(JobOutput::Asr(segments))
        }
        (
            Model::Llm(llm),
            Job::Chat {
                messages,
                tools,
                params,
                frames,
            },
        ) => {
            if !frames.is_empty() {
                return Err(Error::Unsupported(format!("{model_id} does not take images")));
            }
            Ok(JobOutput::Chat(llm.generate(
                &messages,
                &tools,
                &params,
                &mut on_delta,
            )?))
        }
        (
            Model::Vlm(vlm),
            Job::Chat {
                messages,
                tools,
                params,
                frames,
            },
        ) => {
            if frames.is_empty() {
                return Ok(JobOutput::Chat(vlm.generate(
                    &messages,
                    &tools,
                    &params,
                    &mut on_delta,
                )?));
            }
            let (h, w, _) = vlm.frame_shape();
            let frames = frames
                .iter()
                .map(|bytes| {
                    let img = halo_vision::decode_image(bytes).map_err(|e| Error::Unsupported(e.to_string()))?;
                    Ok(halo_vision::to_frame(halo_vision::vlm_frame(&img, w, h)))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(JobOutput::Chat(vlm.generate_vision(
                &messages,
                &tools,
                &frames,
                &params,
                &mut on_delta,
            )?))
        }
        (Model::Llm(llm), Job::CountTokens { messages, tools }) => {
            Ok(JobOutput::Tokens(llm.count_tokens(&messages, &tools)?))
        }
        (Model::Vlm(vlm), Job::CountTokens { messages, tools }) => {
            Ok(JobOutput::Tokens(vlm.count_tokens(&messages, &tools)?))
        }
        (
            Model::Net(net),
            Job::Vision {
                task,
                image,
                threshold,
                top_k,
            },
        ) => Ok(JobOutput::Vision(halo_vision::run(
            net.as_mut(),
            task,
            model_id,
            &image,
            threshold,
            top_k,
        )?)),
        _ => Err(Error::Unsupported(format!(
            "this request does not fit model {model_id}"
        ))),
    }
}
