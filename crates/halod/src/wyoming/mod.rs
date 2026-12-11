//! Wyoming speech-to-text server (<https://github.com/OHF-Voice/wyoming>),
//! for Home Assistant's Assist and other Wyoming clients. Off unless the
//! config has a `wyoming` section.
//!
//! A request is `transcribe` (optional: `name` = a catalog asr model,
//! `language`), `audio-start`, `audio-chunk`s, `audio-stop`. The audio is
//! converted to 16 kHz mono f32 as it arrives; at `audio-stop` the whole
//! buffer goes to the manager as one asr job, like an upload to
//! `/v1/audio/transcriptions` (same queue, device budget, request records,
//! errors). The answer is `transcript-start`, a `transcript-chunk` (the
//! transcript so far) per decoded window, `transcript` and
//! `transcript-stop`; a refusal or failure is one `error` event. Clients
//! that do not stream (Home Assistant) stop reading at `transcript`.
//! Several clients may be connected at once, and one connection may make
//! several requests; a client that hangs up mid-transcription aborts it.
//!
//! Wyoming has no authentication, so the listener defaults to loopback.

mod audio;
mod event;
mod info;

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context;
use halo_hailo::AsrOptions;
use halo_proto::{ModelKind, ModelState, WyomingStatus, join_text};
use serde_json::json;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Semaphore;
use tracing::{debug, info, warn};

pub use audio::{Format, MAX_AUDIO_S};
pub use event::{Event, FrameError, PROTOCOL_VERSION, read_event};
pub use info::PROGRAM;

use crate::chat::Failure;
use crate::manager::{Job, JobEvent, JobOutput, Manager};
use crate::state::AppState;
use info::AsrEntry;

/// Connections served at once; more are told so and closed.
pub const MAX_CONNECTIONS: usize = 64;
/// A connection that sends nothing for this long is closed.
pub const IDLE_TIMEOUT: Duration = Duration::from_secs(300);

/// Bind `wyoming.listen` and serve it in the background. None when the
/// config has no `wyoming` section.
pub async fn start(state: &AppState) -> anyhow::Result<Option<SocketAddr>> {
    let Some(cfg) = &state.cfg.wyoming else {
        return Ok(None);
    };
    let model = default_model(state).context("wyoming: the catalog has no asr model")?;
    let listener = TcpListener::bind(&cfg.listen)
        .await
        .with_context(|| format!("wyoming: binding {}", cfg.listen))?;
    let addr = listener.local_addr()?;
    info!("wyoming: listening on tcp://{addr} (model {model})");
    state.manager.set_wyoming(Some(WyomingStatus {
        listen: addr.to_string(),
        model: model.clone(),
        connections: 0,
    }));
    let shared = Arc::new(Shared {
        entries: info::asr_entries(&state.cfg, &model),
        state: state.clone(),
        model,
        slots: Arc::new(Semaphore::new(MAX_CONNECTIONS)),
    });
    tokio::spawn(accept_loop(listener, shared));
    Ok(Some(addr))
}

/// `wyoming.model` when it names a catalog asr model, else the default asr.
fn default_model(state: &AppState) -> Option<String> {
    let cfg = &state.cfg;
    cfg.wyoming
        .as_ref()
        .and_then(|w| cfg.named(&w.model))
        .filter(|m| m.kind == ModelKind::Asr)
        .map(|m| m.id.clone())
        .or_else(|| state.manager.default_for(ModelKind::Asr))
}

struct Shared {
    state: AppState,
    /// For requests that name no asr model.
    model: String,
    entries: Vec<AsrEntry>,
    slots: Arc<Semaphore>,
}

async fn accept_loop(listener: TcpListener, shared: Arc<Shared>) {
    loop {
        let (sock, addr) = match listener.accept().await {
            Ok(c) => c,
            Err(e) => {
                // Out of file descriptors and the like: try again shortly.
                warn!("wyoming: accept failed: {e}");
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            }
        };
        let _ = sock.set_nodelay(true);
        let shared = shared.clone();
        tokio::spawn(async move {
            let Ok(_slot) = shared.slots.clone().try_acquire_owned() else {
                warn!("wyoming: refusing {addr}: {MAX_CONNECTIONS} connections already");
                let mut sock = sock;
                let busy = error_event(
                    &format!("halod already serves {MAX_CONNECTIONS} Wyoming connections"),
                    "overloaded_error",
                );
                let _ = sock.write_all(&busy.encode()).await;
                return;
            };
            let _counted = Counted::new(&shared.state.manager);
            debug!("wyoming: {addr} connected");
            Conn::new(&shared, addr).serve(sock).await;
            debug!("wyoming: {addr} disconnected");
        });
    }
}

/// One connection in the status while it lives.
struct Counted<'a>(&'a Manager);

impl<'a> Counted<'a> {
    fn new(manager: &'a Manager) -> Self {
        manager.update_wyoming(|w| w.connections += 1);
        Self(manager)
    }
}

impl Drop for Counted<'_> {
    fn drop(&mut self) {
        self.0
            .update_wyoming(|w| w.connections = w.connections.saturating_sub(1));
    }
}

/// The `transcribe` settings and audio of the request in progress.
#[derive(Default)]
struct Request {
    /// Catalog asr model; None = the listener's default.
    model: Option<String>,
    language: Option<String>,
    audio: Option<audio::AudioIn>,
    /// An `error` was sent for this request: ignore its audio until
    /// `audio-stop`.
    failed: bool,
}

struct Conn<'a> {
    shared: &'a Shared,
    /// `wyoming <ip:port>`, the request records' peer.
    peer: String,
    req: Request,
}

/// How a transcription ended for the connection.
enum Outcome {
    Answered,
    /// The client hung up or a write failed: stop serving it.
    Gone,
}

impl<'a> Conn<'a> {
    fn new(shared: &'a Shared, addr: SocketAddr) -> Self {
        Self {
            shared,
            peer: format!("wyoming {addr}"),
            req: Request::default(),
        }
    }

    async fn serve(mut self, sock: TcpStream) {
        let (rd, mut wr) = sock.into_split();
        let mut rd = BufReader::with_capacity(64 * 1024, rd);
        loop {
            let ev = match tokio::time::timeout(IDLE_TIMEOUT, read_event(&mut rd)).await {
                Err(_) => {
                    debug!("{}: idle for {} s, closing", self.peer, IDLE_TIMEOUT.as_secs());
                    return;
                }
                Ok(Ok(Some(ev))) => ev,
                Ok(Ok(None)) => return,
                Ok(Err(FrameError::Io(e))) => {
                    debug!("{}: {e}", self.peer);
                    return;
                }
                Ok(Err(e @ FrameError::Invalid(_))) => {
                    info!("{}: {e}", self.peer);
                    let _ = send(&mut wr, &[error_event(&e.to_string(), "invalid_request_error")]).await;
                    return;
                }
            };
            if let Outcome::Gone = self.handle(ev, &mut rd, &mut wr).await {
                return;
            }
        }
    }

    async fn handle(&mut self, ev: Event, rd: &mut BufReader<OwnedReadHalf>, wr: &mut OwnedWriteHalf) -> Outcome {
        let reply = match ev.kind.as_str() {
            "describe" => {
                let models = self.shared.state.manager.models();
                vec![info::info(&self.shared.entries, &models)]
            }
            "ping" => vec![Event::with_data("pong", json!({"text": ev.data.get("text")}))],
            "transcribe" => {
                self.req = Request::default();
                self.req.language = language(ev.str("language"));
                match self.model_named(ev.str("name")) {
                    Ok(model) => {
                        self.req.model = model;
                        vec![]
                    }
                    Err(msg) => self.fail(msg, "invalid_request_error"),
                }
            }
            "audio-start" => {
                self.req.audio = None;
                match Format::of(&ev, None).and_then(audio::AudioIn::new) {
                    Ok(a) => {
                        self.req.audio = Some(a);
                        if !self.req.failed {
                            self.warm_up();
                        }
                        vec![]
                    }
                    Err(msg) => self.fail(msg, "invalid_request_error"),
                }
            }
            "audio-chunk" if self.req.failed => vec![],
            "audio-chunk" => match self.push_chunk(&ev) {
                Ok(()) => vec![],
                Err(msg) => self.fail(msg, "invalid_request_error"),
            },
            "audio-stop" => {
                let req = std::mem::take(&mut self.req);
                if req.failed {
                    return Outcome::Answered;
                }
                return self.transcribe(req, rd, wr).await;
            }
            other => {
                debug!("{}: ignoring a {other} event", self.peer);
                vec![]
            }
        };
        match send(wr, &reply).await {
            Ok(()) => Outcome::Answered,
            Err(_) => Outcome::Gone,
        }
    }

    /// The model `name` selects: a catalog asr model by id or alias; an
    /// unknown name (or none) gets the listener's default; another kind of
    /// model is an error.
    fn model_named(&self, name: Option<&str>) -> Result<Option<String>, String> {
        let Some(name) = name.map(str::trim).filter(|n| !n.is_empty()) else {
            return Ok(None);
        };
        match self.shared.state.cfg.named(name) {
            Some(m) if m.kind == ModelKind::Asr => Ok(Some(m.id.clone())),
            Some(m) => Err(format!(
                "model {} is a {} model, not a transcription model",
                m.id, m.kind
            )),
            None => {
                debug!("{}: unknown model \"{name}\", using {}", self.peer, self.shared.model);
                Ok(None)
            }
        }
    }

    fn model(&self) -> &str {
        self.req.model.as_deref().unwrap_or(&self.shared.model)
    }

    /// Start loading the model while the audio streams in, if it is not on
    /// the device (a pinned one always is).
    fn warm_up(&self) {
        let manager = self.shared.state.manager.clone();
        let model = self.model().to_owned();
        let unloaded = manager
            .models()
            .iter()
            .any(|m| m.id == model && m.state == ModelState::Unloaded);
        if unloaded {
            debug!("{}: loading {model} while the audio comes", self.peer);
            tokio::spawn(async move {
                if let Err(e) = manager.load(&model).await {
                    debug!("wyoming: early load of {model} failed: {e}");
                }
            });
        }
    }

    /// A chunk without `audio-start` starts the audio in its own format; a
    /// chunk may repeat the format but not change the rate.
    fn push_chunk(&mut self, ev: &Event) -> Result<(), String> {
        let current = self.req.audio.as_ref().map(audio::AudioIn::format);
        let format = Format::of(ev, current)?;
        let audio = match &mut self.req.audio {
            Some(a) => a,
            None => {
                self.warm_up();
                self.req.audio.insert(audio::AudioIn::new(format)?)
            }
        };
        if format != audio.format() {
            return Err(format!(
                "audio format changed mid-stream ({} Hz, {} bytes, {} channels after {} Hz, {} bytes, {} channels)",
                format.rate,
                format.width,
                format.channels,
                audio.format().rate,
                audio.format().width,
                audio.format().channels
            ));
        }
        audio.push(&ev.payload)
    }

    /// Refuse the request in progress: one `error` now, its audio ignored.
    fn fail(&mut self, msg: String, code: &str) -> Vec<Event> {
        info!("{}: {msg}", self.peer);
        self.req.failed = true;
        self.req.audio = None;
        vec![error_event(&msg, code)]
    }

    /// Run the request's audio through the model and send the answer.
    async fn transcribe(&self, req: Request, rd: &mut BufReader<OwnedReadHalf>, wr: &mut OwnedWriteHalf) -> Outcome {
        let t0 = Instant::now();
        let model = req.model.unwrap_or_else(|| self.shared.model.clone());
        let pcm = match req.audio.map(audio::AudioIn::finish).transpose() {
            Ok(pcm) => pcm.unwrap_or_default(),
            Err(msg) => return self.answer(wr, &[error_event(&msg, "invalid_request_error")]).await,
        };
        let audio_s = pcm.len() as f32 / crate::audio_decode::SAMPLE_RATE as f32;
        let language = req.language;
        let mut reply = Answer::new(language.clone());
        if pcm.is_empty() {
            return self.answer(wr, &reply.done(String::new())).await;
        }
        let opts = AsrOptions {
            language,
            translate: false,
        };
        let job = Job::Asr { pcm, opts };
        let mut handle = match self.shared.state.manager.submit(&model, job, self.peer.clone()).await {
            Ok(h) => h,
            Err(e) => return self.answer(wr, &[failure_event(Failure::from(e))]).await,
        };
        // Watch for the client hanging up while the job runs: dropping the
        // handle aborts it. Once the client sends anything (its next
        // request), stop watching; that is read after the answer.
        let mut watch = true;
        loop {
            tokio::select! {
                ev = handle.events.recv() => {
                    let events = match ev {
                        Some(JobEvent::Segment(seg)) => reply.segment(seg.text),
                        Some(JobEvent::Done(JobOutput::Asr(segments))) => {
                            let text = join_text(&segments);
                            debug!(
                                "{}: {model}, {audio_s:.2} s of audio, {} chars {} ms after audio-stop",
                                self.peer,
                                text.chars().count(),
                                t0.elapsed().as_millis()
                            );
                            return self.answer(wr, &reply.done(text)).await;
                        }
                        Some(JobEvent::Done(_)) => {
                            let msg = "the model answered with something else";
                            return self.answer(wr, &[error_event(msg, "server_error")]).await;
                        }
                        Some(JobEvent::Failed(e)) => {
                            return self.answer(wr, &[failure_event(Failure::from(e))]).await;
                        }
                        Some(_) => continue,
                        None => {
                            let msg = "model thread stopped without an answer";
                            return self.answer(wr, &[error_event(msg, "server_error")]).await;
                        }
                    };
                    if send(wr, &events).await.is_err() {
                        return Outcome::Gone;
                    }
                }
                gone = hung_up(rd), if watch => {
                    if gone {
                        info!("{}: client went away during the transcription, aborting it", self.peer);
                        return Outcome::Gone;
                    }
                    watch = false;
                }
            }
        }
    }

    async fn answer(&self, wr: &mut OwnedWriteHalf, events: &[Event]) -> Outcome {
        if let Some(e) = events.iter().find(|e| e.kind == "error") {
            info!("{}: {}", self.peer, e.str("text").unwrap_or(""));
        }
        match send(wr, events).await {
            Ok(()) => Outcome::Answered,
            Err(e) => {
                debug!("{}: could not send the answer: {e}", self.peer);
                Outcome::Gone
            }
        }
    }
}

/// True once the client closed its side; false as soon as it sent bytes.
async fn hung_up(rd: &mut BufReader<OwnedReadHalf>) -> bool {
    rd.fill_buf().await.map_or(true, |b| b.is_empty())
}

/// The streamed answer: `transcript-start` before the first chunk, the
/// transcript so far per segment, then `transcript` and `transcript-stop`.
struct Answer {
    language: Option<String>,
    started: bool,
    so_far: Vec<String>,
}

impl Answer {
    fn new(language: Option<String>) -> Self {
        Self {
            language,
            started: false,
            so_far: Vec::new(),
        }
    }

    fn start(&mut self, out: &mut Vec<Event>) {
        if !self.started {
            self.started = true;
            out.push(Event::with_data("transcript-start", self.language_data()));
        }
    }

    fn language_data(&self) -> serde_json::Value {
        match &self.language {
            Some(l) => json!({"language": l}),
            None => json!({}),
        }
    }

    fn segment(&mut self, text: String) -> Vec<Event> {
        let mut out = Vec::new();
        let text = text.trim();
        if text.is_empty() {
            return out;
        }
        self.start(&mut out);
        self.so_far.push(text.to_owned());
        out.push(Event::with_data(
            "transcript-chunk",
            json!({"text": self.so_far.join(" ")}),
        ));
        out
    }

    fn done(&mut self, text: String) -> Vec<Event> {
        let mut out = Vec::new();
        self.start(&mut out);
        let mut data = self.language_data();
        data["text"] = json!(text);
        out.push(Event::with_data("transcript", data));
        out.push(Event::new("transcript-stop"));
        out
    }
}

/// A bare ISO-639-1 code ("fr" for "fr-CH"); None for none or "auto".
fn language(raw: Option<&str>) -> Option<String> {
    raw.and_then(|l| l.split(['-', '_']).next())
        .map(|l| l.trim().to_ascii_lowercase())
        .filter(|l| !l.is_empty() && l != "auto")
}

fn error_event(text: &str, code: &str) -> Event {
    Event::with_data("error", json!({"text": text, "code": code}))
}

/// A refusal or failure, coded as the HTTP API's error `type`.
fn failure_event(f: Failure) -> Event {
    error_event(&f.message, f.openai_type())
}

/// Write `events` in one go.
async fn send(wr: &mut OwnedWriteHalf, events: &[Event]) -> std::io::Result<()> {
    if events.is_empty() {
        return Ok(());
    }
    let bytes: Vec<u8> = events.iter().flat_map(Event::encode).collect();
    wr.write_all(&bytes).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn languages() {
        assert_eq!(language(Some("fr-CH")), Some("fr".into()));
        assert_eq!(language(Some("EN_us")), Some("en".into()));
        assert_eq!(language(Some(" de ")), Some("de".into()));
        assert_eq!(language(Some("auto")), None);
        assert_eq!(language(Some("")), None);
        assert_eq!(language(None), None);
    }

    #[test]
    fn streamed_answer() {
        let mut a = Answer::new(Some("fr".into()));
        assert!(a.segment("  ".into()).is_empty());
        let first = a.segment(" allume ".into());
        assert_eq!(
            first.iter().map(|e| e.kind.as_str()).collect::<Vec<_>>(),
            ["transcript-start", "transcript-chunk"]
        );
        assert_eq!(first[0].str("language"), Some("fr"));
        let second = a.segment("la lumière".into());
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].str("text"), Some("allume la lumière"));
        let end = a.done("allume la lumière".into());
        assert_eq!(
            end.iter().map(|e| e.kind.as_str()).collect::<Vec<_>>(),
            ["transcript", "transcript-stop"]
        );
        assert_eq!(
            end[0].data,
            *json!({"text": "allume la lumière", "language": "fr"})
                .as_object()
                .unwrap()
        );

        // Nothing heard, no language asked.
        let end = Answer::new(None).done(String::new());
        assert_eq!(
            end.iter().map(|e| e.kind.as_str()).collect::<Vec<_>>(),
            ["transcript-start", "transcript", "transcript-stop"]
        );
        assert_eq!(end[1].data, *json!({"text": ""}).as_object().unwrap());
    }
}
