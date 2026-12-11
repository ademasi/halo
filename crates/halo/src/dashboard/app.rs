//! Dashboard state: everything the screen shows, updated from server
//! messages and keys. Keys never draw and never do I/O; they return a
//! [`Cmd`] for the runner to spawn.

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use halo_proto::{Event, LogLevel, LogLine, ModelInfo, ModelState, RequestRecord, Status, now_ms};

use crate::fmt::Rate;
use crate::theme::Theme;

/// Finished requests stay in the activity block this long.
const SHOW_FINISHED: Duration = Duration::from_secs(8);
const TOAST: Duration = Duration::from_secs(5);
const MAX_LOGS: usize = 200;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    Up,
    Down,
    PageUp,
    PageDown,
    Top,
    Bottom,
    Open,
    Back,
    Tab,
    Load,
    Unload,
    Pull,
    Abort,
    Refresh,
    Quit,
}

/// Keys (README, "Console client"): `l` loads (so `→`/Enter
/// open), `h`/`←`/Esc go back, Tab moves between the models and the
/// activity rows.
pub fn parse_key(k: &KeyEvent) -> Option<Key> {
    use KeyCode::*;
    if k.modifiers.contains(KeyModifiers::CONTROL) {
        return matches!(k.code, Char('c')).then_some(Key::Quit);
    }
    Some(match k.code {
        Up | Char('k') => Key::Up,
        Down | Char('j') => Key::Down,
        PageUp => Key::PageUp,
        PageDown => Key::PageDown,
        Home | Char('g') => Key::Top,
        End | Char('G') => Key::Bottom,
        Enter | Right => Key::Open,
        Esc | Left | Char('h') => Key::Back,
        Tab | BackTab => Key::Tab,
        Char('l') => Key::Load,
        Char('u') => Key::Unload,
        Char('p') => Key::Pull,
        Char('x') => Key::Abort,
        Char('r') => Key::Refresh,
        Char('q') => Key::Quit,
        _ => return None,
    })
}

/// From the background tasks to the UI loop.
#[derive(Debug, Clone)]
pub enum Msg {
    Snapshot(Status),
    Event(Event),
    /// The event stream is up, on this server (`hailo-host:8840`), which
    /// changes when the client switched to another.
    Connected {
        host: String,
    },
    Disconnected {
        reason: String,
        retry_in: Duration,
    },
    /// An action finished: `Ok(toast)` or `Err(toast)`.
    Done(Result<String, String>),
}

/// The halod process a snapshot came from.
fn instance(s: &Status) -> (u32, u64) {
    (s.pid, s.started_at)
}

/// Side effects a key asks for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cmd {
    Model { id: String, action: &'static str },
    Abort { id: String, label: String },
    Refresh,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Conn {
    Connecting,
    Live,
    Retrying { reason: String, at: Instant },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Focus {
    Models,
    Activity,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum View {
    List,
    Model(String),
    Request(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Info,
    Ok,
    Warn,
    Err,
}

#[derive(Debug, Clone)]
pub struct Toast {
    pub text: String,
    pub tone: Tone,
    pub until: Instant,
}

/// One row of the activity block.
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Request(RequestRecord),
    /// A model being loaded, pulled or unloaded.
    Model(ModelInfo),
}

impl Item {
    pub fn key(&self) -> &str {
        match self {
            Item::Request(r) => &r.id,
            Item::Model(m) => &m.id,
        }
    }
}

pub struct App {
    /// `hailo-host:8840`: the server in use.
    pub host: String,
    pub theme: Theme,
    pub status: Option<Status>,
    /// Newest first.
    pub logs: VecDeque<LogLine>,
    pub conn: Conn,
    pub focus: Focus,
    /// Model list cursor.
    pub cursor: usize,
    /// Selected activity row, by request or model id, so the selection
    /// stays on the same job while rows come and go.
    pub selected: Option<String>,
    pub view: View,
    pub toast: Option<Toast>,
    pub quit: bool,
    downloads: HashMap<String, Rate>,
    /// Request id → when this client first saw it finished (None: it was
    /// already old when the dashboard started).
    finished: HashMap<String, Option<Instant>>,
}

impl App {
    pub fn new(host: &str, theme: Theme) -> Self {
        Self {
            host: host.into(),
            theme,
            status: None,
            logs: VecDeque::new(),
            conn: Conn::Connecting,
            focus: Focus::Models,
            cursor: 0,
            selected: None,
            view: View::List,
            toast: None,
            quit: false,
            downloads: HashMap::new(),
            finished: HashMap::new(),
        }
    }

    pub fn models(&self) -> &[ModelInfo] {
        self.status.as_ref().map_or(&[], |s| &s.models)
    }

    pub fn model_state(&self, id: &str) -> Option<&ModelState> {
        self.models().iter().find(|m| m.id == id).map(|m| &m.state)
    }

    pub fn say(&mut self, tone: Tone, text: impl Into<String>, now: Instant) {
        self.toast = Some(Toast {
            text: text.into(),
            tone,
            until: now + TOAST,
        });
    }

    pub fn toast(&self, now: Instant) -> Option<&Toast> {
        self.toast.as_ref().filter(|t| t.until > now)
    }

    pub fn apply(&mut self, msg: Msg, now: Instant) {
        match msg {
            Msg::Snapshot(s) | Msg::Event(Event::Status(s)) => self.snapshot(s, now),
            Msg::Event(Event::Model(m)) => self.model(m, now),
            Msg::Event(Event::Request(r)) => self.request(r, now),
            Msg::Event(Event::Log(l)) => self.log(l),
            Msg::Connected { host } => {
                self.conn = Conn::Live;
                self.host = host;
            }
            Msg::Disconnected { reason, retry_in } => {
                self.conn = Conn::Retrying {
                    reason,
                    at: now + retry_in,
                }
            }
            Msg::Done(Ok(text)) => self.say(Tone::Ok, text, now),
            Msg::Done(Err(text)) => {
                self.log(LogLine {
                    ts: now_ms(),
                    level: LogLevel::Error,
                    msg: text.trim_start_matches("✗ ").to_owned(),
                });
                self.say(Tone::Err, text, now);
            }
        }
    }

    fn snapshot(&mut self, s: Status, now: Instant) {
        let first = self.status.is_none();
        if let Some(old) = &self.status
            && instance(old) != instance(&s)
            && s.pid != 0
        {
            // A fresh process: its records start empty and nothing is loaded.
            let empty = !s.models.iter().any(|m| m.state.is_loaded());
            let what = if empty {
                "halod restarted · nothing loaded"
            } else {
                "halod restarted"
            };
            self.log(LogLine {
                ts: now_ms(),
                level: LogLevel::Info,
                msg: format!("{what} (pid {})", s.pid),
            });
            self.say(Tone::Ok, what, now);
            self.finished.clear();
        }
        for r in &s.recent {
            self.finished
                .entry(r.id.clone())
                .or_insert(if first { None } else { Some(now) });
        }
        self.finished.retain(|id, _| s.recent.iter().any(|r| &r.id == id));
        for m in &s.models {
            self.track_download(m, now);
        }
        self.cursor = self.cursor.min(s.models.len().saturating_sub(1));
        self.status = Some(s);
    }

    fn model(&mut self, m: ModelInfo, now: Instant) {
        self.track_download(&m, now);
        if let Some(s) = &mut self.status
            && let Some(slot) = s.models.iter_mut().find(|x| x.id == m.id)
        {
            *slot = m;
        }
    }

    fn track_download(&mut self, m: &ModelInfo, now: Instant) {
        match m.state {
            ModelState::Downloading { progress } => {
                self.downloads
                    .entry(m.id.clone())
                    .or_default()
                    .push(now, progress as f64);
            }
            _ => {
                self.downloads.remove(&m.id);
            }
        }
    }

    fn request(&mut self, r: RequestRecord, now: Instant) {
        let Some(s) = &mut self.status else { return };
        s.active.retain(|a| a.id != r.id);
        if r.state.is_finished() {
            self.finished.entry(r.id.clone()).or_insert(Some(now));
            s.recent.retain(|x| x.id != r.id);
            s.recent.insert(0, r);
        } else {
            s.active.push(r);
        }
    }

    fn log(&mut self, l: LogLine) {
        self.logs.push_front(l);
        self.logs.truncate(MAX_LOGS);
    }

    /// Download ETA in seconds, from recent progress samples.
    pub fn download_eta(&self, id: &str) -> Option<f64> {
        self.downloads.get(id)?.eta(1.0)
    }

    /// Live requests, models in transition, then requests that finished in
    /// the last few seconds (newest first).
    pub fn activity(&self, now: Instant) -> Vec<Item> {
        let Some(s) = &self.status else { return Vec::new() };
        let moving = |m: &&ModelInfo| {
            matches!(
                m.state,
                ModelState::Loading | ModelState::Unloading | ModelState::Downloading { .. }
            )
        };
        let fresh = |r: &&RequestRecord| matches!(self.finished.get(&r.id), Some(Some(t)) if now.duration_since(*t) < SHOW_FINISHED);
        let mut items: Vec<Item> = s.active.iter().cloned().map(Item::Request).collect();
        items.extend(s.models.iter().filter(moving).cloned().map(Item::Model));
        items.extend(s.recent.iter().filter(fresh).cloned().map(Item::Request));
        items
    }

    /// Index of the selected activity row, falling back to the first.
    pub fn activity_cursor(&self, items: &[Item]) -> Option<usize> {
        if items.is_empty() {
            return None;
        }
        let found = self
            .selected
            .as_ref()
            .and_then(|k| items.iter().position(|i| i.key() == k));
        Some(found.unwrap_or(0))
    }

    /// The model the load/unload/pull keys act on.
    fn target_model(&self, now: Instant) -> Option<String> {
        match (&self.view, self.focus) {
            (View::Model(id), _) => Some(id.clone()),
            (View::Request(id), _) => self.request_by_id(id).map(|r| r.model.clone()),
            (View::List, Focus::Models) => self.models().get(self.cursor).map(|m| m.id.clone()),
            (View::List, Focus::Activity) => {
                let items = self.activity(now);
                let i = self.activity_cursor(&items)?;
                Some(match &items[i] {
                    Item::Request(r) => r.model.clone(),
                    Item::Model(m) => m.id.clone(),
                })
            }
        }
    }

    pub fn request_by_id(&self, id: &str) -> Option<&RequestRecord> {
        let s = self.status.as_ref()?;
        s.active.iter().chain(&s.recent).find(|r| r.id == id)
    }

    /// The live request the abort key acts on.
    fn target_request(&self, now: Instant) -> Option<RequestRecord> {
        let r = match (&self.view, self.focus) {
            (View::Request(id), _) => self.request_by_id(id).cloned(),
            (View::List, Focus::Activity) => {
                let items = self.activity(now);
                match items.get(self.activity_cursor(&items)?) {
                    Some(Item::Request(r)) => Some(r.clone()),
                    _ => None,
                }
            }
            _ => None,
        };
        r.filter(|r| !r.state.is_finished())
    }

    pub fn key(&mut self, key: Key, now: Instant) -> Option<Cmd> {
        match key {
            Key::Quit => self.quit = true,
            Key::Up => self.step(-1, now),
            Key::Down => self.step(1, now),
            Key::PageUp => self.step(-10, now),
            Key::PageDown => self.step(10, now),
            Key::Top => self.step(isize::MIN / 2, now),
            Key::Bottom => self.step(isize::MAX / 2, now),
            Key::Open => self.open(now),
            Key::Back => match self.view {
                View::List => self.focus = Focus::Models,
                _ => self.view = View::List,
            },
            Key::Tab => self.switch_focus(now),
            Key::Refresh => return Some(Cmd::Refresh),
            Key::Load | Key::Unload | Key::Pull => {
                let action = match key {
                    Key::Load => "load",
                    Key::Unload => "unload",
                    _ => "pull",
                };
                let Some(id) = self.target_model(now) else {
                    self.say(Tone::Warn, "no model selected", now);
                    return None;
                };
                self.say(Tone::Info, format!("{}: {id}", gerund(action)), now);
                return Some(Cmd::Model { id, action });
            }
            Key::Abort => {
                let Some(r) = self.target_request(now) else {
                    self.say(Tone::Warn, "select a live request first (Tab)", now);
                    return None;
                };
                let label = request_label(&r);
                self.say(Tone::Info, format!("aborting: {label}"), now);
                return Some(Cmd::Abort { id: r.id, label });
            }
        }
        None
    }

    fn step(&mut self, delta: isize, now: Instant) {
        if self.view != View::List {
            return;
        }
        match self.focus {
            Focus::Models => {
                let n = self.models().len();
                self.cursor = self.cursor.saturating_add_signed(delta).min(n.saturating_sub(1));
            }
            Focus::Activity => {
                let items = self.activity(now);
                if let Some(i) = self.activity_cursor(&items) {
                    let j = i.saturating_add_signed(delta).min(items.len() - 1);
                    self.selected = Some(items[j].key().to_owned());
                }
            }
        }
    }

    fn open(&mut self, now: Instant) {
        if self.view != View::List {
            return;
        }
        self.view = match self.focus {
            Focus::Models => match self.models().get(self.cursor) {
                Some(m) => View::Model(m.id.clone()),
                None => return,
            },
            Focus::Activity => {
                let items = self.activity(now);
                match self.activity_cursor(&items).map(|i| &items[i]) {
                    Some(Item::Request(r)) => View::Request(r.id.clone()),
                    Some(Item::Model(m)) => View::Model(m.id.clone()),
                    None => return,
                }
            }
        };
    }

    fn switch_focus(&mut self, now: Instant) {
        self.view = View::List;
        self.focus = match self.focus {
            Focus::Activity => Focus::Models,
            Focus::Models => {
                let items = self.activity(now);
                let Some(i) = self.activity_cursor(&items) else {
                    self.say(Tone::Warn, "no activity to select", now);
                    return;
                };
                self.selected = Some(items[i].key().to_owned());
                Focus::Activity
            }
        };
    }

    /// Requests that are still running on the server.
    pub fn live_requests(&self) -> usize {
        self.status.as_ref().map_or(0, |s| s.active.len())
    }
}

pub fn gerund(action: &str) -> &'static str {
    match action {
        "load" => "loading",
        "unload" => "unloading",
        "pull" => "pulling",
        _ => "working on",
    }
}

pub fn past(action: &str) -> &'static str {
    match action {
        "load" => "loaded",
        "unload" => "unloaded",
        "pull" => "pulled",
        _ => "done",
    }
}

/// `whisper-small · 192.0.2.20`: the one name of a request on the rows,
/// the toasts and the details. The model says what it is; the peer comes
/// last so a narrow column cuts it first.
pub fn request_label(r: &RequestRecord) -> String {
    let peer = r.peer.rsplit_once(':').map_or(r.peer.as_str(), |(host, _)| host);
    format!("{} · {peer}", r.model)
}

#[cfg(test)]
pub(crate) mod tests {
    use halo_proto::{DeviceStatus, ModelKind, RequestState};

    use super::*;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    #[test]
    fn keys() {
        assert_eq!(parse_key(&key(KeyCode::Up)), Some(Key::Up));
        assert_eq!(parse_key(&key(KeyCode::Char('j'))), Some(Key::Down));
        assert_eq!(parse_key(&key(KeyCode::Char('G'))), Some(Key::Bottom));
        assert_eq!(parse_key(&key(KeyCode::Enter)), Some(Key::Open));
        assert_eq!(parse_key(&key(KeyCode::Right)), Some(Key::Open));
        assert_eq!(parse_key(&key(KeyCode::Esc)), Some(Key::Back));
        assert_eq!(parse_key(&key(KeyCode::Char('h'))), Some(Key::Back));
        assert_eq!(parse_key(&key(KeyCode::BackTab)), Some(Key::Tab));
        assert_eq!(parse_key(&key(KeyCode::Char('l'))), Some(Key::Load));
        assert_eq!(parse_key(&key(KeyCode::Char('x'))), Some(Key::Abort));
        assert_eq!(parse_key(&key(KeyCode::Char('q'))), Some(Key::Quit));
        let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        assert_eq!(parse_key(&ctrl_c), Some(Key::Quit));
        let ctrl_l = KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL);
        assert_eq!(parse_key(&ctrl_l), None);
        assert_eq!(parse_key(&key(KeyCode::Char('é'))), None);
        assert_eq!(parse_key(&key(KeyCode::F(5))), None);
    }

    pub fn status() -> Status {
        let mut asr = RequestRecord::new("req_a", ModelKind::Asr, "whisper-small", "192.0.2.20:5555");
        asr.state = RequestState::Running;
        let mut chat = RequestRecord::new("req_c", ModelKind::Llm, "qwen2.5-1.5b", "10.9.8.7:1");
        chat.state = RequestState::Running;
        Status {
            version: "0.1.0".into(),
            uptime_s: 60,
            pid: 4242,
            started_at: 1_700_000_000_000,
            rss_mb: 77,
            restarting: None,
            device: DeviceStatus {
                arch: "HAILO10H".into(),
                fw: "5.4.0".into(),
                temperature_c: Some(71.0),
                host_mem_available_mb: 2900,
                host_mem_total_mb: 8000,
                mem_used_est_mb: 3600,
                mem_used_mb: None,
                mem_total_mb: Some(8192),
                network_groups_used: 0,
                network_groups_max: 0,
                mem_free_mb: None,
                error: None,
            },
            models: vec![
                ModelInfo::new("whisper-small", ModelKind::Asr, ModelState::Busy),
                ModelInfo::new("qwen2.5-1.5b", ModelKind::Llm, ModelState::Busy),
                ModelInfo::new("yolov8n", ModelKind::Detect, ModelState::Unloaded),
            ],
            active: vec![asr, chat],
            recent: vec![],
            wyoming: None,
        }
    }

    #[test]
    fn abort_follows_the_selected_request_not_its_index() {
        let now = Instant::now();
        let mut app = App::new("h:1", Theme::default());
        app.apply(Msg::Snapshot(status()), now);
        assert_eq!(app.key(Key::Abort, now), None, "abort needs the activity focus");
        assert_eq!(app.toast(now).unwrap().tone, Tone::Warn);

        app.key(Key::Tab, now);
        app.key(Key::Down, now);
        assert_eq!(app.selected.as_deref(), Some("req_c"));
        // The transcription finishes: the chat row moves up but stays selected.
        let mut done = app.status.as_ref().unwrap().active[0].clone();
        done.state = RequestState::Done;
        app.apply(Msg::Event(Event::Request(done)), now);
        let cmd = app.key(Key::Abort, now);
        assert_eq!(
            cmd,
            Some(Cmd::Abort {
                id: "req_c".into(),
                label: "qwen2.5-1.5b · 10.9.8.7".into()
            })
        );
        // The finished one is still shown for a moment, then drops out.
        let ids: Vec<String> = app.activity(now).iter().map(|i| i.key().to_owned()).collect();
        assert_eq!(ids, ["req_c", "req_a"]);
        assert_eq!(app.activity(now + SHOW_FINISHED).len(), 1);
    }

    #[test]
    fn model_keys_and_views() {
        let now = Instant::now();
        let mut app = App::new("h:1", Theme::default());
        assert_eq!(app.key(Key::Load, now), None);
        app.apply(Msg::Snapshot(status()), now);
        app.key(Key::Bottom, now);
        assert_eq!(app.cursor, 2);
        assert_eq!(
            app.key(Key::Load, now),
            Some(Cmd::Model {
                id: "yolov8n".into(),
                action: "load"
            })
        );
        assert_eq!(app.toast(now).unwrap().text, "loading: yolov8n");
        assert!(app.toast(now + TOAST).is_none(), "toasts expire");
        app.key(Key::Open, now);
        assert_eq!(app.view, View::Model("yolov8n".into()));
        app.key(Key::Up, now);
        assert_eq!(app.cursor, 2, "no list movement inside details");
        app.key(Key::Back, now);
        assert_eq!(app.view, View::List);
        app.key(Key::Top, now);
        assert_eq!(app.cursor, 0);
        assert_eq!(app.key(Key::Refresh, now), Some(Cmd::Refresh));
        app.key(Key::Quit, now);
        assert!(app.quit);
    }

    #[test]
    fn a_restart_is_noticed() {
        let now = Instant::now();
        let mut app = App::new("h:1", Theme::default());
        app.apply(Msg::Snapshot(status()), now);
        assert!(app.toast(now).is_none());
        let mut s = status();
        s.restarting = Some("unload qwen2.5-1.5b".into());
        app.apply(Msg::Event(Event::Status(s.clone())), now);
        app.apply(
            Msg::Disconnected {
                reason: "halod unreachable".into(),
                retry_in: Duration::from_millis(500),
            },
            now,
        );
        assert!(app.toast(now).is_none(), "no error while it restarts");
        let mut fresh = status();
        fresh.pid += 1;
        fresh.started_at += 5000;
        fresh.active.clear();
        for m in &mut fresh.models {
            m.state = ModelState::Unloaded;
        }
        app.apply(Msg::Connected { host: app.host.clone() }, now);
        app.apply(Msg::Event(Event::Status(fresh)), now);
        assert_eq!(app.toast(now).unwrap().text, "halod restarted · nothing loaded");
        assert_eq!(app.logs[0].msg, "halod restarted · nothing loaded (pid 4243)");
    }

    #[test]
    fn events_update_the_snapshot() {
        let now = Instant::now();
        let mut app = App::new("h:1", Theme::default());
        let mut old = RequestRecord::new("req_old", ModelKind::Llm, "q", "p");
        old.state = RequestState::Done;
        let mut s = status();
        s.recent.push(old);
        app.apply(Msg::Snapshot(s), now);
        assert!(
            app.activity(now).iter().all(|i| i.key() != "req_old"),
            "requests finished before start are not shown"
        );
        let m = ModelInfo::new("yolov8n", ModelKind::Detect, ModelState::Downloading { progress: 0.2 });
        app.apply(Msg::Event(Event::Model(m)), now);
        let m = ModelInfo::new("yolov8n", ModelKind::Detect, ModelState::Downloading { progress: 0.4 });
        app.apply(Msg::Event(Event::Model(m)), now + Duration::from_secs(1));
        let eta = app.download_eta("yolov8n").unwrap();
        assert!((eta - 3.0).abs() < 0.01, "{eta}");
        assert!(app.activity(now).iter().any(|i| i.key() == "yolov8n"));
        app.apply(
            Msg::Event(Event::Log(LogLine {
                ts: 1,
                level: LogLevel::Info,
                msg: "loaded".into(),
            })),
            now,
        );
        app.apply(Msg::Done(Err("✗ failed: load x · boom".into())), now);
        assert_eq!(app.logs[0].msg, "failed: load x · boom");
        assert_eq!(app.logs[1].msg, "loaded");
        app.apply(
            Msg::Disconnected {
                reason: "refused".into(),
                retry_in: Duration::from_secs(2),
            },
            now,
        );
        assert!(matches!(app.conn, Conn::Retrying { .. }));
        app.apply(Msg::Connected { host: app.host.clone() }, now);
        assert_eq!(app.conn, Conn::Live);
    }
}
