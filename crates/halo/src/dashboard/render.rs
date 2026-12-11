//! The dashboard frame: a pure function of [`App`] and the clock. Five
//! zones, top to bottom: header, model list (or details), activity, status,
//! hints. Every line fits the width; the hints are always the last rows.

use std::time::Instant;

use halo_proto::{ModelInfo, ModelState, RequestState};
use ratatui::style::Style;
use ratatui::text::{Line, Span};

use super::activity::activity_block;
use super::app::{App, Conn, Focus, Tone, View, request_label};
use super::details::{model_details, request_details};
use crate::fmt;
use crate::text::{self, span};
use crate::theme::Theme;

/// Columns of the model list; the id and detail share what is left.
const GUTTER: usize = 3;
const KIND_W: usize = 9;
const STATE_W: usize = 12;
/// Below this much room the detail column is dropped.
const MIN_FLEX_FOR_DETAIL: usize = 36;

pub fn render(app: &App, width: u16, height: u16, now: Instant, now_ms: u64) -> Vec<Line<'static>> {
    let (w, h) = (width as usize, height as usize);
    let hints = hint_lines(app, w, now);
    let fixed = 1 + 2 + 1 + hints.len();

    let items = app.activity(now);
    let room = h.saturating_sub(fixed + 1);
    let activity = activity_block(app, &items, w, h, room, now_ms);
    let body_rows = h.saturating_sub(fixed + activity.len());

    let mut lines = vec![header(app, w)];
    lines.extend(match &app.view {
        View::List => model_list(app, w, body_rows + 2, now_ms),
        View::Model(id) => model_details(app, id, w, body_rows + 2, now_ms),
        View::Request(id) => request_details(app, id, w, body_rows + 2, now_ms),
    });
    lines.extend(activity);
    let mut bottom = vec![status_line(app, w, now)];
    bottom.extend(hints);
    lines.truncate(h.saturating_sub(bottom.len()));
    lines.extend(bottom);
    let skip = lines.len().saturating_sub(h);
    lines.into_iter().skip(skip).map(|l| text::fit(l, w)).collect()
}

/// `● halo hailo-host:8840 · hailo-host RAM 2.9 GB free · halod 77 MB · Hailo ~3.6/8 GB · 71°C · 1 active · 0 queued  ▶ …`.
/// When it does not fit, the least important parts go first: the running
/// request, the counts (the status line has them), the temperature.
fn header(app: &App, w: usize) -> Line<'static> {
    let t = &app.theme;
    let mut spans = vec![
        Span::styled("●", t.accent()),
        Span::styled(" halo ", t.bold()),
        Span::raw(app.host.clone()),
    ];
    let Some(s) = &app.status else {
        spans.push(Span::styled(" · connecting…", t.dim()));
        return text::fit(Line::from(spans), w);
    };
    // (priority, text, style): 0 always stays, higher numbers go first.
    let mut parts: Vec<(u8, String, Style)> = Vec::new();
    if s.restarting.is_some() {
        parts.push((0, "restarting…".into(), t.accent2()));
    }
    if s.device.error.is_some() {
        parts.push((0, "✗ Hailo not answering".into(), t.err()));
    }
    let free = s.device.host_mem_available_mb;
    let ram_style = if free < 800 { t.warn() } else { Style::new() };
    let host = app.host.split(':').next().unwrap_or_default();
    parts.push((1, format!("{host} RAM {} free", fmt::mb(free)), ram_style));
    if s.rss_mb > 0 {
        parts.push((2, format!("halod {} MB", s.rss_mb), Style::new()));
    }
    if let Some(total) = s.device.mem_total_mb {
        let hailo = match s.device.mem_used_mb {
            Some(used) => format!("Hailo {}", gb_of(used, total)),
            None => format!("Hailo ~{}", gb_of(s.device.mem_used_est_mb, total)),
        };
        parts.push((1, hailo, Style::new()));
    }
    let (ng_used, ng_max) = (s.device.network_groups_used, s.device.network_groups_max);
    if ng_max > 0 {
        let style = if ng_used >= ng_max { t.warn() } else { Style::new() };
        parts.push((2, format!("{ng_used}/{ng_max} NG"), style));
    }
    if let Some(c) = s.device.temperature_c {
        let style = if c >= 85.0 { t.warn() } else { Style::new() };
        parts.push((3, format!("{c:.0}°C"), style));
    }
    let queued = s.active.iter().filter(|r| r.state == RequestState::Queued).count();
    let running = s.active.len() - queued;
    parts.push((4, format!("{running} active · {queued} queued"), Style::new()));
    let running = s.active.iter().find(|r| r.state == RequestState::Running);
    let mut label = running.map(|r| format!("▶ {}", request_label(r)));
    let width = |parts: &[(u8, String, Style)], label: Option<&str>| {
        let label_w = label.map_or(0, |l| 2 + text::width(l));
        text::width(&app.host) + 7 + label_w + parts.iter().map(|p| 3 + text::width(&p.1)).sum::<usize>()
    };
    if width(&parts, label.as_deref()) > w {
        label = None;
    }
    while width(&parts, None) > w {
        let Some(i) = (0..parts.len())
            .filter(|&i| parts[i].0 > 0)
            .max_by_key(|&i| (parts[i].0, i))
        else {
            break;
        };
        parts.remove(i);
    }
    for (_, text, style) in parts {
        spans.push(Span::raw(" · "));
        spans.push(Span::styled(text, style));
    }
    if let Some(l) = label {
        spans.push(Span::styled(format!("  {l}"), t.accent2()));
    }
    text::fit(Line::from(spans), w)
}

/// `3.6/8 GB` from MB figures.
fn gb_of(used_mb: u64, total_mb: u64) -> String {
    let used = used_mb as f64 / 1024.0;
    let used = if used_mb == 0 { "0".into() } else { format!("{used:.1}") };
    format!("{used}/{:.0} GB", total_mb as f64 / 1024.0)
}

/// Widths of the id and detail columns.
fn flex_columns(w: usize) -> (usize, usize) {
    let flex = w.saturating_sub(GUTTER + KIND_W + 2 + STATE_W).max(4);
    if flex < MIN_FLEX_FOR_DETAIL {
        (flex, 0)
    } else {
        let id = flex * 3 / 7;
        (id, flex - id - 1)
    }
}

fn model_list(app: &App, w: usize, rows: usize, now_ms: u64) -> Vec<Line<'static>> {
    let t = &app.theme;
    let models = app.models();
    let (id_w, detail_w) = flex_columns(w);
    let mut lines = vec![Line::from(format!("Models ({})", models.len()))];
    let mut head = vec![
        Span::raw(" ".repeat(GUTTER)),
        span("Kind", KIND_W, false, t.dim()),
        span("Model", id_w, false, t.dim()),
    ];
    if detail_w > 0 {
        head.push(Span::raw(" "));
        head.push(span("Detail", detail_w, false, t.dim()));
    }
    head.push(Span::raw("  "));
    head.push(span("State", STATE_W, false, t.dim()));
    lines.push(Line::from(head));

    let rows = rows.saturating_sub(2).max(1);
    let top = app
        .cursor
        .saturating_sub(rows / 2)
        .min(models.len().saturating_sub(rows));
    for (i, m) in models.iter().enumerate().skip(top).take(rows) {
        let selected = i == app.cursor && app.focus == Focus::Models;
        let gutter = if selected {
            Span::styled("❯  ", t.accent())
        } else {
            Span::raw("   ")
        };
        let base = if selected { t.bold() } else { Style::new() };
        let (state, state_style) = state_cell(&m.state, t);
        let mut spans = vec![
            gutter,
            span(m.kind.as_str(), KIND_W, false, t.dim()),
            span(&m.id, id_w, false, base),
        ];
        if detail_w > 0 {
            let (detail, style) = detail_cell(m, now_ms, t);
            spans.push(Span::raw(" "));
            spans.push(span(&detail, detail_w, false, style));
        }
        spans.push(Span::raw("  "));
        spans.push(span(&state, STATE_W, false, state_style.patch(base)));
        lines.push(Line::from(spans));
    }
    while lines.len() < rows + 2 {
        lines.push(Line::from(""));
    }
    lines
}

/// The state column, colored by meaning.
pub(super) fn state_cell(state: &ModelState, t: &Theme) -> (String, Style) {
    match state {
        ModelState::Absent => ("absent".into(), t.dim()),
        ModelState::Downloading { progress } => (format!("↓ {}", fmt::percent(*progress as f64)), t.accent2()),
        ModelState::Unloaded => ("unloaded".into(), t.dim()),
        ModelState::Loading => ("loading…".into(), t.accent2()),
        ModelState::Ready => ("ready".into(), t.ok()),
        ModelState::Busy => ("▶ busy".into(), t.accent2()),
        ModelState::Unloading => ("unloading…".into(), t.accent2()),
        ModelState::Error { .. } => ("✗ error".into(), t.err()),
    }
}

/// `used 2m ago · 7.8 tok/s · pinned · 2 queued`, or the error message.
fn detail_cell(m: &ModelInfo, now_ms: u64, t: &Theme) -> (String, Style) {
    if let ModelState::Error { msg } = &m.state {
        return (msg.clone(), t.err());
    }
    let mut parts = Vec::new();
    if let Some(ts) = m.last_used {
        parts.push(format!("used {}", fmt::ago(now_ms, ts)));
    }
    if let Some(r) = m.tok_per_s {
        parts.push(format!("{r:.1} tok/s"));
    }
    if m.pinned {
        parts.push("pinned".into());
    }
    if m.queue_len > 0 {
        parts.push(format!("{} queued", m.queue_len));
    }
    (parts.join(" · "), t.dim())
}

/// `● 1 active / 0 queued / 12 done · up 2:13:05 · halod 0.1.0 · HAILO10H
/// fw 5.4.0 · wyoming :10300`, or the connection trouble, or halod
/// restarting.
fn status_line(app: &App, w: usize, now: Instant) -> Line<'static> {
    let t = &app.theme;
    let restarting = app.status.as_ref().and_then(|s| s.restarting.clone());
    let line = match (&app.conn, &app.status) {
        (Conn::Retrying { at, .. }, _) if restarting.is_some() => {
            let secs = at.saturating_duration_since(now).as_secs_f64().ceil();
            let why = restarting.unwrap_or_default();
            Line::from(vec![
                Span::styled("● ", t.accent2()),
                Span::styled(
                    format!("halod restarting ({why}) · reconnecting in {secs:.0}s"),
                    t.accent2(),
                ),
            ])
        }
        (Conn::Retrying { reason, at }, _) => {
            let secs = at.saturating_duration_since(now).as_secs_f64().ceil();
            Line::from(vec![
                Span::styled("● ", t.warn()),
                Span::styled(format!("reconnecting in {secs:.0}s · {reason}"), t.warn()),
            ])
        }
        (_, None) => Line::from(vec![
            Span::styled("● ", t.accent2()),
            Span::styled(format!("connecting to {}…", app.host), t.accent2()),
        ]),
        (conn, Some(s)) => {
            let queued = s.active.iter().filter(|r| r.state == RequestState::Queued).count();
            let done = s.recent.iter().filter(|r| r.state == RequestState::Done).count();
            let failed = s.recent.iter().filter(|r| r.state == RequestState::Failed).count();
            let mut spans = vec![
                Span::styled("● ", t.accent()),
                Span::raw(format!(
                    "{} active / {queued} queued / {done} done",
                    s.active.len() - queued
                )),
            ];
            if failed > 0 {
                spans.push(Span::raw(" / "));
                spans.push(Span::styled(format!("{failed} failed"), t.err()));
            }
            spans.push(Span::styled(
                format!(
                    " · up {} · halod {} · {} fw {}",
                    fmt::duration(s.uptime_s as f64),
                    s.version,
                    s.device.arch,
                    s.device.fw
                ),
                t.dim(),
            ));
            if let Some(w) = &s.wyoming {
                let port = w.listen.rsplit_once(':').map_or(w.listen.as_str(), |(_, p)| p);
                spans.push(Span::styled(format!(" · wyoming :{port}"), t.dim()));
            }
            if *conn == Conn::Connecting {
                spans.push(Span::styled(" · connecting events…", t.accent2()));
            }
            Line::from(spans)
        }
    };
    text::fit(line, w)
}

fn chips(app: &App) -> Vec<(&'static str, &'static str)> {
    let mut chips = Vec::new();
    if app.view != View::List {
        chips.push(("Esc", "back"));
    }
    chips.extend([("l", "load"), ("u", "unload"), ("p", "pull"), ("x", "abort")]);
    if app.view == View::List {
        let tab = if app.focus == Focus::Models {
            "activity"
        } else {
            "models"
        };
        chips.push(("Tab", tab));
        chips.push(("Enter", "details"));
    }
    chips.extend([("r", "refresh"), ("q", "quit")]);
    chips
}

/// Chips `key label` joined by two spaces, wrapped greedily.
fn wrap_chips(chips: &[(&'static str, &'static str)], w: usize, t: &Theme) -> Vec<Line<'static>> {
    let mut rows: Vec<Vec<Span<'static>>> = vec![Vec::new()];
    let mut used = 0;
    for &(key, label) in chips {
        let cw = text::width(key) + 1 + text::width(label);
        if used > 0 && used + 2 + cw > w {
            rows.push(Vec::new());
            used = 0;
        }
        let row = rows.last_mut().expect("never empty");
        if used > 0 {
            row.push(Span::raw("  "));
            used += 2;
        }
        row.push(Span::styled(key, t.accent()));
        row.push(Span::styled(format!(" {label}"), t.dim()));
        used += cw;
    }
    rows.into_iter().map(Line::from).collect()
}

/// At most 3 rows of chips, dropping chips before `q quit` when the
/// terminal is too narrow; a live toast replaces the first row.
fn hint_lines(app: &App, w: usize, now: Instant) -> Vec<Line<'static>> {
    let t = &app.theme;
    let mut chips = chips(app);
    let mut lines = wrap_chips(&chips, w, t);
    while lines.len() > 3 && chips.len() > 1 {
        chips.remove(chips.len() - 2);
        lines = wrap_chips(&chips, w, t);
    }
    if let Some(toast) = app.toast(now) {
        let style = match toast.tone {
            Tone::Info => t.accent2(),
            Tone::Ok => t.ok(),
            Tone::Warn => t.warn(),
            Tone::Err => t.err(),
        };
        let mark = match toast.tone {
            Tone::Ok if !toast.text.starts_with('✓') => "✓ ",
            Tone::Err if !toast.text.starts_with('✗') => "✗ ",
            _ => "",
        };
        lines[0] = Line::from(Span::styled(format!("{mark}{}", toast.text), style));
    }
    lines.into_iter().map(|l| text::fit(l, w)).collect()
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use halo_proto::{Event, LogLevel, LogLine, ModelKind, RequestRecord, now_ms};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use ratatui::widgets::Paragraph;

    use super::super::app::tests::status;
    use super::super::app::{Key, Msg};
    use super::*;

    /// A busy server: a transcription, a chat, a queued request, a model
    /// downloading and one loading, one in error, a fresh failure, logs.
    fn busy_app(now: Instant) -> App {
        let ms = now_ms();
        let mut s = status();
        s.active[0].progress = Some(0.45);
        s.active[0].audio_s = Some(3725.0);
        s.active[0].started_at = ms - 240_000;
        s.active[1].completion_tokens = Some(112);
        s.active[1].tok_per_s = Some(7.8);
        let mut queued = RequestRecord::new("req_q", ModelKind::Detect, "yolov8n", "192.0.2.30:4000");
        queued.state = RequestState::Queued;
        s.active.push(queued);
        let mut m = ModelInfo::new("qwen2-vl-2b", ModelKind::Vlm, ModelState::Downloading { progress: 0.4 });
        m.host_mb = 2100;
        s.models.push(m);
        s.models
            .push(ModelInfo::new("scrfd_10g", ModelKind::Face, ModelState::Loading));
        s.models.push(ModelInfo::new(
            "resnet_v1_18",
            ModelKind::Classify,
            ModelState::Error {
                msg: "HAILO_OUT_OF_PHYSICAL_DEVICES(74): another process holds the device".into(),
            },
        ));
        for (i, m) in s.models.iter_mut().enumerate() {
            m.host_mb = m.host_mb.max(100 + 50 * i as u64);
            m.last_used = Some(ms - 60_000 * i as u64);
        }
        s.models[0].pinned = true;
        s.models[1].tok_per_s = Some(7.8);
        let mut app = App::new("hailo-host:8840", Theme::default());
        app.apply(Msg::Snapshot(s), now);
        let mut failed = RequestRecord::new("req_f", ModelKind::Llm, "qwen2.5-1.5b", "10.9.8.7:9");
        failed.state = RequestState::Failed;
        failed.error = Some("prompt is 2300 tokens, the context is 2048".into());
        app.apply(Msg::Event(Event::Request(failed)), now);
        app.apply(Msg::Connected { host: app.host.clone() }, now);
        for (i, msg) in [
            "loaded whisper-small in 3.2 s",
            "chip at 81 °C",
            "pull qwen2-vl-2b started",
        ]
        .into_iter()
        .enumerate()
        {
            let level = if i == 1 { LogLevel::Warn } else { LogLevel::Info };
            app.apply(
                Msg::Event(Event::Log(LogLine {
                    ts: ms - 1000 * i as u64,
                    level,
                    msg: msg.into(),
                })),
                now,
            );
        }
        app
    }

    fn draw(app: &App, w: u16, h: u16, now: Instant) -> Vec<String> {
        let lines = render(app, w, h, now, now_ms());
        assert!(lines.len() <= h as usize, "{w}x{h}: {} lines", lines.len());
        for l in &lines {
            assert!(l.width() <= w as usize, "{w}x{h}: too wide: {l}");
        }
        let mut term = Terminal::new(TestBackend::new(w, h)).unwrap();
        term.draw(|f| f.render_widget(Paragraph::new(lines), f.area())).unwrap();
        let buf = term.backend().buffer().clone();
        (0..h)
            .map(|y| (0..w).map(|x| buf[(x, y)].symbol().to_string()).collect::<String>())
            .map(|row| row.trim_end().to_owned())
            .collect()
    }

    const SIZES: [(u16, u16); 3] = [(60, 20), (80, 24), (120, 40)];

    fn check_frame(rows: &[String], h: u16) {
        assert!(rows[0].starts_with("● halo hailo-host:8840"), "header: {}", rows[0]);
        let tail = &rows[h as usize - 3..];
        assert!(tail.iter().any(|r| r.contains("q quit")), "hints: {tail:?}");
    }

    #[test]
    fn fits_every_size_in_every_view() {
        let now = Instant::now();
        let mut app = busy_app(now);
        for (w, h) in SIZES {
            check_frame(&draw(&app, w, h, now), h);
        }
        app.key(Key::Tab, now);
        app.key(Key::Down, now);
        for (w, h) in SIZES {
            check_frame(&draw(&app, w, h, now), h);
        }
        app.key(Key::Open, now);
        assert!(matches!(app.view, View::Request(_)));
        for (w, h) in SIZES {
            let rows = draw(&app, w, h, now);
            check_frame(&rows, h);
            assert!(rows.iter().any(|r| r.contains("Esc back")));
        }
        app.key(Key::Back, now);
        app.key(Key::Tab, now);
        app.key(Key::Bottom, now);
        app.key(Key::Open, now);
        assert_eq!(app.view, View::Model("resnet_v1_18".into()));
        for (w, h) in SIZES {
            check_frame(&draw(&app, w, h, now), h);
        }
        // Empty, unconnected, tiny: still a header and the hints.
        let empty = App::new("hailo-host:8840", Theme::default());
        for (w, h) in SIZES.into_iter().chain([(40, 6), (20, 4)]) {
            let rows = draw(&empty, w, h, now);
            assert!(rows.iter().any(|r| r.contains("q quit")), "{w}x{h}: {rows:?}");
        }
    }

    #[test]
    fn shows_the_zones_in_order() {
        let now = Instant::now();
        let app = busy_app(now);
        let rows = draw(&app, 120, 40, now);
        // First row at or after `from` containing `needle`.
        let find_from = |from: usize, needle: &str| {
            rows.iter()
                .skip(from)
                .position(|r| r.contains(needle))
                .map(|i| i + from)
                .unwrap_or_else(|| panic!("{needle} missing: {rows:#?}"))
        };
        // Below the header, which names the running request too.
        let find = |needle: &str| find_from(1, needle);
        assert!(
            rows[0].contains("hailo-host RAM 2.8 GB free · halod 77 MB · Hailo ~3.5/8 GB · 71°C · 2 active · 1 queued"),
            "{}",
            rows[0]
        );
        // The running request is the first to go when the header is full.
        assert!(!rows[0].contains("▶"), "{}", rows[0]);
        assert!(
            header(&app, 160)
                .to_string()
                .ends_with("1 queued  ▶ whisper-small · 192.0.2.20")
        );
        let narrow = header(&app, 70).to_string();
        assert_eq!(
            narrow,
            "● halo hailo-host:8840 · hailo-host RAM 2.8 GB free · Hailo ~3.5/8 GB"
        );
        // A reading from the device replaces the estimate.
        let mut read = busy_app(now);
        if let Some(st) = read.status.as_mut() {
            st.device.mem_used_mb = Some(5217);
            st.device.mem_total_mb = Some(7221);
        }
        assert!(header(&read, 160).to_string().contains(" · Hailo 5.1/7 GB · "));
        // The device's network groups, from servers that budget them.
        if let Some(st) = read.status.as_mut() {
            (st.device.network_groups_used, st.device.network_groups_max) = (23, 26);
        }
        assert!(
            header(&read, 160)
                .to_string()
                .contains(" · Hailo 5.1/7 GB · 23/26 NG · ")
        );
        let (models, activity, status) = (find("Models (6)"), find("Activity"), find("● 2 active / 1 queued"));
        assert!(models < activity && activity < status);
        assert!(rows[models + 2].starts_with("❯  asr"), "cursor on the first model");
        let asr = &rows[find("whisper-small · 192.0.2.20 ")];
        assert!(asr.starts_with("▶ "), "{asr}");
        assert!(asr.contains("45% · 27:56/1:02:05 · 7.0× realtime · 4:53"), "{asr}");
        assert!(rows[find("qwen2.5-1.5b · 10.9.8.7  ")].contains("?% · 112 tok · 7.8 tok/s"));
        assert!(rows[find("yolov8n · 192.0.2.30")].ends_with("queued"));
        assert!(rows[find_from(activity, "  qwen2-vl-2b ")].contains("40% · downloading · --:--"));
        assert!(rows[find_from(activity, "  scrfd_10g ")].contains("?% · loading model · --:--"));
        assert!(rows[find("prompt is 2300 tokens")].contains("✗ "));
        assert!(
            find("pull qwen2-vl-2b started") < find("chip at 81 °C"),
            "newest log first"
        );
        assert!(rows.last().unwrap().contains("q quit"));
    }

    #[test]
    fn toast_replaces_the_first_hint_row_only() {
        let now = Instant::now();
        let mut app = busy_app(now);
        let before = draw(&app, 80, 24, now);
        app.key(Key::Load, now);
        let after = draw(&app, 80, 24, now);
        assert_eq!(before.len(), after.len());
        let hints_at = after
            .iter()
            .position(|r| r.starts_with("loading: whisper-small"))
            .unwrap();
        assert_eq!(before[..hints_at], after[..hints_at], "nothing above the hints moves");
        assert!(after.last().unwrap().contains("q quit"));
        let later = draw(&app, 80, 24, now + Duration::from_secs(6));
        assert_eq!(later, before, "the toast is gone after 5 s");
    }

    #[test]
    fn a_restart_shows_calmly_in_the_header_and_status_line() {
        let now = Instant::now();
        let mut app = busy_app(now);
        let mut s = app.status.clone().unwrap();
        s.restarting = Some("unload qwen3-vl-2b".into());
        s.device.error = Some("hailo device not answering".into());
        app.apply(Msg::Event(Event::Status(s)), now);
        app.apply(
            Msg::Disconnected {
                reason: "halod unreachable at http://hailo-host:8840".into(),
                retry_in: Duration::from_secs(1),
            },
            now,
        );
        for (w, h) in SIZES {
            let rows = draw(&app, w, h, now);
            check_frame(&rows, h);
            assert!(rows[0].contains("· restarting… · ✗ Hailo not answering"), "{}", rows[0]);
            assert!(
                rows.iter().any(
                    |r| r.starts_with("● halod restarting (unload qwen3-vl-2b) · reconnecting in 1s")
                        || (w < 80 && r.starts_with("● halod restarting"))
                ),
                "{rows:#?}"
            );
        }
    }

    #[test]
    fn the_wyoming_listener_shows_in_the_status_line() {
        let now = Instant::now();
        let mut app = busy_app(now);
        let mut s = app.status.clone().unwrap();
        s.wyoming = Some(halo_proto::WyomingStatus {
            listen: "127.0.0.1:10300".into(),
            model: "fluid-speech-pro".into(),
            connections: 0,
        });
        app.apply(Msg::Event(Event::Status(s)), now);
        let rows = draw(&app, 160, 40, now);
        assert!(
            rows.iter()
                .any(|r| r.starts_with("● ") && r.trim_end().ends_with("fw 5.4.0 · wyoming :10300")),
            "{rows:#?}"
        );
    }

    #[test]
    fn reconnecting_shows_in_the_status_line() {
        let now = Instant::now();
        let mut app = busy_app(now);
        app.apply(
            Msg::Disconnected {
                reason: "halod unreachable at http://hailo-host:8840".into(),
                retry_in: Duration::from_secs(4),
            },
            now,
        );
        let rows = draw(&app, 80, 24, now);
        assert!(
            rows.iter()
                .any(|r| r.starts_with("● reconnecting in 4s · halod unreachable")),
            "{rows:#?}"
        );
        // Back on another server (the client switched): the header names it.
        app.apply(
            Msg::Connected {
                host: "vpn-host:8840".into(),
            },
            now,
        );
        let rows = draw(&app, 120, 40, now);
        assert!(
            rows[0].starts_with("● halo vpn-host:8840 · vpn-host RAM"),
            "{}",
            rows[0]
        );
    }
}
