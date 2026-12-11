//! The details views that replace the model list on Enter: one model, or
//! one request. Built from memory only, so opening them is never costly.

use halo_proto::{ModelState, RequestRecord, RequestState};
use ratatui::style::Style;
use ratatui::text::{Line, Span};

use super::activity::done_text;
use super::app::{App, request_label};
use super::render::state_cell;
use crate::fmt;
use crate::text::{self, span};
use crate::theme::Theme;

/// Key/value lines of a details view.
fn field(key: &str, value: impl Into<Line<'static>>, t: &Theme) -> Line<'static> {
    let mut spans = vec![Span::raw("   "), span(key, 11, false, t.dim())];
    spans.extend(value.into().spans);
    Line::from(spans)
}

pub(super) fn model_details(app: &App, id: &str, w: usize, rows: usize, now_ms: u64) -> Vec<Line<'static>> {
    let t = &app.theme;
    let Some(m) = app.models().iter().find(|m| m.id == id) else {
        return pad_to(
            vec![Line::from(Span::styled(format!("{id}: not in the catalog"), t.warn()))],
            rows,
        );
    };
    let (state, style) = state_cell(&m.state, t);
    let mut lines = vec![
        Line::from(vec![
            Span::styled(m.id.clone(), t.bold()),
            Span::styled(format!("  {}", m.kind), t.dim()),
        ]),
        field("state", Line::from(Span::styled(state, style)), t),
    ];
    if let ModelState::Error { msg } = &m.state {
        for (i, part) in text::wrap(msg, w.saturating_sub(15)).into_iter().enumerate() {
            let key = if i == 0 { "error" } else { "" };
            lines.push(field(key, Line::from(Span::styled(part, t.err())), t));
        }
    }
    if m.pinned {
        lines.push(field("pinned", "yes, loaded at start", t));
    }
    if !m.aliases.is_empty() {
        lines.push(field("aliases", m.aliases.join(", "), t));
    }
    if m.device_mb > 0 {
        lines.push(field("Hailo", format!("~{} (estimate)", fmt::mb(m.device_mb)), t));
    }
    if m.network_groups > 0 {
        let s = if m.network_groups == 1 { "" } else { "s" };
        lines.push(field("on device", format!("{} network group{s}", m.network_groups), t));
    }
    if m.host_mb > 0 {
        let peak = format!("~{} of host RAM while loading (RAM guard)", fmt::mb(m.host_mb));
        lines.push(field("load peak", peak, t));
    }
    if let Some(c) = m.context_length {
        lines.push(field("context", format!("{c} tokens"), t));
    }
    if let Some(ts) = m.loaded_since {
        lines.push(field(
            "loaded",
            format!("{} · {}", fmt::datetime(ts), fmt::ago(now_ms, ts)),
            t,
        ));
    }
    if let Some(ts) = m.last_used {
        lines.push(field("last used", fmt::ago(now_ms, ts), t));
    }
    lines.push(field("queue", format!("{} waiting", m.queue_len), t));
    if let Some(r) = m.tok_per_s {
        lines.push(field("speed", format!("{r:.1} tok/s"), t));
    }
    let recent: Vec<&RequestRecord> = app
        .status
        .iter()
        .flat_map(|s| s.active.iter().chain(&s.recent))
        .filter(|r| r.model == m.id)
        .collect();
    if !recent.is_empty() && lines.len() + 2 <= rows {
        lines.push(Line::from(""));
        lines.push(Line::from(format!("Requests ({})", recent.len())));
        for r in recent.iter().take(rows.saturating_sub(lines.len())) {
            let (summary, style) = request_summary(r, now_ms, t);
            lines.push(Line::from(vec![
                Span::styled(format!("   {}  ", fmt::clock(r.started_at)), t.dim()),
                Span::raw(format!("{} · ", request_label(r))),
                Span::styled(summary, style),
            ]));
        }
    }
    pad_to(lines, rows)
}

pub(super) fn request_details(app: &App, id: &str, w: usize, rows: usize, now_ms: u64) -> Vec<Line<'static>> {
    let t = &app.theme;
    let Some(r) = app.request_by_id(id) else {
        let gone = Line::from(Span::styled(format!("{id}: no longer on the server"), t.warn()));
        return pad_to(vec![gone], rows);
    };
    let (summary, style) = request_summary(r, now_ms, t);
    let mut lines = vec![
        Line::from(vec![
            Span::styled(request_label(r), t.bold()),
            Span::styled(format!("  {}", r.id), t.dim()),
        ]),
        field("state", Line::from(Span::styled(summary, style)), t),
        field("model", format!("{} ({})", r.model, r.kind), t),
        field("peer", r.peer.clone(), t),
        field(
            "started",
            format!("{} · {}", fmt::datetime(r.started_at), fmt::ago(now_ms, r.started_at)),
            t,
        ),
    ];
    if let Some(end) = r.finished_at {
        let took = end.saturating_sub(r.started_at) as f64 / 1000.0;
        lines.push(field("finished", format!("after {}", fmt::duration(took)), t));
    }
    if let Some(a) = r.audio_s {
        lines.push(field("audio", fmt::duration(a as f64), t));
    }
    if let Some(rtf) = r.rtf.filter(|&x| x > 0.0) {
        lines.push(field("speed", format!("{:.1}× realtime", 1.0 / rtf), t));
    }
    if r.prompt_tokens.is_some() || r.completion_tokens.is_some() {
        let tokens = format!(
            "{} prompt · {} completion",
            r.prompt_tokens.unwrap_or(0),
            r.completion_tokens.unwrap_or(0)
        );
        lines.push(field("tokens", tokens, t));
    }
    if let Some(s) = r.tok_per_s {
        lines.push(field("speed", format!("{s:.1} tok/s"), t));
    }
    if let Some(e) = &r.error {
        for (i, part) in text::wrap(e, w.saturating_sub(15)).into_iter().enumerate() {
            let key = if i == 0 { "error" } else { "" };
            lines.push(field(key, Line::from(Span::styled(part, t.err())), t));
        }
    }
    pad_to(lines, rows)
}

fn pad_to(mut lines: Vec<Line<'static>>, rows: usize) -> Vec<Line<'static>> {
    lines.truncate(rows);
    while lines.len() < rows {
        lines.push(Line::from(""));
    }
    lines
}

/// One-phrase outcome of a request, for details and history.
fn request_summary(r: &RequestRecord, now_ms: u64, t: &Theme) -> (String, Style) {
    match r.state {
        RequestState::Queued => ("queued".into(), t.dim()),
        RequestState::Running => {
            let p = r.progress.map(|p| format!(" {}", fmt::percent(p as f64)));
            let since = fmt::duration(now_ms.saturating_sub(r.started_at) as f64 / 1000.0);
            (format!("running{} · {since}", p.unwrap_or_default()), t.accent2())
        }
        RequestState::Done => (format!("✓ {}", done_text(r)), t.ok()),
        RequestState::Failed => (format!("✗ {}", r.error.as_deref().unwrap_or("failed")), t.err()),
        RequestState::Aborted => ("✗ aborted".into(), t.err()),
    }
}
