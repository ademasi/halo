//! The activity block: one progress row per live request or model in
//! transition, then the newest log lines.

use halo_proto::{LogLevel, ModelState, RequestRecord, RequestState};
use ratatui::style::Style;
use ratatui::text::{Line, Span};

use super::app::{App, Focus, Item, request_label};
use crate::fmt;
use crate::progress::{self, Phase, Row};
use crate::theme::Theme;

pub(super) fn done_text(r: &RequestRecord) -> String {
    let took = r.finished_at.unwrap_or(r.started_at).saturating_sub(r.started_at) as f64 / 1000.0;
    if let Some(a) = r.audio_s {
        let mut s = fmt::duration(a as f64);
        if let Some(rtf) = r.rtf.filter(|&x| x > 0.0) {
            s += &format!(" · {:.1}× realtime", 1.0 / rtf);
        }
        return s;
    }
    if let Some(n) = r.completion_tokens {
        let mut s = format!("{n} tok");
        if let Some(v) = r.tok_per_s {
            s += &format!(" · {v:.1} tok/s");
        }
        return s;
    }
    format!("in {took:.1} s")
}

/// The progress row of one activity item.
fn activity_row(app: &App, item: &Item, selected: bool, now_ms: u64) -> Row {
    let t = &app.theme;
    let mut row = match item {
        // Its model's first request: say why it waits.
        Item::Request(r)
            if r.state == RequestState::Queued && app.model_state(&r.model) == Some(&ModelState::Loading) =>
        {
            Row::new(request_label(r), Phase::Unknown, progress::unknown("loading model", t))
        }
        Item::Request(r) => request_row(r, now_ms, t),
        Item::Model(m) => {
            let (label, phase, stats) = match m.state {
                ModelState::Downloading { progress } => {
                    let p = progress as f64;
                    let stats = progress::active(p, &["downloading".into()], None, app.download_eta(&m.id), t);
                    (m.id.clone(), Phase::Active(p), stats)
                }
                ModelState::Unloading => (m.id.clone(), Phase::Unknown, progress::unknown("unloading", t)),
                _ => (m.id.clone(), Phase::Unknown, progress::unknown("loading model", t)),
            };
            Row::new(label, phase, stats)
        }
    };
    if let Item::Request(r) = item
        && r.state == RequestState::Running
    {
        row.mark = Some(Span::styled("▶ ", t.accent2()));
    }
    if selected {
        row.mark = Some(Span::styled("❯ ", t.accent()));
        row.bold = true;
    }
    row
}

/// Transcription `45% · 12:00/1:02:05 · 3.1× realtime · 4:10`, chat
/// `?% · 112 tok · 7.8 tok/s`.
pub fn request_row(r: &RequestRecord, now_ms: u64, t: &Theme) -> Row {
    use halo_proto::ModelKind::*;
    let label = request_label(r);
    let (phase, stats) = match r.state {
        RequestState::Queued => (Phase::Queued, progress::queued(t)),
        RequestState::Done => (Phase::Done, progress::done(&done_text(r), t)),
        RequestState::Failed => (
            Phase::Failed,
            progress::failed(r.error.as_deref().unwrap_or("failed"), t),
        ),
        RequestState::Aborted => (Phase::Failed, progress::failed("aborted", t)),
        RequestState::Running => match (r.kind, r.progress, r.audio_s) {
            (Asr, Some(p), Some(total)) if total > 0.0 => {
                let (p, total) = (p as f64, total as f64);
                let pos = p * total;
                let elapsed = now_ms.saturating_sub(r.started_at) as f64 / 1000.0;
                let speed = (pos > 0.0 && elapsed > 0.5).then(|| pos / elapsed);
                let parts = [format!("{}/{}", fmt::duration(pos), fmt::duration(total))];
                let eta = speed.map(|s| (total - pos) / s);
                let speed = speed.map(|s| format!("{s:.1}× realtime"));
                (Phase::Active(p), progress::active(p, &parts, speed, eta, t))
            }
            (Asr, ..) => (Phase::Unknown, progress::unknown("transcribing", t)),
            (Llm | Vlm, ..) => {
                let stats = match r.completion_tokens {
                    Some(n) if n > 0 => {
                        let mut spans = vec![Span::styled("?%", t.accent2()), Span::raw(format!(" · {n} tok"))];
                        if let Some(s) = r.tok_per_s {
                            spans.push(Span::raw(" · "));
                            spans.push(Span::styled(format!("{s:.1} tok/s"), t.accent()));
                        }
                        Line::from(spans)
                    }
                    _ => progress::unknown("reading the prompt", t),
                };
                (Phase::Unknown, stats)
            }
            (kind, ..) => (Phase::Unknown, progress::unknown(kind.as_str(), t)),
        },
    };
    Row::new(label, phase, stats)
}

/// `Activity`, one row per job, then the newest log lines. Empty when
/// there is nothing to show; never more than `room` lines.
pub(super) fn activity_block(
    app: &App,
    items: &[Item],
    w: usize,
    h: usize,
    room: usize,
    now_ms: u64,
) -> Vec<Line<'static>> {
    let t = &app.theme;
    if (items.is_empty() && app.logs.is_empty()) || room < 2 {
        return Vec::new();
    }
    let mut max_rows = items.len().min((h / 4).max(3));
    let mut max_logs = app.logs.len().min(if h >= 30 { 5 } else { 3 });
    while 1 + max_rows + max_logs > room {
        if max_logs > 1 || (max_logs == 1 && max_rows == 0) {
            max_logs -= 1;
        } else if max_rows > 0 {
            max_rows -= 1;
        } else {
            break;
        }
    }
    let mut lines = vec![Line::from("Activity")];
    let cursor = (app.focus == Focus::Activity)
        .then(|| app.activity_cursor(items))
        .flatten();
    // Keep the selected row in view.
    let top = cursor.map_or(0, |c| (c + 1).saturating_sub(max_rows));
    let rows: Vec<Row> = items
        .iter()
        .enumerate()
        .skip(top)
        .take(max_rows)
        .map(|(i, item)| activity_row(app, item, cursor == Some(i), now_ms))
        .collect();
    lines.extend(progress::render(&rows, w, t));
    for l in app.logs.iter().take(max_logs) {
        let style = match l.level {
            LogLevel::Error => t.err(),
            LogLevel::Warn => t.warn(),
            _ => Style::new(),
        };
        lines.push(Line::from(vec![
            Span::styled(format!("  {}  ", fmt::clock(l.ts)), t.dim()),
            Span::styled(l.msg.replace('\n', " "), style),
        ]));
    }
    lines
}

#[cfg(test)]
mod tests {
    use halo_proto::{ModelKind, now_ms};

    use super::*;

    #[test]
    fn request_rows_for_every_state() {
        let t = Theme::default();
        let ms = now_ms();
        let mut r = RequestRecord::new("r", ModelKind::Asr, "whisper-small", "1.2.3.4:5");
        let stats = |r: &RequestRecord| request_row(r, ms, &t).stats.to_string();
        assert_eq!(stats(&r), "queued");
        r.state = RequestState::Running;
        assert_eq!(stats(&r), "?% · transcribing · --:--");
        r.state = RequestState::Done;
        r.audio_s = Some(60.0);
        r.rtf = Some(0.25);
        assert_eq!(stats(&r), "✓ 1:00 · 4.0× realtime");
        r.state = RequestState::Aborted;
        assert_eq!(stats(&r), "✗ aborted");
        let mut c = RequestRecord::new("c", ModelKind::Vlm, "qwen2-vl-2b", "p");
        c.state = RequestState::Running;
        assert_eq!(stats(&c), "?% · reading the prompt · --:--");
        c.state = RequestState::Done;
        c.completion_tokens = Some(40);
        c.tok_per_s = Some(8.0);
        assert_eq!(stats(&c), "✓ 40 tok · 8.0 tok/s");
        let mut v = RequestRecord::new("v", ModelKind::Detect, "yolov8n", "p");
        v.state = RequestState::Running;
        assert_eq!(stats(&v), "?% · detect · --:--");
    }
}
