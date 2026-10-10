//! Progress rows (README, "TUI design rules"): `mark label | bar | stats`,
//! packed left. A bar only fills with real progress; until there is a total
//! it stays an empty track and the stats say what is happening.

use ratatui::style::Style;
use ratatui::text::{Line, Span};

use crate::fmt;
use crate::text;
use crate::theme::Theme;

#[derive(Debug, Clone, PartialEq)]
pub enum Phase {
    Queued,
    /// Running with a known fraction in 0..=1.
    Active(f64),
    /// Running, total unknown.
    Unknown,
    Done,
    Failed,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    /// Two-cell mark before the label: `▶ `, `❯ ` or nothing.
    pub mark: Option<Span<'static>>,
    pub label: String,
    pub bold: bool,
    pub phase: Phase,
    pub stats: Line<'static>,
}

impl Row {
    pub fn new(label: impl Into<String>, phase: Phase, stats: Line<'static>) -> Self {
        Self {
            mark: None,
            label: label.into(),
            bold: false,
            phase,
            stats,
        }
    }
}

/// `clamp(width / 4, 10, 40)`.
pub fn bar_width(width: usize) -> usize {
    (width / 4).clamp(10, 40)
}

/// Labels never get squeezed below this many cells by long stats.
const MIN_LABEL: usize = 12;

/// Render one block of rows to lines of at most `width` cells.
pub fn render(rows: &[Row], width: usize, t: &Theme) -> Vec<Line<'static>> {
    let bar_w = bar_width(width);
    let longest_label = rows.iter().map(|r| text::width(&r.label)).max().unwrap_or(0);
    // Room is kept for the stats of unfinished rows; a long failure reason
    // is cut instead of squeezing every label.
    let finished = |r: &&Row| matches!(r.phase, Phase::Done | Phase::Failed);
    let live_stats = rows.iter().filter(|r| !finished(r)).map(|r| r.stats.width()).max();
    let any_stats = rows.iter().map(|r| r.stats.width()).max();
    let longest_stats = live_stats.or(any_stats).unwrap_or(0);
    let room = width.saturating_sub(2 + bar_w + longest_stats + 2);
    let label_w = longest_label.min(room.max(MIN_LABEL)).max(1);
    rows.iter()
        .map(|r| {
            let label_style = if r.bold { t.bold() } else { Style::new() };
            let mut spans = vec![
                r.mark.clone().unwrap_or_else(|| Span::raw("  ")),
                text::span(&r.label, label_w, false, label_style),
                Span::raw(" "),
            ];
            spans.extend(bar(&r.phase, bar_w, t));
            spans.push(Span::raw(" "));
            spans.extend(r.stats.spans.iter().cloned());
            text::fit(Line::from(spans), width)
        })
        .collect()
}

/// rich's `ProgressBar`: `━` fill, `╸` half step, `╺` where the track starts.
pub fn bar(phase: &Phase, width: usize, t: &Theme) -> Vec<Span<'static>> {
    let (fraction, fill) = match phase {
        Phase::Queued | Phase::Unknown => (0.0, t.accent()),
        Phase::Active(f) => (f.clamp(0.0, 1.0), t.accent()),
        Phase::Done => (1.0, t.ok()),
        Phase::Failed => (1.0, t.err()),
    };
    let halves = (width as f64 * 2.0 * fraction) as usize;
    let (full, half) = (halves / 2, halves % 2);
    let mut spans = Vec::new();
    if full > 0 {
        spans.push(Span::styled("━".repeat(full), fill));
    }
    if half > 0 {
        spans.push(Span::styled("╸", fill));
    }
    let mut rest = width - full - half;
    if rest > 0 && half == 0 && full > 0 {
        spans.push(Span::styled("╺", t.track()));
        rest -= 1;
    }
    if rest > 0 {
        spans.push(Span::styled("━".repeat(rest), t.track()));
    }
    spans
}

/// Stats of a queued job: `queued`, dim.
pub fn queued(t: &Theme) -> Line<'static> {
    Line::from(Span::styled("queued", t.dim()))
}

/// Stats of a running job without a total: `?% · <doing> · --:--`.
pub fn unknown(doing: &str, t: &Theme) -> Line<'static> {
    Line::from(vec![
        Span::styled("?%", t.accent2()),
        Span::raw(format!(" · {doing} · --:--")),
    ])
}

/// Stats of a running job with a total: `45% · <parts> · <speed> · <eta>`.
/// `speed` is drawn in the accent, the rest in the default foreground.
pub fn active(fraction: f64, parts: &[String], speed: Option<String>, eta: Option<f64>, t: &Theme) -> Line<'static> {
    let mut spans = vec![Span::styled(fmt::percent(fraction), t.accent2())];
    for p in parts {
        spans.push(Span::raw(format!(" · {p}")));
    }
    if let Some(s) = speed {
        spans.push(Span::raw(" · "));
        spans.push(Span::styled(s, t.accent()));
    }
    spans.push(Span::raw(format!(" · {}", fmt::eta(eta))));
    Line::from(spans)
}

/// `✓ <what>` in the ok color.
pub fn done(what: &str, t: &Theme) -> Line<'static> {
    Line::from(Span::styled(format!("✓ {what}"), t.ok()))
}

/// `✗ <reason>` in the err color.
pub fn failed(reason: &str, t: &Theme) -> Line<'static> {
    Line::from(Span::styled(format!("✗ {reason}"), t.err()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(spans: &[Span]) -> String {
        spans.iter().map(|s| s.content.as_ref()).collect()
    }

    #[test]
    fn bars() {
        let t = Theme::default();
        assert_eq!(plain(&bar(&Phase::Queued, 10, &t)), "━━━━━━━━━━");
        assert_eq!(plain(&bar(&Phase::Active(0.5), 10, &t)), "━━━━━╺━━━━");
        assert_eq!(plain(&bar(&Phase::Active(0.55), 10, &t)), "━━━━━╸━━━━");
        assert_eq!(plain(&bar(&Phase::Done, 10, &t)), "━━━━━━━━━━");
        // Queued and unknown are a bare track, never accent or blue.
        for phase in [Phase::Queued, Phase::Unknown] {
            assert!(bar(&phase, 10, &t).iter().all(|s| s.style == t.track()));
        }
        let half = bar(&Phase::Active(0.5), 10, &t);
        assert_eq!(half[0].style, t.accent());
        assert_eq!(half[1].style, t.track());
        assert!(bar(&Phase::Done, 10, &t).iter().all(|s| s.style == t.ok()));
        assert!(bar(&Phase::Failed, 10, &t).iter().all(|s| s.style == t.err()));
        assert_eq!(bar_width(60), 15);
        assert_eq!(bar_width(20), 10);
        assert_eq!(bar_width(200), 40);
    }

    #[test]
    fn every_state_renders_packed_left() {
        let t = Theme::default();
        let rows = vec![
            Row::new("meeting.ogg", Phase::Queued, queued(&t)),
            Row::new(
                "meeting-2026-10-10.ogg",
                Phase::Active(0.45),
                active(
                    0.45,
                    &["12:00/1:02:05".into()],
                    Some("3.1× realtime".into()),
                    Some(250.0),
                    &t,
                ),
            ),
            Row::new("qwen2.5-1.5b", Phase::Unknown, unknown("loading model", &t)),
            Row::new("a.wav", Phase::Done, done("1:02:05 · 3.1× realtime", &t)),
            Row::new("b.wav", Phase::Failed, failed("http 500", &t)),
        ];
        let lines: Vec<String> = render(&rows, 100, &t).iter().map(|l| l.to_string()).collect();
        let label_w = "meeting-2026-10-10.ogg".len();
        // The bar starts right after the longest label.
        for l in &lines {
            assert_eq!(l.chars().nth(2 + label_w + 1), Some('━'), "{l}");
        }
        assert!(lines[0].ends_with(" queued"));
        assert!(lines[1].ends_with(" 45% · 12:00/1:02:05 · 3.1× realtime · 4:10"));
        assert!(lines[2].ends_with(" ?% · loading model · --:--"));
        assert!(lines[3].ends_with(" ✓ 1:02:05 · 3.1× realtime"));
        assert!(lines[4].ends_with(" ✗ http 500"));
    }

    #[test]
    fn narrow_terminals_cut_stats_not_layout() {
        let t = Theme::default();
        let row = Row::new(
            "a-very-long-file-name-that-goes-on.ogg",
            Phase::Active(0.2),
            active(0.2, &["1.0 MB/9.0 MB".into()], Some("1.2 MB/s".into()), None, &t),
        );
        for width in [30, 60, 80] {
            for l in render(std::slice::from_ref(&row), width, &t) {
                assert!(l.width() <= width, "{width}: {l}");
            }
        }
    }
}
