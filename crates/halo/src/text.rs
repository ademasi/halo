//! Width-aware text helpers: nothing drawn may be wider than the terminal.

use ratatui::style::Style;
use ratatui::text::{Line, Span};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

pub fn width(s: &str) -> usize {
    s.width()
}

/// At most `max` cells, ending with `…` when cut.
pub fn truncate(s: &str, max: usize) -> String {
    if s.width() <= max {
        return s.to_owned();
    }
    cut(s, max)
}

/// The first `max - 1` cells of `s` followed by `…`, even if `s` fits.
fn cut(s: &str, max: usize) -> String {
    if max == 0 {
        return String::new();
    }
    let mut out = String::new();
    let mut w = 0;
    for c in s.chars() {
        let cw = c.width().unwrap_or(0);
        if w + cw > max - 1 {
            break;
        }
        out.push(c);
        w += cw;
    }
    out.push('…');
    out
}

/// Exactly `w` cells: truncated, then padded on the right (or the left when
/// `right_align`).
pub fn cell(s: &str, w: usize, right_align: bool) -> String {
    let t = truncate(s, w);
    let pad = " ".repeat(w - t.width());
    if right_align { pad + &t } else { t + &pad }
}

pub fn span(s: &str, w: usize, right_align: bool, style: Style) -> Span<'static> {
    Span::styled(cell(s, w, right_align), style)
}

/// Cut a styled line to `max` cells, the last visible span ending with `…`.
pub fn fit(line: Line<'static>, max: usize) -> Line<'static> {
    if line.width() <= max {
        return line;
    }
    let style = line.style;
    let mut spans = Vec::new();
    let mut left = max;
    for s in line.spans {
        let w = s.content.width();
        if w < left {
            left -= w;
            spans.push(s);
        } else {
            spans.push(Span::styled(cut(&s.content, left), s.style));
            break;
        }
    }
    Line::from(spans).style(style)
}

/// Pad a line with spaces to exactly `w` cells (after [`fit`]).
pub fn pad(line: Line<'static>, w: usize) -> Line<'static> {
    let mut line = fit(line, w);
    let missing = w.saturating_sub(line.width());
    if missing > 0 {
        line.spans.push(Span::raw(" ".repeat(missing)));
    }
    line
}

/// Greedy word wrap into lines of at most `w` cells; words longer than a
/// line are cut.
pub fn wrap(s: &str, w: usize) -> Vec<String> {
    let w = w.max(1);
    let mut lines = Vec::new();
    let mut cur = String::new();
    for word in s.split_whitespace() {
        let word = truncate(word, w);
        let need = if cur.is_empty() {
            word.width()
        } else {
            cur.width() + 1 + word.width()
        };
        if need > w && !cur.is_empty() {
            lines.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(&word);
    }
    if !cur.is_empty() || lines.is_empty() {
        lines.push(cur);
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncation_and_cells() {
        assert_eq!(truncate("whisper-small", 20), "whisper-small");
        assert_eq!(truncate("whisper-small", 8), "whisper…");
        assert_eq!(truncate("abc", 0), "");
        assert_eq!(truncate("日本語", 4), "日…");
        assert_eq!(cell("ab", 4, false), "ab  ");
        assert_eq!(cell("450 MB", 8, true), "  450 MB");
    }

    #[test]
    fn fit_cuts_styled_lines() {
        let line = Line::from(vec![Span::raw("● halo "), Span::raw("hailo-host:8840 · HAILO10H")]);
        let cut = fit(line, 12);
        assert_eq!(cut.width(), 12);
        assert_eq!(cut.to_string(), "● halo hail…");
        assert_eq!(pad(Line::from("ab"), 5).to_string(), "ab   ");
    }

    #[test]
    fn wraps_at_words() {
        assert_eq!(wrap("one two three four", 9), ["one two", "three", "four"]);
        assert_eq!(wrap("abcdefghijkl", 5), ["abcd…"]);
        assert_eq!(wrap("", 5), [""]);
    }
}
