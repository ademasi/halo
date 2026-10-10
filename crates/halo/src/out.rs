//! Output of one-shot commands: results on stdout, notes (`✓`/`✗` lines) on
//! stderr, and live progress rows redrawn in place at the bottom of the
//! terminal while results and notes scroll above them. Without a terminal
//! (pipes, `-q`, tests) there are no rows and every line is plain.

use std::io::{self, IsTerminal, Stderr, Stdout, Write};

use crossterm::style::{ContentStyle, StyledContent};
use crossterm::terminal::{BeginSynchronizedUpdate, Clear, ClearType, EndSynchronizedUpdate};
use crossterm::{cursor, queue};
use ratatui::backend::IntoCrossterm;
use ratatui::style::Style;
use ratatui::text::{Line, Span};

use crate::progress::{self, Row};
use crate::term;
use crate::text;
use crate::theme::Theme;

pub struct Out<O: Write, E: Write> {
    pub out: O,
    pub err: E,
    pub theme: Theme,
    pub json: bool,
    pub quiet: bool,
    color: bool,
    /// stderr is a terminal and not `-q`: rows and the waiting line may be
    /// drawn there.
    interactive: bool,
    /// stdout is that same terminal, so results go above the rows.
    out_is_screen: bool,
    /// Rows are live at the bottom of the terminal.
    live: bool,
    /// The rows as last drawn, repainted after each line printed above.
    rows: Vec<Line<'static>>,
    /// Terminal lines the rows occupy; the cursor sits just below them.
    drawn: u16,
    waiting: bool,
}

impl Out<Stdout, Stderr> {
    pub fn terminal(theme: Theme, json: bool, quiet: bool) -> Self {
        let tty = io::stderr().is_terminal();
        let mut out = Out::new(io::stdout(), io::stderr(), theme, json);
        out.quiet = quiet;
        out.color = tty && std::env::var_os("NO_COLOR").is_none();
        out.interactive = tty && !quiet;
        out.out_is_screen = io::stdout().is_terminal();
        out
    }
}

impl Out<Vec<u8>, Vec<u8>> {
    /// Plain output into two buffers, for tests.
    pub fn capture(json: bool) -> Self {
        Out::new(Vec::new(), Vec::new(), Theme::default(), json)
    }

    pub fn stdout_text(&self) -> String {
        String::from_utf8_lossy(&self.out).into_owned()
    }

    pub fn stderr_text(&self) -> String {
        String::from_utf8_lossy(&self.err).into_owned()
    }
}

impl<O: Write, E: Write> Out<O, E> {
    fn new(out: O, err: E, theme: Theme, json: bool) -> Self {
        Self {
            out,
            err,
            theme,
            json,
            quiet: false,
            color: false,
            interactive: false,
            out_is_screen: false,
            live: false,
            rows: Vec::new(),
            drawn: 0,
            waiting: false,
        }
    }

    /// Rows can be drawn (stderr is a terminal and not `-q`).
    pub fn is_interactive(&self) -> bool {
        self.interactive
    }

    /// The terminal's width when stdout is the terminal (not a pipe).
    pub fn stdout_width(&self) -> Option<usize> {
        self.out_is_screen.then(|| self.size().0)
    }

    fn size(&self) -> (usize, usize) {
        crossterm::terminal::size().map_or((80, 24), |(w, h)| (w as usize, h as usize))
    }

    /// A result line on stdout (above the rows when stdout is the screen).
    pub fn result(&mut self, line: &str) {
        if self.live && self.out_is_screen {
            self.above(Line::from(line.to_owned()));
            return;
        }
        let _ = writeln!(self.out, "{line}");
        let _ = self.out.flush();
    }

    /// Raw result text, no newline (streamed chat replies).
    pub fn result_raw(&mut self, text: &str) {
        self.waiting(None);
        let _ = write!(self.out, "{text}");
        let _ = self.out.flush();
    }

    /// A diagnostic line on stderr; `-q` silences it unless `always`.
    pub fn note(&mut self, line: Line<'static>, always: bool) {
        if self.quiet && !always {
            return;
        }
        if self.live {
            self.above(line);
            return;
        }
        self.waiting(None);
        let text = self.ansi(&line);
        let _ = writeln!(self.err, "{text}");
        let _ = self.err.flush();
    }

    /// One dim, transient line on stderr (`None` clears it), e.g. while
    /// waiting for the first token.
    pub fn waiting(&mut self, text: Option<&str>) {
        if !self.interactive || self.live {
            return;
        }
        if self.waiting {
            let _ = write!(self.err, "\r\x1b[2K");
        }
        self.waiting = text.is_some();
        if let Some(t) = text {
            let t = text::truncate(t, self.size().0.saturating_sub(1));
            let line = self.ansi(&Line::from(Span::styled(t, self.theme.dim())));
            let _ = write!(self.err, "{line}");
        }
        let _ = self.err.flush();
    }

    /// From now on, rows drawn with [`Out::draw_rows`] stay at the bottom.
    pub fn start_rows(&mut self) {
        if !self.interactive || self.live {
            return;
        }
        self.waiting(None);
        term::install_panic_hook();
        self.live = true;
        let _ = queue!(self.err, cursor::Hide);
    }

    pub fn draw_rows(&mut self, rows: &[Row]) {
        if !self.live {
            return;
        }
        let (w, h) = self.size();
        let lines = progress::render(rows, w, &self.theme);
        self.rows = window(lines, rows, h.saturating_sub(2).max(1));
        self.paint(None);
    }

    /// Final frame; the rows stay on screen above the cursor.
    pub fn end_rows(&mut self, rows: &[Row]) {
        self.draw_rows(rows);
        if self.live {
            self.live = false;
            self.rows.clear();
            self.drawn = 0;
            let _ = queue!(self.err, cursor::Show);
            let _ = self.err.flush();
        }
    }

    /// Print a line above the rows.
    fn above(&mut self, line: Line<'static>) {
        self.paint(Some(line));
    }

    /// Erase the rows, print `line` if any, draw the rows again; one
    /// synchronized update.
    fn paint(&mut self, line: Option<Line<'static>>) {
        let mut buf = Vec::new();
        let _ = queue!(buf, BeginSynchronizedUpdate);
        if self.drawn > 0 {
            let _ = queue!(buf, cursor::MoveToPreviousLine(self.drawn));
        }
        let _ = queue!(buf, cursor::MoveToColumn(0), Clear(ClearType::FromCursorDown));
        if let Some(line) = line {
            let _ = write!(buf, "{}\r\n", self.ansi(&line));
        }
        for row in &self.rows {
            let _ = write!(buf, "{}\r\n", self.ansi(row));
        }
        self.drawn = self.rows.len() as u16;
        let _ = queue!(buf, EndSynchronizedUpdate);
        let _ = self.err.write_all(&buf);
        let _ = self.err.flush();
    }

    /// The line with its colors as escape codes (plain without color).
    fn ansi(&self, line: &Line) -> String {
        line.spans
            .iter()
            .map(|s| {
                let style: ContentStyle = line.style.patch(s.style).into_crossterm();
                if self.color && style != ContentStyle::default() {
                    StyledContent::new(style, s.content.as_ref()).to_string()
                } else {
                    s.content.to_string()
                }
            })
            .collect()
    }

    fn styled(&mut self, text: String, style: Style, always: bool) {
        self.note(Line::from(Span::styled(text, style)), always);
    }

    /// `● halo → <target>`.
    pub fn startup(&mut self, target: &str) {
        let line = Line::from(vec![
            Span::styled("●", self.theme.accent()),
            Span::raw(format!(" halo → {target}")),
        ]);
        self.note(line, false);
    }

    pub fn ok(&mut self, text: &str) {
        self.styled(format!("✓ {text}"), self.theme.ok(), false);
    }

    pub fn fail(&mut self, text: &str) {
        self.styled(format!("✗ {text}"), self.theme.err(), true);
    }

    pub fn warn(&mut self, text: &str) {
        self.styled(text.to_owned(), self.theme.warn(), true);
    }

    pub fn dim(&mut self, text: &str) {
        self.styled(text.to_owned(), self.theme.dim(), false);
    }
}

impl<O: Write, E: Write> Drop for Out<O, E> {
    fn drop(&mut self) {
        self.waiting(None);
        if self.live {
            let _ = queue!(self.err, cursor::Show);
            let _ = self.err.flush();
        }
    }
}

/// When there are more rows than room, keep the first unfinished one in
/// view (with what precedes it, as far as it fits).
fn window(lines: Vec<Line<'static>>, rows: &[Row], height: usize) -> Vec<Line<'static>> {
    if lines.len() <= height {
        return lines;
    }
    let busy = rows
        .iter()
        .position(|r| !matches!(r.phase, progress::Phase::Done | progress::Phase::Failed))
        .unwrap_or(rows.len() - 1);
    let start = (busy + 1).saturating_sub(height).min(lines.len() - height);
    lines.into_iter().skip(start).take(height).collect()
}

/// An error already reported to the user line by line; `main` exits 1
/// without printing it again.
#[derive(Debug)]
pub struct Reported;

impl std::fmt::Display for Reported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("failed (reported above)")
    }
}

impl std::error::Error for Reported {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::Phase;

    #[test]
    fn capture_is_plain() {
        let mut out = Out::capture(false);
        out.startup("http://h:1");
        out.result("[00:00:00] hi");
        out.fail("failed: a.wav · http 500");
        out.ok("done");
        assert_eq!(out.stdout_text(), "[00:00:00] hi\n");
        assert_eq!(
            out.stderr_text(),
            "● halo → http://h:1\n✗ failed: a.wav · http 500\n✓ done\n"
        );
        out.quiet = true;
        out.ok("hidden");
        out.fail("shown");
        assert!(out.stderr_text().ends_with("✓ done\n✗ shown\n"));
    }

    #[test]
    fn live_rows_repaint_in_place_with_lines_above() {
        let mut out = Out::capture(false);
        out.interactive = true;
        out.out_is_screen = true;
        out.color = true;
        out.start_rows();
        let t = Theme::default();
        let rows = [Row::new("a.wav", Phase::Queued, progress::queued(&t))];
        out.draw_rows(&rows);
        out.result("[00:00:00] hello");
        out.fail("failed: b.wav");
        out.end_rows(&rows);
        let err = out.stderr_text();
        assert!(out.stdout_text().is_empty(), "results go above the rows");
        // Each repaint goes back over the one row drawn before it.
        assert_eq!(err.matches("\x1b[1F").count(), 3, "{err:?}");
        assert!(err.contains("[00:00:00] hello\r\n"));
        assert!(err.contains("\x1b[38;5;1m✗ failed: b.wav\x1b[39m\r\n"), "{err:?}");
        assert_eq!(err.matches("\x1b[?2026h").count(), 4);
        assert!(err.ends_with("\x1b[?25h"), "cursor shown again: {err:?}");
    }

    #[test]
    fn window_follows_the_first_unfinished_row() {
        let t = Theme::default();
        let row = |phase| Row::new("f", phase, progress::queued(&t));
        let rows: Vec<Row> = (0..10)
            .map(|i| row(if i < 6 { Phase::Done } else { Phase::Queued }))
            .collect();
        let lines: Vec<Line> = (0..10).map(|i| Line::from(i.to_string())).collect();
        let shown: Vec<String> = window(lines, &rows, 3).iter().map(|l| l.to_string()).collect();
        assert_eq!(shown, ["4", "5", "6"]);
    }
}
