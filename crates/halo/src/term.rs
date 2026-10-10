//! Terminal plumbing: the dashboard's alternate screen, synchronized frames,
//! and restoring the terminal on exit, Ctrl-C and panic.

use std::io::{self, Stdout, Write};
use std::sync::Once;
use std::sync::atomic::{AtomicBool, Ordering};

use crossterm::terminal::{self, BeginSynchronizedUpdate, EndSynchronizedUpdate};
use crossterm::{cursor, execute, queue};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::text::Line;
use ratatui::widgets::Paragraph;

/// The dashboard's alternate screen is up (one-shot commands only draw
/// rows on stderr, and their stdout may be a pipe).
static SCREEN: AtomicBool = AtomicBool::new(false);

/// Put the terminal back as we found it. Safe to call more than once.
pub fn restore() {
    if SCREEN.swap(false, Ordering::SeqCst) {
        let _ = terminal::disable_raw_mode();
        let _ = execute!(
            io::stdout(),
            EndSynchronizedUpdate,
            terminal::LeaveAlternateScreen,
            cursor::Show
        );
    }
    let _ = execute!(io::stderr(), EndSynchronizedUpdate, cursor::Show);
}

/// A panic restores the terminal and prints one line instead of a trace.
/// With the dashboard up the process then exits: a panicking background
/// task would otherwise leave it drawing over a cooked terminal.
pub fn install_panic_hook() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        std::panic::set_hook(Box::new(|info| {
            let dashboard = SCREEN.load(Ordering::SeqCst);
            restore();
            let payload = info.payload();
            let msg = payload
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "panic".into());
            let at = info
                .location()
                .map(|l| format!(" ({}:{})", l.file(), l.line()))
                .unwrap_or_default();
            eprintln!("✗ halo crashed: {msg}{at}");
            if dashboard {
                std::process::exit(101);
            }
        }));
    });
}

/// Draw `lines` over the whole area, inside a synchronized update (DEC mode
/// 2026) so the terminal never paints a half-drawn frame.
pub fn draw_lines<W: Write>(term: &mut Terminal<CrosstermBackend<W>>, lines: Vec<Line<'static>>) -> io::Result<()> {
    queue!(term.backend_mut(), BeginSynchronizedUpdate)?;
    term.draw(|f| f.render_widget(Paragraph::new(lines), f.area()))?;
    execute!(term.backend_mut(), EndSynchronizedUpdate)
}

/// The dashboard's alternate screen in raw mode; dropping it restores the
/// terminal.
pub struct Screen {
    term: Terminal<CrosstermBackend<Stdout>>,
}

impl Screen {
    pub fn enter() -> io::Result<Self> {
        install_panic_hook();
        terminal::enable_raw_mode()?;
        SCREEN.store(true, Ordering::SeqCst);
        // Cleared directly: ratatui's clear() would query the cursor position.
        let clear = terminal::Clear(terminal::ClearType::All);
        let entered = execute!(io::stdout(), terminal::EnterAlternateScreen, cursor::Hide, clear)
            .and_then(|_| Terminal::new(CrosstermBackend::new(io::stdout())));
        match entered {
            Ok(term) => Ok(Self { term }),
            Err(e) => {
                restore();
                Err(e)
            }
        }
    }

    pub fn size(&self) -> io::Result<(u16, u16)> {
        let s = self.term.size()?;
        Ok((s.width, s.height))
    }

    pub fn draw(&mut self, lines: Vec<Line<'static>>) -> io::Result<()> {
        draw_lines(&mut self.term, lines)
    }
}

impl Drop for Screen {
    fn drop(&mut self) {
        restore();
    }
}
