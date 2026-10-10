//! Logging: plain lines on stdout (journald adds timestamps under systemd) and
//! INFO+ lines from halo crates mirrored onto the event bus as `log` events.

use std::fmt::Write as _;
use std::io::IsTerminal;

use halo_proto::{Event, LogLevel, LogLine, now_ms};
use tokio::sync::broadcast;
use tracing::field::{Field, Visit};
use tracing::{Level, Subscriber};
use tracing_subscriber::layer::{Context, Layer};
use tracing_subscriber::prelude::*;
use tracing_subscriber::{EnvFilter, fmt};

/// Install the global subscriber. `RUST_LOG` overrides the default `info`.
pub fn init(events: broadcast::Sender<Event>) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let journald = std::env::var_os("JOURNAL_STREAM").is_some();
    let ansi = !journald && std::io::stdout().is_terminal();
    let timed = (!journald).then(|| fmt::layer().with_target(false).with_ansi(ansi));
    let untimed = journald.then(|| fmt::layer().with_target(false).with_ansi(false).without_time());
    tracing_subscriber::registry()
        .with(filter)
        .with(timed)
        .with(untimed)
        .with(EventLayer { events })
        .init();
}

pub struct EventLayer {
    events: broadcast::Sender<Event>,
}

impl<S: Subscriber> Layer<S> for EventLayer {
    fn on_event(&self, event: &tracing::Event<'_>, _ctx: Context<'_, S>) {
        let meta = event.metadata();
        let level = match *meta.level() {
            Level::ERROR => LogLevel::Error,
            Level::WARN => LogLevel::Warn,
            Level::INFO => LogLevel::Info,
            _ => return,
        };
        if !meta.target().starts_with("halo") || self.events.receiver_count() == 0 {
            return;
        }
        let mut msg = Message(String::new());
        event.record(&mut msg);
        let _ = self.events.send(Event::Log(LogLine {
            ts: now_ms(),
            level,
            msg: msg.0,
        }));
    }
}

struct Message(String);

impl Visit for Message {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        let sep = if self.0.is_empty() { "" } else { " " };
        if field.name() == "message" {
            let _ = write!(self.0, "{sep}{value:?}");
        } else {
            let _ = write!(self.0, "{sep}{}={value:?}", field.name());
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        let sep = if self.0.is_empty() { "" } else { " " };
        if field.name() == "message" {
            let _ = write!(self.0, "{sep}{value}");
        } else {
            let _ = write!(self.0, "{sep}{}={value}", field.name());
        }
    }
}
