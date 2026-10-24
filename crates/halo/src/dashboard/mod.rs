//! `halo` without a command: the live dashboard. One status snapshot, then
//! `/halo/events` (reconnecting with backoff); the screen is redrawn every
//! 100 ms from memory, all I/O runs in tasks.

mod activity;
mod app;
mod details;
mod render;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crossterm::event::{Event as TermEvent, EventStream, KeyEventKind};
use futures::StreamExt;
use halo_proto::now_ms;
use tokio::sync::mpsc;

pub use activity::request_row;
pub use app::{App, Cmd, Conn, Focus, Item, Key, Msg, Tone, View, parse_key, request_label};
pub use render::render;

use crate::api::Client;
use crate::term::Screen;
use crate::theme::Theme;

const FRAME: Duration = Duration::from_millis(100);
/// The server sends a status event every second; silence means trouble.
const EVENT_SILENCE: Duration = Duration::from_secs(30);
const MAX_BACKOFF: Duration = Duration::from_secs(10);
const RESTART_RETRY: Duration = Duration::from_millis(500);

/// Run until `q`/Ctrl-C. Returns one line about unfinished work, if any.
pub async fn run(client: Client, theme: Theme) -> anyhow::Result<Option<String>> {
    let mut app = App::new(client.host(), theme);
    let mut screen = Screen::enter()?;
    let (tx, mut rx) = mpsc::unbounded_channel();
    let pending = Arc::new(AtomicUsize::new(0));
    spawn(&client, &tx, &pending, Cmd::Refresh);
    tokio::spawn(events(client.clone(), tx.clone()));

    let mut keys = EventStream::new();
    let mut frame = tokio::time::interval(FRAME);
    frame.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    let mut hangup = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup())?;
    while !app.quit {
        tokio::select! {
            _ = frame.tick() => {
                let (w, h) = screen.size()?;
                screen.draw(render(&app, w, h, Instant::now(), now_ms()))?;
            }
            Some(msg) = rx.recv() => app.apply(msg, Instant::now()),
            ev = keys.next() => match ev {
                Some(Ok(TermEvent::Key(k))) if k.kind != KeyEventKind::Release => {
                    if let Some(cmd) = parse_key(&k).and_then(|key| app.key(key, Instant::now())) {
                        spawn(&client, &tx, &pending, cmd);
                    }
                }
                Some(Ok(_)) => {}
                Some(Err(e)) => return Err(e.into()),
                None => break,
            },
            _ = term.recv() => break,
            _ = hangup.recv() => break,
        }
    }
    drop(screen);

    let live = app.live_requests();
    let mut unfinished = Vec::new();
    let pending = pending.load(Ordering::Relaxed);
    if pending > 0 {
        unfinished.push(format!("{pending} action(s) still running on halod"));
    }
    if live > 0 {
        unfinished.push(format!("{live} request(s) still running on {}", app.host));
    }
    Ok((!unfinished.is_empty()).then(|| unfinished.join(" · ")))
}

/// Run one side effect; its outcome comes back as a [`Msg`].
fn spawn(client: &Client, tx: &mpsc::UnboundedSender<Msg>, pending: &Arc<AtomicUsize>, cmd: Cmd) {
    let (client, tx, pending) = (client.clone(), tx.clone(), pending.clone());
    let counted = cmd != Cmd::Refresh;
    if counted {
        pending.fetch_add(1, Ordering::Relaxed);
    }
    tokio::spawn(async move {
        let msg = match cmd {
            Cmd::Refresh => match client.status().await {
                Ok(s) => Msg::Snapshot(s),
                Err(e) => Msg::Done(Err(format!("✗ refresh failed · {e:#}"))),
            },
            Cmd::Model { id, action } => match client.model_action(&id, action).await {
                Ok(r) if r.restarting => Msg::Done(Ok(format!("{action} {id}: halod restarts to free the chip"))),
                Ok(_) => Msg::Done(Ok(format!("{}: {id}", app::past(action)))),
                Err(e) => Msg::Done(Err(format!("✗ failed: {action} {id} · {e:#}"))),
            },
            Cmd::Abort { id, label } => match client.abort(&id).await {
                Ok(_) => Msg::Done(Ok(format!("aborted: {label}"))),
                Err(e) => Msg::Done(Err(format!("✗ failed: abort {label} · {e:#}"))),
            },
        };
        if counted {
            pending.fetch_sub(1, Ordering::Relaxed);
        }
        let _ = tx.send(msg);
    });
}

/// Follow `/halo/events` forever, reconnecting with exponential backoff
/// (1 s doubling to 10 s, reset after a connection that lasted). After
/// halod said it restarts, it comes back within seconds: retry every
/// [`RESTART_RETRY`] instead.
async fn events(client: Client, tx: mpsc::UnboundedSender<Msg>) {
    let client = client.reconnect_for(Duration::ZERO);
    let mut backoff = Duration::from_secs(1);
    let mut restarting = false;
    loop {
        let since = Instant::now();
        let reason = match client.events().await {
            Ok(mut stream) => {
                let host = client.host().to_owned();
                if tx.send(Msg::Connected { host }).is_err() {
                    return;
                }
                loop {
                    match tokio::time::timeout(EVENT_SILENCE, stream.next()).await {
                        Ok(Some(Ok(ev))) => {
                            if let halo_proto::Event::Status(s) = &ev {
                                restarting = s.restarting.is_some();
                            }
                            if tx.send(Msg::Event(ev)).is_err() {
                                return;
                            }
                        }
                        Ok(Some(Err(e))) => break format!("{e:#}"),
                        Ok(None) => break "halod closed the event stream".into(),
                        Err(_) => break format!("no event for {} s", EVENT_SILENCE.as_secs()),
                    }
                }
            }
            Err(e) => format!("{e:#}"),
        };
        if since.elapsed() > MAX_BACKOFF {
            backoff = Duration::from_secs(1);
        }
        let wait = if restarting { RESTART_RETRY } else { backoff };
        if tx.send(Msg::Disconnected { reason, retry_in: wait }).is_err() {
            return;
        }
        tokio::time::sleep(wait).await;
        if !restarting {
            backoff = (backoff * 2).min(MAX_BACKOFF);
        }
    }
}
