//! `halo models` and `halo load|unload|pull <id>`.

use std::io::Write;
use std::time::{Duration, Instant};

use anyhow::bail;
use halo_proto::{DeviceStatus, Event, ModelInfo, ModelState, Status, WyomingStatus, now_ms};

use super::{Interrupt, next_of};
use crate::api::Client;
use crate::fmt::{self, Rate};
use crate::out::Out;
use crate::progress::{self, Phase, Row};
use crate::text;
use crate::theme::Theme;

/// Longest a model id column gets before ids are cut.
const MAX_ID_W: usize = 32;
/// How long `halo unload` waits for halod to restart (it first lets the
/// running requests finish).
const RESTART_WAIT: Duration = Duration::from_secs(600);

pub async fn models<O: Write, E: Write>(client: &Client, out: &mut Out<O, E>) -> anyhow::Result<()> {
    let status = client.status().await?;
    let models = status.models;
    if out.json {
        out.result(&serde_json::to_string_pretty(&models)?);
        return Ok(());
    }
    let width = models
        .iter()
        .map(|m| text::width(&m.id))
        .max()
        .unwrap_or(0)
        .min(MAX_ID_W);
    let cols = out.stdout_width().unwrap_or(usize::MAX);
    let now = now_ms();
    for m in &models {
        out.result(&text::truncate(&model_line(m, width, now), cols));
    }
    if let Some(line) = device_line(&status.device) {
        out.result(&text::truncate(&line, cols));
    }
    if let Some(w) = &status.wyoming {
        out.result(&text::truncate(&wyoming_line(w), cols));
    }
    Ok(())
}

/// `Wyoming: tcp://127.0.0.1:10300 → fluid-speech-pro, 1 connection`.
pub fn wyoming_line(w: &WyomingStatus) -> String {
    let plural = if w.connections == 1 { "" } else { "s" };
    format!(
        "Wyoming: tcp://{} → {}, {} connection{plural}",
        w.listen, w.model, w.connections
    )
}

/// `Hailo: 23 of 26 network groups in use, 3.9 GB of device memory free`;
/// None from servers without a device budget.
pub fn device_line(d: &DeviceStatus) -> Option<String> {
    if d.network_groups_max == 0 {
        return None;
    }
    let mut line = format!(
        "Hailo: {} of {} network groups in use",
        d.network_groups_used, d.network_groups_max
    );
    if let Some(free) = d.mem_free_mb {
        line += &format!(", {} of device memory free", fmt::mb(free));
    }
    Some(line)
}

/// `vlm      qwen3-vl-2b    ready       3 NG  3.3 GB  used 2m ago  4.6 tok/s`:
/// the state is the model's actual one (loaded means ready or busy), then
/// the network groups and device memory it takes on the device.
pub fn model_line(m: &ModelInfo, width: usize, now_ms: u64) -> String {
    let state = match &m.state {
        ModelState::Downloading { progress } => format!("↓ {}", fmt::percent(*progress as f64)),
        s => s.name().to_owned(),
    };
    let mut line = format!("{:<8} {}  {state:<10}", m.kind, text::cell(&m.id, width, false));
    if m.network_groups > 0 {
        line += &format!(" {:>2} NG {:>7}", m.network_groups, fmt::mb(m.device_mb));
    }
    if let Some(t) = m.last_used {
        line += &format!(" used {}", fmt::ago(now_ms, t));
    }
    if let Some(r) = m.tok_per_s {
        line += &format!("  {r:.1} tok/s");
    }
    line.trim_end().to_owned()
}

/// `action` is load, unload or pull. Shows a progress row for the model
/// while the server works (from `/halo/events`), then one result line.
pub async fn model_action<O: Write, E: Write>(
    client: &Client,
    id: &str,
    action: &str,
    out: &mut Out<O, E>,
) -> anyhow::Result<()> {
    let mut row = ModelRow::new(id, action);
    // Which process answers now, to tell when a restart is done.
    let before = match action {
        "unload" => client.status_once().await.ok().map(|s| (s.pid, s.started_at)),
        _ => None,
    };
    let mut events = None;
    if out.is_interactive() && !out.json {
        events = tokio::time::timeout(Duration::from_secs(5), client.events())
            .await
            .ok()
            .and_then(Result::ok);
        out.start_rows();
    }
    let mut interrupt = Interrupt::new();
    let call = client.model_action(id, action);
    tokio::pin!(call);
    let mut tick = tokio::time::interval(Duration::from_millis(250));
    let theme = out.theme;
    let result = loop {
        tokio::select! {
            r = &mut call => break r,
            ev = next_of(&mut events) => match ev {
                Some(Ok(ev)) => row.observe(&ev, Instant::now()),
                _ => events = None,
            },
            _ = tick.tick() => out.draw_rows(&[row.row(&theme)]),
            _ = interrupt.recv() => break Err(anyhow::anyhow!("interrupted (halod carries on with it)")),
        }
    };
    drop(events);
    match result {
        Ok(r) if r.restarting => {
            let t0 = Instant::now();
            match wait_for_restart(client, before, &mut row, out, &mut interrupt).await {
                Ok(new) => {
                    let secs = t0.elapsed().as_secs_f64();
                    let loaded: Vec<&str> = new
                        .models
                        .iter()
                        .filter(|m| m.state.is_loaded())
                        .map(|m| m.id.as_str())
                        .collect();
                    let mut left = match loaded.as_slice() {
                        [] => "nothing loaded".to_owned(),
                        ids => format!("{} loaded", ids.join(", ")),
                    };
                    // A fresh halod loads its pinned models again at once.
                    let reloading: Vec<&str> = new
                        .models
                        .iter()
                        .filter(|m| m.pinned && !m.state.is_loaded())
                        .map(|m| m.id.as_str())
                        .collect();
                    if !reloading.is_empty() {
                        left.push_str(&format!(", {} pinned: loading again", reloading.join(", ")));
                    }
                    row.outcome = Some(Ok(format!("unloaded · halod restarted in {secs:.1} s")));
                    out.end_rows(&[row.row(&theme)]);
                    if out.json {
                        out.result(&serde_json::to_string_pretty(&r)?);
                    } else {
                        out.result(&format!("✓ {id} unloaded · halod restarted in {secs:.1} s, {left}"));
                    }
                    Ok(())
                }
                Err(e) => {
                    row.outcome = Some(Err(format!("{e:#}")));
                    out.end_rows(&[row.row(&theme)]);
                    Err(e)
                }
            }
        }
        Ok(r) => {
            let outcome = r.model.as_ref().map(|m| outcome(action, &m.state));
            row.outcome = Some(Ok(outcome.unwrap_or("done").to_owned()));
            out.end_rows(&[row.row(&theme)]);
            if out.json {
                out.result(&serde_json::to_string_pretty(&r)?);
            } else if let (Some(m), Some(what)) = (&r.model, outcome) {
                out.result(&format!("✓ {} {what}", m.id));
            } else {
                out.result(&format!("✓ {}", r.message));
            }
            Ok(())
        }
        Err(e) => {
            row.outcome = Some(Err(format!("{e:#}")));
            out.end_rows(&[row.row(&theme)]);
            Err(e)
        }
    }
}

/// After a 202 unload: poll until a new halod answers (or the old one gave
/// up restarting), showing what the restart waits for.
async fn wait_for_restart<O: Write, E: Write>(
    client: &Client,
    before: Option<(u32, u64)>,
    row: &mut ModelRow,
    out: &mut Out<O, E>,
    interrupt: &mut Interrupt,
) -> anyhow::Result<Status> {
    let t0 = Instant::now();
    let mut tick = tokio::time::interval(Duration::from_millis(500));
    loop {
        tokio::select! {
            _ = tick.tick() => {}
            _ = interrupt.recv() => bail!("interrupted (halod restarts on its own)"),
        }
        match client.status_once().await {
            Ok(s) if s.restarting.is_none() && before != Some((s.pid, s.started_at)) => return Ok(s),
            Ok(s) if s.restarting.is_some() && !s.active.is_empty() => {
                row.waiting = Some(format!("restart waits for {} request(s)", s.active.len()));
            }
            _ => row.waiting = Some("halod restarting".into()),
        }
        out.draw_rows(&[row.row(&out.theme)]);
        if t0.elapsed() > RESTART_WAIT {
            bail!("halod has not restarted yet; it will once its running requests are done");
        }
    }
}

/// What a finished action left: the state, except that a pulled model that
/// is not loaded is "downloaded".
fn outcome(action: &str, state: &ModelState) -> &'static str {
    match (action, state) {
        ("pull", ModelState::Unloaded) => "downloaded",
        _ => state.name(),
    }
}

/// The progress row of one model action.
struct ModelRow {
    id: String,
    doing: &'static str,
    state: Option<ModelState>,
    downloaded: Rate,
    /// Set while an unload waits for halod to restart.
    waiting: Option<String>,
    outcome: Option<Result<String, String>>,
}

impl ModelRow {
    fn new(id: &str, action: &str) -> Self {
        let doing = match action {
            "load" => "loading model",
            "unload" => "unloading",
            "pull" => "downloading",
            _ => "working",
        };
        Self {
            id: id.into(),
            doing,
            state: None,
            downloaded: Rate::default(),
            waiting: None,
            outcome: None,
        }
    }

    fn observe(&mut self, ev: &Event, now: Instant) {
        let state = match ev {
            Event::Model(m) if m.id == self.id => m.state.clone(),
            Event::Status(s) => match s.models.iter().find(|m| m.id == self.id) {
                Some(m) => m.state.clone(),
                None => return,
            },
            _ => return,
        };
        if let ModelState::Downloading { progress } = state {
            self.downloaded.push(now, progress as f64);
        }
        self.state = Some(state);
    }

    fn row(&self, t: &Theme) -> Row {
        let (phase, stats) = match (&self.outcome, &self.state) {
            (Some(Ok(state)), _) => (Phase::Done, progress::done(state, t)),
            (Some(Err(e)), _) => (Phase::Failed, progress::failed(e, t)),
            (None, _) if self.waiting.is_some() => {
                let doing = self.waiting.as_deref().unwrap_or_default();
                (Phase::Unknown, progress::unknown(doing, t))
            }
            (None, Some(ModelState::Downloading { progress: p })) => {
                let p = *p as f64;
                let stats = progress::active(p, &["downloading".into()], None, self.downloaded.eta(1.0), t);
                (Phase::Active(p), stats)
            }
            (None, Some(ModelState::Loading)) => (Phase::Unknown, progress::unknown("loading model", t)),
            (None, Some(ModelState::Unloading)) => (Phase::Unknown, progress::unknown("unloading", t)),
            (None, _) => (Phase::Unknown, progress::unknown(self.doing, t)),
        };
        Row::new(self.id.clone(), phase, stats)
    }
}

#[cfg(test)]
mod tests {
    use halo_proto::ModelKind;

    use super::*;

    #[test]
    fn line_format() {
        let mut m = ModelInfo::new("yolov8n", ModelKind::Detect, ModelState::Ready);
        m.host_mb = 120;
        let now = 1_000_000;
        m.last_used = Some(now - 125_000);
        assert_eq!(model_line(&m, 10, now), "detect   yolov8n     ready      used 2m ago");
        m.network_groups = 1;
        m.device_mb = 46;
        assert_eq!(
            model_line(&m, 10, now),
            "detect   yolov8n     ready       1 NG   46 MB used 2m ago"
        );
        let mut m = ModelInfo::new("qwen3-vl-2b", ModelKind::Vlm, ModelState::Unloaded);
        assert_eq!(model_line(&m, 4, now), "vlm      qwe…  unloaded");
        m.network_groups = 3;
        m.device_mb = 3379;
        assert_eq!(model_line(&m, 4, now), "vlm      qwe…  unloaded    3 NG  3.3 GB");
    }

    #[test]
    fn device_budget_line() {
        let mut d: DeviceStatus =
            serde_json::from_str(r#"{"arch":"HAILO10H","fw":"5.5.0","host_mem_available_mb":1,"host_mem_total_mb":2}"#)
                .unwrap();
        assert_eq!(device_line(&d), None, "an older server");
        (d.network_groups_used, d.network_groups_max) = (23, 26);
        assert_eq!(device_line(&d).unwrap(), "Hailo: 23 of 26 network groups in use");
        d.mem_free_mb = Some(4000);
        assert_eq!(
            device_line(&d).unwrap(),
            "Hailo: 23 of 26 network groups in use, 3.9 GB of device memory free"
        );
    }

    #[test]
    fn wyoming_listener_line() {
        let mut w = WyomingStatus {
            listen: "127.0.0.1:10300".into(),
            model: "fluid-speech-pro".into(),
            connections: 1,
        };
        assert_eq!(
            wyoming_line(&w),
            "Wyoming: tcp://127.0.0.1:10300 → fluid-speech-pro, 1 connection"
        );
        w.connections = 0;
        assert!(wyoming_line(&w).ends_with(", 0 connections"));
    }

    #[test]
    fn row_follows_model_events() {
        let t = Theme::default();
        let mut row = ModelRow::new("qwen", "pull");
        let plain = |r: &ModelRow| r.row(&t).stats.to_string();
        assert_eq!(plain(&row), "?% · downloading · --:--");
        let now = Instant::now();
        let ev = |p| {
            Event::Model(ModelInfo::new(
                "qwen",
                ModelKind::Llm,
                ModelState::Downloading { progress: p },
            ))
        };
        row.observe(&ev(0.2), now);
        row.observe(&ev(0.4), now + Duration::from_secs(2));
        assert_eq!(row.row(&t).phase, Phase::Active(0.4000000059604645));
        assert_eq!(plain(&row), "40% · downloading · 0:06");
        // Other models are ignored.
        let other = Event::Model(ModelInfo::new("x", ModelKind::Llm, ModelState::Loading));
        row.observe(&other, now);
        assert_eq!(plain(&row), "40% · downloading · 0:06");
        row.outcome = Some(Ok("unloaded".into()));
        assert_eq!(plain(&row), "✓ unloaded");
        row.outcome = Some(Err("http 409 · absent".into()));
        assert_eq!(row.row(&t).phase, Phase::Failed);
    }
}
