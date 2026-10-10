//! `halo transcribe <file>…`: convert locally, upload, stream segments, write
//! `<stem>.txt` and `<stem>.srt` next to each input. An interrupted or failed
//! file keeps its segments and resumes from there on the next run.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use futures::StreamExt;
use halo_proto::{ModelKind, Segment};
use ratatui::text::{Line, Span};

use super::Interrupt;
use crate::api::{Client, Upload};
use crate::audio;
use crate::fmt::{self, Rate};
use crate::out::{Out, Reported};
use crate::progress::{self, Phase, Row};
use crate::theme::Theme;
use crate::transcript::{Outputs, Partial, to_txt};
use crate::watch::{Seen, Watch};

/// Give up on a server that sends nothing for this long.
const IDLE_LIMIT: Duration = Duration::from_secs(600);
const TICK: Duration = Duration::from_millis(250);

#[derive(Debug, Clone, Default)]
pub struct TranscribeOpts {
    pub files: Vec<PathBuf>,
    pub lang: Option<String>,
    pub model: Option<String>,
    pub force: bool,
}

pub async fn transcribe<O: Write, E: Write>(
    client: &Client,
    opts: &TranscribeOpts,
    out: &mut Out<O, E>,
) -> anyhow::Result<()> {
    transcribe_with_state(client, opts, &Partial::state_dir(), out).await
}

/// [`transcribe`] keeping partial transcripts under `state_dir`.
pub async fn transcribe_with_state<O: Write, E: Write>(
    client: &Client,
    opts: &TranscribeOpts,
    state_dir: &Path,
    out: &mut Out<O, E>,
) -> anyhow::Result<()> {
    let mut jobs: Vec<Job> = opts.files.iter().map(|f| Job::new(f)).collect();
    out.start_rows();
    let mut interrupt = Interrupt::new();
    let (mut failed, mut done) = (0, 0);
    for i in 0..jobs.len() {
        let mut run = Run {
            client,
            opts,
            state_dir,
            jobs: &mut jobs,
            i,
            out: &mut *out,
            interrupt: &mut interrupt,
        };
        let outcome = run.go().await;
        let job = &mut jobs[i];
        match outcome {
            Ok(()) if matches!(job.stage, Stage::Skipped(_)) => {}
            Ok(()) => done += 1,
            Err(e) => {
                failed += 1;
                job.fail(out, state_dir, &format!("{e:#}"));
            }
        }
        if matches!(job.stage, Stage::Interrupted) {
            break;
        }
    }
    let rows = rows(&jobs, &out.theme);
    out.end_rows(&rows);
    let left = jobs.iter().filter(|j| j.stage == Stage::Queued).count();
    if jobs.iter().any(|j| j.stage == Stage::Interrupted) {
        return match left {
            0 => Err(Reported.into()),
            n => Err(anyhow::anyhow!("interrupted, {n} more not started")),
        };
    }
    match failed {
        0 => Ok(()),
        _ if jobs.len() == 1 => Err(Reported.into()),
        _ => anyhow::bail!("{failed} of {} files failed, {done} done", jobs.len()),
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Stage {
    Queued,
    Skipped(String),
    Converting,
    Uploading,
    /// Uploaded; waiting for the first segment.
    Waiting,
    Transcribing,
    Done,
    Failed(String),
    Interrupted,
}

/// One input file and how far it got.
struct Job {
    input: PathBuf,
    /// The file name: the same name on the rows, the notes and the outputs.
    label: String,
    stage: Stage,
    /// Where this run starts in the file (resumed from a partial).
    offset: f64,
    /// Whole file, seconds (known after conversion).
    total: f64,
    /// Seconds transcribed so far, from the start of the file.
    pos: f64,
    segments: Vec<Segment>,
    /// Segments that were already there when the run started.
    resumed: usize,
    sent: Arc<AtomicU64>,
    upload_len: u64,
    upload_rate: Rate,
    /// When the server answered (transcription speed is measured from it).
    answered: Option<Instant>,
    elapsed: f64,
    /// What halod does before the first segment: loading this model, or
    /// restarting.
    waiting_on: Option<String>,
}

impl Job {
    fn new(input: &Path) -> Self {
        let label = input
            .file_name()
            .map_or_else(|| input.display().to_string(), |n| n.to_string_lossy().into_owned());
        Self {
            input: input.to_owned(),
            label,
            stage: Stage::Queued,
            offset: 0.0,
            total: 0.0,
            pos: 0.0,
            segments: Vec::new(),
            resumed: 0,
            sent: Arc::default(),
            upload_len: 0,
            upload_rate: Rate::default(),
            answered: None,
            elapsed: 0.0,
            waiting_on: None,
        }
    }

    /// Audio seconds per wall-clock second in this run.
    fn speed(&self) -> Option<f64> {
        // Fixed once the file is done, so its row keeps the final figure.
        let secs = if self.elapsed > 0.0 {
            self.elapsed
        } else {
            self.answered?.elapsed().as_secs_f64()
        };
        let audio = self.pos - self.offset;
        (secs > 0.5 && audio > 0.0).then(|| audio / secs)
    }

    fn row(&self, t: &Theme) -> Row {
        let (phase, stats) = match &self.stage {
            Stage::Queued => (Phase::Queued, progress::queued(t)),
            Stage::Skipped(why) => (Phase::Queued, Line::from(Span::styled(why.clone(), t.warn()))),
            Stage::Converting => (Phase::Unknown, progress::unknown("converting", t)),
            Stage::Uploading if self.upload_len > 0 => {
                let sent = self.sent.load(Ordering::Relaxed);
                let f = sent as f64 / self.upload_len as f64;
                let parts = [
                    "uploading".into(),
                    format!("{}/{}", fmt::bytes(sent), fmt::bytes(self.upload_len)),
                ];
                let speed = self
                    .upload_rate
                    .per_sec()
                    .map(|r| format!("{}/s", fmt::bytes(r as u64)));
                let eta = self.upload_rate.eta(self.upload_len as f64);
                (Phase::Active(f), progress::active(f, &parts, speed, eta, t))
            }
            Stage::Uploading => (Phase::Unknown, progress::unknown("uploading", t)),
            Stage::Waiting if self.waiting_on.is_some() => {
                let doing = self.waiting_on.as_deref().unwrap_or_default();
                (Phase::Unknown, progress::unknown(doing, t))
            }
            Stage::Waiting if self.pos <= 0.0 || self.total <= 0.0 => {
                (Phase::Unknown, progress::unknown("transcribing", t))
            }
            Stage::Waiting | Stage::Transcribing if self.total > 0.0 => {
                let f = (self.pos / self.total).min(1.0);
                let parts = [format!("{}/{}", fmt::duration(self.pos), fmt::duration(self.total))];
                let speed = self.speed();
                let eta = speed.map(|s| (self.total - self.pos) / s);
                let speed = speed.map(|s| format!("{s:.1}× realtime"));
                (Phase::Active(f), progress::active(f, &parts, speed, eta, t))
            }
            Stage::Waiting | Stage::Transcribing => (Phase::Unknown, progress::unknown("transcribing", t)),
            Stage::Done => {
                let mut what = fmt::duration(self.total);
                if let Some(s) = self.speed() {
                    what += &format!(" · {s:.1}× realtime");
                }
                what += &format!(" · {} segments", self.segments.len());
                (Phase::Done, progress::done(&what, t))
            }
            Stage::Failed(reason) => (Phase::Failed, progress::failed(reason, t)),
            Stage::Interrupted => (Phase::Failed, progress::failed("interrupted", t)),
        };
        Row::new(self.label.clone(), phase, stats)
    }

    /// Record a failure: keep the segments for the next run, say so.
    fn fail<O: Write, E: Write>(&mut self, out: &mut Out<O, E>, state_dir: &Path, reason: &str) {
        let kept = self.keep(state_dir);
        if self.stage != Stage::Interrupted {
            self.stage = Stage::Failed(reason.to_owned());
            out.fail(&format!("failed: {} · {reason}{kept}", self.label));
        } else {
            out.fail(&format!("interrupted: {}{kept}", self.label));
        }
    }

    /// Save the partial transcript; returns the note suffix.
    fn keep(&self, state_dir: &Path) -> String {
        if self.segments.len() <= self.resumed {
            return if self.resumed > 0 {
                format!(" · {} kept, resumes next run", fmt::duration(self.offset))
            } else {
                String::new()
            };
        }
        match Partial::new(&self.input, self.segments.clone()).save(state_dir) {
            Ok(()) => format!(" · {} kept, resumes next run", fmt::duration(self.pos)),
            Err(e) => format!(" · could not keep the partial transcript: {e}"),
        }
    }
}

/// `loading whisper-small` or `halod restarting`, from a status poll.
fn waiting_on(seen: &Seen) -> Option<String> {
    if let Some(id) = seen.loading_of(&[ModelKind::Asr]) {
        return Some(format!("loading {id}"));
    }
    seen.restarting.as_ref().map(|_| "halod restarting".to_owned())
}

fn rows(jobs: &[Job], t: &Theme) -> Vec<Row> {
    jobs.iter().map(|j| j.row(t)).collect()
}

/// One file's run; borrows everything it needs to draw all rows.
struct Run<'a, O: Write, E: Write> {
    client: &'a Client,
    opts: &'a TranscribeOpts,
    state_dir: &'a Path,
    jobs: &'a mut [Job],
    i: usize,
    out: &'a mut Out<O, E>,
    interrupt: &'a mut Interrupt,
}

impl<O: Write, E: Write> Run<'_, O, E> {
    fn job(&mut self) -> &mut Job {
        &mut self.jobs[self.i]
    }

    fn draw(&mut self) {
        let rows = rows(self.jobs, &self.out.theme);
        self.out.draw_rows(&rows);
    }

    async fn go(&mut self) -> anyhow::Result<()> {
        let input = self.job().input.clone();
        let label = self.job().label.clone();
        let outputs = Outputs::for_input(&input);
        let existing = outputs.existing();
        if !self.opts.force && !existing.is_empty() {
            let names: Vec<_> = existing
                .iter()
                .filter_map(|p| p.file_name())
                .map(|n| n.to_string_lossy())
                .collect();
            let names = names.join(", ");
            self.out
                .warn(&format!("skipped: {label} · {names} already there, --force overwrites"));
            self.job().stage = Stage::Skipped(format!("skipped · {names} already there"));
            return Ok(());
        }
        if !input.is_file() {
            anyhow::bail!("no such file");
        }
        if let Some(p) = Partial::load(self.state_dir, &input) {
            let job = self.job();
            job.offset = p.resume_at();
            job.pos = job.offset;
            job.resumed = p.segments.len();
            job.segments = p.segments;
            let at = fmt::duration(self.job().offset);
            self.out.dim(&format!("↷ resuming {label} at {at}"));
            if !self.out.json {
                for line in to_txt(&self.job().segments).lines() {
                    self.out.result(line);
                }
            }
        }

        self.job().stage = Stage::Converting;
        let offset = self.job().offset;
        let wav = {
            let convert = audio::prepare(&input, offset);
            tokio::pin!(convert);
            let mut tick = tokio::time::interval(TICK);
            loop {
                tokio::select! {
                    r = &mut convert => break r?,
                    _ = tick.tick() => self.draw(),
                    _ = self.interrupt.recv() => return self.interrupted(),
                }
            }
        };
        self.job().total = offset + wav.duration_s;
        if wav.duration_s >= 0.1 {
            self.stream(&wav).await?;
            if matches!(self.job().stage, Stage::Interrupted) {
                return Ok(());
            }
        }

        // Checked again: another run may have written them meanwhile.
        let appeared = outputs.existing();
        if !self.opts.force && !appeared.is_empty() {
            let names: Vec<_> = appeared.iter().filter_map(|p| p.file_name()).collect();
            let names = names.iter().map(|n| n.to_string_lossy()).collect::<Vec<_>>().join(", ");
            anyhow::bail!("{names} appeared meanwhile and was not overwritten (--force overwrites)");
        }
        let job = self.job();
        job.elapsed = job.answered.map_or(0.0, |t| t.elapsed().as_secs_f64());
        job.pos = job.total;
        job.stage = Stage::Done;
        outputs.write(&self.job().segments)?;
        Partial::remove(self.state_dir, &input);
        if self.out.json {
            let job = &self.jobs[self.i];
            let v = serde_json::json!({
                "file": job.input, "txt": outputs.txt, "srt": outputs.srt,
                "duration": job.total, "segments": job.segments,
            });
            self.out.result(&v.to_string());
        }
        self.out.ok(&format!("done: {label} → {}", outputs.names()));
        self.draw();
        Ok(())
    }

    /// Upload the WAV and collect segments until `[DONE]`.
    async fn stream(&mut self, wav: &audio::Wav) -> anyhow::Result<()> {
        let job = self.job();
        job.stage = Stage::Uploading;
        job.upload_len = std::fs::metadata(&wav.path).map_or(0, |m| m.len());
        let model = self.opts.model.clone().unwrap_or_else(|| "whisper".into());
        let upload = Upload {
            wav: &wav.path,
            file_name: format!("{}.wav", self.job().label),
            model,
            language: self.opts.lang.clone(),
            sent: self.job().sent.clone(),
        };
        let client = self.client;
        let mut tick = tokio::time::interval(TICK);
        // The first request loads Whisper (~3 s): say so on the row.
        let watch = self
            .out
            .is_interactive()
            .then(|| Watch::start(client, Duration::from_millis(500)));
        let mut segments = {
            let call = client.transcribe(upload);
            tokio::pin!(call);
            loop {
                tokio::select! {
                    r = &mut call => break r?,
                    _ = tick.tick() => {
                        let job = self.job();
                        let sent = job.sent.load(Ordering::Relaxed) as f64;
                        job.upload_rate.push(Instant::now(), sent);
                        if sent as u64 >= job.upload_len {
                            job.stage = Stage::Waiting;
                        }
                        job.waiting_on = watch.as_ref().and_then(|w| waiting_on(&w.seen()));
                        self.draw();
                    }
                    _ = self.interrupt.recv() => return self.interrupted(),
                }
            }
        };
        drop(watch);
        let job = self.job();
        job.stage = Stage::Waiting;
        job.waiting_on = None;
        job.answered = Some(Instant::now());
        let mut last = Instant::now();
        loop {
            tokio::select! {
                seg = segments.next() => match seg {
                    Some(seg) => {
                        let mut seg = seg?;
                        last = Instant::now();
                        seg.start += self.job().offset as f32;
                        seg.end += self.job().offset as f32;
                        if !self.out.json && !seg.text.trim().is_empty() {
                            let line = format!("[{}] {}", fmt::hms(seg.start as f64), seg.text.trim());
                            self.out.result(&line);
                        }
                        let job = self.job();
                        job.pos = job.pos.max(seg.end as f64).min(job.total);
                        job.segments.push(seg);
                        job.stage = Stage::Transcribing;
                    }
                    None => return Ok(()),
                },
                _ = tick.tick() => {
                    if last.elapsed() > IDLE_LIMIT {
                        anyhow::bail!("halod sent nothing for {} min", IDLE_LIMIT.as_secs() / 60);
                    }
                    self.draw();
                }
                _ = self.interrupt.recv() => return self.interrupted(),
            }
        }
    }

    fn interrupted(&mut self) -> anyhow::Result<()> {
        self.job().stage = Stage::Interrupted;
        anyhow::bail!("interrupted")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(job: &Job) -> String {
        job.row(&Theme::default()).stats.to_string()
    }

    #[test]
    fn rows_for_every_stage() {
        let mut j = Job::new(Path::new("/rec/meeting.ogg"));
        assert_eq!(j.label, "meeting.ogg");
        assert_eq!(plain(&j), "queued");
        j.stage = Stage::Converting;
        assert_eq!(plain(&j), "?% · converting · --:--");
        j.stage = Stage::Uploading;
        j.upload_len = 2_000_000;
        j.sent.store(500_000, Ordering::Relaxed);
        assert_eq!(plain(&j), "25% · uploading · 500.0 kB/2.0 MB · --:--");
        j.stage = Stage::Waiting;
        j.total = 3725.0;
        assert_eq!(plain(&j), "?% · transcribing · --:--");
        let mut seen = Seen::default();
        j.waiting_on = waiting_on(&seen);
        assert_eq!(plain(&j), "?% · transcribing · --:--");
        seen.loading = vec![("whisper-small".into(), ModelKind::Asr)];
        j.waiting_on = waiting_on(&seen);
        assert_eq!(plain(&j), "?% · loading whisper-small · --:--");
        j.waiting_on = None;
        j.stage = Stage::Transcribing;
        j.pos = 720.0;
        assert!(plain(&j).starts_with("19% · 12:00/1:02:05 · "), "{}", plain(&j));
        j.stage = Stage::Done;
        j.answered = None;
        j.segments = vec![
            Segment {
                start: 0.0,
                end: 1.0,
                text: "a".into(),
            };
            3
        ];
        assert_eq!(plain(&j), "✓ 1:02:05 · 3 segments");
        j.stage = Stage::Failed("http 500 · boom".into());
        assert_eq!(plain(&j), "✗ http 500 · boom");
        j.stage = Stage::Interrupted;
        assert_eq!(plain(&j), "✗ interrupted");
        j.stage = Stage::Skipped("skipped · meeting.txt exists".into());
        assert_eq!(j.row(&Theme::default()).phase, Phase::Queued);
    }
}
