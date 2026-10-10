//! Local audio conversion: anything ffmpeg reads → 16 kHz mono 16-bit WAV
//! in a temp file (halod has no ffmpeg). A WAV already in that format is
//! sent as is.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU32, Ordering};

use anyhow::{Context, bail};
use tokio::process::Command;

pub const SAMPLE_RATE: u32 = 16_000;

/// A WAV ready to upload; a temp file is removed on drop.
#[derive(Debug)]
pub struct Wav {
    pub path: PathBuf,
    pub duration_s: f64,
    temp: bool,
}

impl Drop for Wav {
    fn drop(&mut self) {
        if self.temp {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Duration of a 16 kHz mono 16-bit WAV, or None if it is anything else.
pub fn ready_wav_duration(path: &Path) -> Option<f64> {
    let reader = hound::WavReader::open(path).ok()?;
    let s = reader.spec();
    let ready = s.channels == 1
        && s.sample_rate == SAMPLE_RATE
        && s.bits_per_sample == 16
        && s.sample_format == hound::SampleFormat::Int;
    ready.then(|| reader.duration() as f64 / SAMPLE_RATE as f64)
}

/// `input` as a 16 kHz mono WAV, starting `start_s` seconds in.
pub async fn prepare(input: &Path, start_s: f64) -> anyhow::Result<Wav> {
    if start_s <= 0.0
        && let Some(duration_s) = ready_wav_duration(input)
    {
        return Ok(Wav {
            path: input.to_owned(),
            duration_s,
            temp: false,
        });
    }
    static N: AtomicU32 = AtomicU32::new(0);
    let wav = Wav {
        path: std::env::temp_dir().join(format!(
            "halo-{}-{}.wav",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        )),
        duration_s: 0.0,
        temp: true,
    };
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y"]);
    if start_s > 0.0 {
        cmd.args(["-ss", &format!("{start_s:.3}")]);
    }
    cmd.arg("-i")
        .arg(input)
        .args(["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "wav"])
        .arg(&wav.path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let output = match cmd.output().await {
        Ok(o) => o,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            bail!("ffmpeg not found: install it, or pass a 16 kHz mono WAV")
        }
        Err(e) => return Err(e).context("running ffmpeg"),
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let last = stderr
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("no output");
        bail!("ffmpeg failed: {}", last.trim());
    }
    let mut wav = wav;
    wav.duration_s = ready_wav_duration(&wav.path).context("ffmpeg wrote an unexpected WAV")?;
    Ok(wav)
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn write_wav(path: &Path, rate: u32, channels: u16, seconds: f32) {
        let spec = hound::WavSpec {
            channels,
            sample_rate: rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(path, spec).unwrap();
        let n = (rate as f32 * seconds) as u32 * channels as u32;
        for i in 0..n {
            w.write_sample(((i as f32 * 0.05).sin() * 8000.0) as i16).unwrap();
        }
        w.finalize().unwrap();
    }

    fn has_ffmpeg() -> bool {
        std::process::Command::new("ffmpeg")
            .arg("-version")
            .stdout(Stdio::null())
            .status()
            .is_ok()
    }

    #[tokio::test]
    async fn ready_wav_is_sent_as_is() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.wav");
        write_wav(&p, 16_000, 1, 2.5);
        let wav = prepare(&p, 0.0).await.unwrap();
        assert_eq!((wav.path.as_path(), wav.duration_s), (p.as_path(), 2.5));
        drop(wav);
        assert!(p.exists(), "the input is never deleted");
    }

    #[tokio::test]
    async fn other_formats_go_through_ffmpeg() {
        if !has_ffmpeg() {
            eprintln!("ffmpeg missing: conversion not tested");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("stereo.wav");
        write_wav(&p, 44_100, 2, 3.0);
        assert_eq!(ready_wav_duration(&p), None);
        let wav = prepare(&p, 1.0).await.unwrap();
        assert!((wav.duration_s - 2.0).abs() < 0.05, "{}", wav.duration_s);
        let tmp = wav.path.clone();
        assert!(tmp.exists());
        drop(wav);
        assert!(!tmp.exists(), "temp WAV removed on drop");

        let bad = dir.path().join("bad.ogg");
        std::fs::write(&bad, b"not audio").unwrap();
        let err = prepare(&bad, 0.0).await.unwrap_err().to_string();
        assert!(err.starts_with("ffmpeg failed: "), "{err}");
    }
}
