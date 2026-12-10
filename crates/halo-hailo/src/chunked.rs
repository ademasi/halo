//! How long audio is cut for the ASR backends, which all decode fixed windows.
//!
//! The audio is cut into chunks at pauses, each one its own model call;
//! silent chunks are skipped, and a chunk whose text loops ("par par par …")
//! is re-run with a repetition penalty.
//!
//! Whisper (Hailo's GenAI runtime) decodes 10 s windows with a small token
//! budget (at most 32 tokens per window: the tail of a fast-spoken window is
//! silently dropped) and detects the language once per generate call, so it
//! gets short chunks ([`WHISPER_CHUNK`]). Measured on a CM5 + Hailo-10H
//! (2026-10) with a standalone Speech2Text tool: 6 s chunks gave ~9 % more
//! words than 30 s chunks for ~3 % more time. Cohere Transcribe takes up to
//! its longest encoder window (35 s).

use std::ops::ControlFlow;

use crate::{AsrEvent, Error, Result, Segment};

pub(crate) const SAMPLE_RATE: usize = 16_000;
#[cfg_attr(not(feature = "hailo"), allow(dead_code))]
pub(crate) const WHISPER_CHUNK: usize = 6 * SAMPLE_RATE;
/// Energy frames of 20 ms; a cut lands in the quietest 10-frame window.
const FRAME: usize = 320;
const QUIET_FRAMES: usize = 10;
/// Whisper's silence gate: a chunk whose 95th-percentile frame level is
/// below this (dBFS) is skipped (Whisper invents text on near-silence).
#[cfg_attr(not(feature = "hailo"), allow(dead_code))]
pub(crate) const WHISPER_SILENCE_DB: f32 = -50.0;
const MIN_CHUNK: usize = SAMPLE_RATE / 5;
/// [`CutAt::LatestPause`] takes the latest 200 ms within this many dB of the
/// quietest one: still a pause, but a fuller window.
const PAUSE_SLACK_DB: f32 = 6.0;

/// Where a chunk too long for one window is cut, between half the window and
/// all of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CutAt {
    /// At the quietest 200 ms (Whisper: short chunks suit its token budget).
    #[cfg_attr(not(feature = "hailo"), allow(dead_code))]
    Quietest,
    /// At the latest 200 ms nearly as quiet as the quietest one: fuller
    /// windows, so fewer model calls for models that cost the same per
    /// window whatever its length (Cohere's encoder always runs a full one).
    LatestPause,
}
pub(crate) const RETRY_PENALTY: f32 = 1.2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Chunk {
    pub start: usize,
    pub end: usize,
    pub silent: bool,
}

/// Splits `audio` into chunks of at most `max_len` samples, each cut at a
/// pause in the second half of its window (see [`CutAt`]); a chunk whose
/// 95th-percentile frame level is below `silence_db` is marked silent.
pub(crate) fn plan_chunks(audio: &[f32], max_len: usize, silence_db: f32, cut: CutAt) -> Vec<Chunk> {
    let db: Vec<f32> = audio
        .as_chunks::<FRAME>()
        .0
        .iter()
        .map(|f| 10.0 * (f.iter().map(|s| s * s).sum::<f32>() / FRAME as f32 + 1e-12).log10())
        .collect();
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < audio.len() {
        let end = if audio.len() - start > max_len {
            cut_point(&db, start, max_len, cut)
        } else {
            audio.len()
        };
        let silent = end - start < MIN_CHUNK
            || is_silent(
                &db[(start / FRAME).min(db.len())..(end / FRAME).min(db.len())],
                silence_db,
            );
        chunks.push(Chunk { start, end, silent });
        start = end;
    }
    chunks
}

fn cut_point(db: &[f32], start: usize, max_len: usize, cut: CutAt) -> usize {
    let lo = (start + max_len / 2) / FRAME;
    let hi = ((start + max_len) / FRAME).min(db.len()).saturating_sub(QUIET_FRAMES);
    let level = |f: usize| db[f..f + QUIET_FRAMES].iter().sum::<f32>() / QUIET_FRAMES as f32;
    let Some(quietest) = (lo..hi).min_by(|&a, &b| level(a).total_cmp(&level(b))) else {
        return start + max_len;
    };
    let f = match cut {
        CutAt::Quietest => quietest,
        CutAt::LatestPause => {
            let floor = level(quietest) + PAUSE_SLACK_DB;
            (quietest..hi).rev().find(|&f| level(f) <= floor).unwrap_or(quietest)
        }
    };
    (f + QUIET_FRAMES / 2) * FRAME
}

fn is_silent(levels: &[f32], silence_db: f32) -> bool {
    if levels.is_empty() {
        return true;
    }
    let mut sorted = levels.to_vec();
    sorted.sort_by(f32::total_cmp);
    sorted[(0.95 * (sorted.len() - 1) as f32) as usize] < silence_db
}

/// Whisper's failure mode without temperature fallback: the same 1–3 word
/// n-gram until the window's budget runs out, or the same few characters
/// inside one "word" ("m-m-m-m-m", "? ? ? ?"). Four back-to-back repeats.
pub(crate) fn is_degenerate(text: &str) -> bool {
    repeats_chars(text.as_bytes()) || repeats_words(text)
}

fn repeats_chars(b: &[u8]) -> bool {
    (1..=4).any(|unit| {
        (0..b.len().saturating_sub(unit - 1)).any(|i| {
            let u = &b[i..i + unit];
            // Runs of digits or spaces are legitimate ("1000000").
            if u.iter().all(|c| c.is_ascii_digit() || *c == b' ') {
                return false;
            }
            let reps = 1 + b[i + unit..].chunks_exact(unit).take_while(|c| *c == u).count();
            reps >= 4 && reps * unit >= 8
        })
    })
}

fn repeats_words(text: &str) -> bool {
    let words: Vec<String> = text
        .split_whitespace()
        .map(|w| {
            w.chars()
                .filter(|c| c.is_alphanumeric())
                .flat_map(char::to_lowercase)
                .collect::<String>()
        })
        .filter(|w| !w.is_empty())
        .collect();
    (1..=3).any(|n| {
        (0..words.len().saturating_sub(n - 1)).any(|i| {
            let gram = &words[i..i + n];
            1 + words[i + n..].chunks_exact(n).take_while(|c| *c == gram).count() >= 4
        })
    })
}

/// Runs `generate` (one model call on a chunk of at most `max_len` samples,
/// chunks quieter than `silence_db` skipped,
/// with an optional repetition penalty override; segment times relative to
/// the chunk) over every non-silent chunk, reporting segments with absolute
/// times and progress to `sink`. `Break` stops at the next chunk boundary.
pub(crate) fn transcribe(
    pcm: &[f32],
    max_len: usize,
    silence_db: f32,
    cut: CutAt,
    default_penalty: f32,
    sink: &mut dyn FnMut(AsrEvent) -> ControlFlow<()>,
    mut generate: impl FnMut(&[f32], Option<f32>) -> Result<Vec<Segment>>,
) -> Result<Vec<Segment>> {
    let secs = |samples: usize| samples as f32 / SAMPLE_RATE as f32;
    let mut out = Vec::new();
    for chunk in plan_chunks(pcm, max_len, silence_db, cut) {
        if !chunk.silent {
            let audio = &pcm[chunk.start..chunk.end];
            let mut segments = generate(audio, None)?;
            let loops = |segs: &[Segment]| segs.iter().any(|s| is_degenerate(&s.text));
            if default_penalty != RETRY_PENALTY && loops(&segments) {
                segments = generate(audio, Some(RETRY_PENALTY))?;
            }
            let (start, end) = (secs(chunk.start), secs(chunk.end));
            for s in segments {
                let text = s.text.trim();
                if text.is_empty() {
                    continue;
                }
                let seg_start = (start + s.start).min(end);
                let seg = Segment {
                    start: seg_start,
                    end: (start + s.end).clamp(seg_start, end),
                    text: text.to_owned(),
                };
                if sink(AsrEvent::Segment(&seg)).is_break() {
                    return Err(Error::Aborted);
                }
                out.push(seg);
            }
        }
        if sink(AsrEvent::Progress(chunk.end as f32 / pcm.len() as f32)).is_break() {
            return Err(Error::Aborted);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(secs: f32, amp: f32) -> Vec<f32> {
        (0..(secs * SAMPLE_RATE as f32) as usize)
            .map(|i| amp * (i as f32 * 0.05).sin())
            .collect()
    }

    #[test]
    fn short_audio_is_one_chunk() {
        let a = tone(3.0, 0.3);
        assert_eq!(
            plan_chunks(&a, WHISPER_CHUNK, WHISPER_SILENCE_DB, CutAt::Quietest),
            vec![Chunk {
                start: 0,
                end: a.len(),
                silent: false
            }]
        );
    }

    #[test]
    fn cuts_land_in_pauses() {
        // 4 s speech, 0.5 s pause, 4 s speech: the cut is inside the pause.
        let mut a = tone(4.0, 0.3);
        a.extend(vec![0.0; SAMPLE_RATE / 2]);
        a.extend(tone(4.0, 0.3));
        let chunks = plan_chunks(&a, WHISPER_CHUNK, WHISPER_SILENCE_DB, CutAt::Quietest);
        assert_eq!(chunks.len(), 2);
        let cut = chunks[0].end as f32 / SAMPLE_RATE as f32;
        assert!((4.0..4.5).contains(&cut), "cut at {cut}");
        assert_eq!(chunks[1].start, chunks[0].end);
        assert_eq!(chunks[1].end, a.len());
    }

    /// 6.5 s speech, 0.5 s pause, 2 s speech, 0.4 s pause 3.5 dB noisier,
    /// 4 s speech, in a 10 s window. Pauses carry background noise, as in
    /// real recordings.
    fn two_pauses() -> Vec<f32> {
        let mut a = tone(6.5, 0.3);
        a.extend(tone(0.5, 1e-4));
        a.extend(tone(2.0, 0.3));
        a.extend(tone(0.4, 1.5e-4));
        a.extend(tone(4.0, 0.3));
        a
    }

    #[test]
    fn latest_pause_fills_the_window() {
        let a = two_pauses();
        let cut = |at| plan_chunks(&a, 10 * SAMPLE_RATE, WHISPER_SILENCE_DB, at)[0].end as f32 / SAMPLE_RATE as f32;
        let quietest = cut(CutAt::Quietest);
        let latest = cut(CutAt::LatestPause);
        assert!((6.5..7.0).contains(&quietest), "quietest cut at {quietest}");
        // The second pause is a little noisier than the first, but still a pause.
        assert!(latest > 8.5 && latest < 9.4, "latest pause cut at {latest}");
    }

    #[test]
    fn latest_pause_never_cuts_speech() {
        // One pause at 6.5 s, then speech to the end of the window.
        let mut a = tone(6.5, 0.3);
        a.extend(vec![0.0; SAMPLE_RATE / 2]);
        a.extend(tone(6.0, 0.3));
        let end = plan_chunks(&a, 10 * SAMPLE_RATE, WHISPER_SILENCE_DB, CutAt::LatestPause)[0].end;
        let cut = end as f32 / SAMPLE_RATE as f32;
        assert!((6.5..7.0).contains(&cut), "cut at {cut}");
    }

    #[test]
    fn chunks_cover_long_audio_within_the_limit() {
        let a = tone(61.3, 0.3);
        let chunks = plan_chunks(&a, WHISPER_CHUNK, WHISPER_SILENCE_DB, CutAt::Quietest);
        assert_eq!(chunks[0].start, 0);
        assert_eq!(chunks.last().unwrap().end, a.len());
        for w in chunks.windows(2) {
            assert_eq!(w[0].end, w[1].start);
        }
        assert!(
            chunks
                .iter()
                .all(|c| c.end - c.start <= WHISPER_CHUNK && c.end > c.start)
        );
    }

    #[test]
    fn silence_is_flagged() {
        let mut a = vec![0.0; 3 * SAMPLE_RATE];
        a.extend(tone(1.0, 1e-5));
        assert!(plan_chunks(&a, WHISPER_CHUNK, WHISPER_SILENCE_DB, CutAt::Quietest)[0].silent);
        assert!(!plan_chunks(&tone(1.0, 0.1), WHISPER_CHUNK, WHISPER_SILENCE_DB, CutAt::Quietest)[0].silent);
    }

    #[test]
    fn degenerate_text() {
        for t in [
            "par par par par par",
            "et puis et puis et puis et puis",
            "micr-m-m-m-m-m-m",
            "? ? ? ? ? ? ?",
            "Oui. Oui. Oui. Oui.",
        ] {
            assert!(is_degenerate(t), "{t}");
        }
        for t in [
            "Bonjour, comment ça va aujourd'hui ?",
            "un million, 1000000 euros",
            "non non non",
            "",
        ] {
            assert!(!is_degenerate(t), "{t}");
        }
    }

    fn seg(start: f32, end: f32, text: &str) -> Segment {
        Segment {
            start,
            end,
            text: text.into(),
        }
    }

    #[test]
    fn transcribe_offsets_retries_and_reports() {
        let mut a = tone(5.0, 0.3);
        a.extend(vec![0.0; SAMPLE_RATE]);
        a.extend(tone(5.0, 0.3));
        let mut calls = Vec::new();
        let mut events = Vec::new();
        let segs = transcribe(
            &a,
            WHISPER_CHUNK,
            WHISPER_SILENCE_DB,
            CutAt::Quietest,
            1.0,
            &mut |ev| {
                events.push(match ev {
                    AsrEvent::Segment(s) => format!("seg {:.1} {}", s.start, s.text),
                    AsrEvent::Progress(p) => format!("progress {p:.2}"),
                });
                ControlFlow::Continue(())
            },
            |audio, penalty| {
                calls.push((audio.len(), penalty));
                Ok(match (calls.len(), penalty) {
                    (1, None) => vec![seg(0.5, 99.0, " hello "), seg(1.0, 2.0, "  ")],
                    (2, None) => vec![seg(0.0, 1.0, "la la la la la")],
                    _ => vec![seg(0.0, 1.0, "fixed")],
                })
            },
        )
        .unwrap();
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[2].1, Some(RETRY_PENALTY));
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].text, "hello");
        assert!(segs[0].end <= segs[1].start + 1e-3, "end clamped to its chunk");
        assert!(segs[1].start > 5.0);
        assert_eq!(segs[1].text, "fixed");
        assert_eq!(events.last().unwrap(), "progress 1.00");
    }

    #[test]
    fn transcribe_skips_silence_and_aborts() {
        let silent = vec![0.0; 3 * SAMPLE_RATE];
        let segs = transcribe(
            &silent,
            WHISPER_CHUNK,
            WHISPER_SILENCE_DB,
            CutAt::Quietest,
            1.0,
            &mut |_| ControlFlow::Continue(()),
            |_, _| panic!("silence must not reach the model"),
        )
        .unwrap();
        assert!(segs.is_empty());

        let speech = tone(20.0, 0.3);
        let mut calls = 0;
        let r = transcribe(
            &speech,
            WHISPER_CHUNK,
            WHISPER_SILENCE_DB,
            CutAt::Quietest,
            1.0,
            &mut |ev| match ev {
                AsrEvent::Progress(_) => ControlFlow::Break(()),
                _ => ControlFlow::Continue(()),
            },
            |_, _| {
                calls += 1;
                Ok(vec![])
            },
        );
        assert_eq!(r, Err(Error::Aborted));
        assert_eq!(calls, 1);
    }
}
