use serde::{Deserialize, Serialize};

/// One transcribed span. Times in seconds from the start of the audio.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub start: f32,
    pub end: f32,
    pub text: String,
}

/// OpenAI `verbose_json` segment; also the payload of each streamed SSE
/// event of `POST /v1/audio/transcriptions` with `stream=true` (flm-transcribe
/// reads `start`, `end`, `text`). The extra fields keep the OpenAI SDK happy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionSegment {
    pub id: u32,
    #[serde(default)]
    pub seek: u32,
    pub start: f32,
    pub end: f32,
    pub text: String,
    #[serde(default)]
    pub tokens: Vec<u32>,
    #[serde(default)]
    pub temperature: f32,
    #[serde(default)]
    pub avg_logprob: f32,
    #[serde(default)]
    pub compression_ratio: f32,
    #[serde(default)]
    pub no_speech_prob: f32,
}

impl TranscriptionSegment {
    pub fn new(id: u32, seg: &Segment) -> Self {
        Self {
            id,
            seek: 0,
            start: seg.start,
            end: seg.end,
            text: seg.text.clone(),
            tokens: Vec::new(),
            temperature: 0.0,
            avg_logprob: 0.0,
            compression_ratio: 1.0,
            no_speech_prob: 0.0,
        }
    }
}

/// `response_format=json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Transcription {
    pub text: String,
}

/// `response_format=verbose_json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionVerbose {
    /// "transcribe" or "translate".
    pub task: String,
    /// ISO-639-1 code as requested, or "auto".
    pub language: String,
    /// Audio duration in seconds.
    pub duration: f32,
    pub text: String,
    pub segments: Vec<TranscriptionSegment>,
}

impl TranscriptionVerbose {
    pub fn new(task: &str, language: &str, duration: f32, segments: &[Segment]) -> Self {
        Self {
            task: task.into(),
            language: language.into(),
            duration,
            text: join_text(segments),
            segments: segments
                .iter()
                .enumerate()
                .map(|(i, s)| TranscriptionSegment::new(i as u32, s))
                .collect(),
        }
    }
}

/// Either JSON response shape; parses whichever the server sent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TranscriptionResponse {
    Verbose(TranscriptionVerbose),
    Json(Transcription),
}

impl TranscriptionResponse {
    pub fn text(&self) -> &str {
        match self {
            Self::Verbose(v) => &v.text,
            Self::Json(j) => &j.text,
        }
    }
}

/// Segment texts, trimmed and joined with single spaces.
pub fn join_text(segments: &[Segment]) -> String {
    let parts: Vec<&str> = segments
        .iter()
        .map(|s| s.text.trim())
        .filter(|t| !t.is_empty())
        .collect();
    parts.join(" ")
}

/// `HH:MM:SS,mmm` (SRT) or `HH:MM:SS.mmm` (VTT).
pub fn timestamp(seconds: f32, decimal: char) -> String {
    let ms = (seconds.max(0.0) as f64 * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02}{decimal}{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

pub fn to_srt(segments: &[Segment]) -> String {
    let mut out = String::new();
    for (i, s) in segments.iter().filter(|s| !s.text.trim().is_empty()).enumerate() {
        out += &format!(
            "{}\n{} --> {}\n{}\n\n",
            i + 1,
            timestamp(s.start, ','),
            timestamp(s.end, ','),
            s.text.trim()
        );
    }
    out
}

pub fn to_vtt(segments: &[Segment]) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for s in segments.iter().filter(|s| !s.text.trim().is_empty()) {
        out += &format!(
            "{} --> {}\n{}\n\n",
            timestamp(s.start, '.'),
            timestamp(s.end, '.'),
            s.text.trim()
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::round_trip;

    fn segs() -> Vec<Segment> {
        vec![
            Segment {
                start: 0.0,
                end: 2.5,
                text: " Bonjour".into(),
            },
            Segment {
                start: 3661.25,
                end: 3662.0,
                text: "tout le monde ".into(),
            },
        ]
    }

    #[test]
    fn verbose_round_trips_and_parses_as_verbose() {
        let v = TranscriptionVerbose::new("transcribe", "fr", 3662.0, &segs());
        assert_eq!(v.text, "Bonjour tout le monde");
        let json = serde_json::to_string(&v).unwrap();
        let parsed: TranscriptionResponse = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, TranscriptionResponse::Verbose(v));
        let plain: TranscriptionResponse = serde_json::from_str(r#"{"text":"hi"}"#).unwrap();
        assert_eq!(plain.text(), "hi");
    }

    #[test]
    fn segment_round_trips() {
        round_trip(&segs()[0]);
        round_trip(&TranscriptionSegment::new(3, &segs()[1]));
    }

    #[test]
    fn subtitles() {
        let srt = to_srt(&segs());
        assert!(srt.starts_with("1\n00:00:00,000 --> 00:00:02,500\nBonjour\n\n2\n01:01:01,250"));
        assert!(to_vtt(&segs()).contains("01:01:01.250 --> 01:01:02.000\ntout le monde"));
    }
}
