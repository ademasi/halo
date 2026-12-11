use serde::{Deserialize, Serialize};

use crate::ModelKind;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RequestState {
    Queued,
    Running,
    Done,
    Failed,
    Aborted,
}

impl RequestState {
    pub fn is_finished(self) -> bool {
        matches!(self, Self::Done | Self::Failed | Self::Aborted)
    }
}

/// One request as the dashboard sees it. The server keeps the last 200.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestRecord {
    pub id: String,
    pub kind: ModelKind,
    pub model: String,
    /// Client address, `ip:port`; `wyoming ip:port` for a Wyoming client.
    pub peer: String,
    pub started_at: u64,
    #[serde(default)]
    pub finished_at: Option<u64>,
    pub state: RequestState,
    /// 0..=1 when known (transcription); None for chat.
    #[serde(default)]
    pub progress: Option<f32>,
    #[serde(default)]
    pub prompt_tokens: Option<u32>,
    #[serde(default)]
    pub completion_tokens: Option<u32>,
    #[serde(default)]
    pub tok_per_s: Option<f32>,
    /// Audio duration in seconds (transcription).
    #[serde(default)]
    pub audio_s: Option<f32>,
    /// Real-time factor, processing time / audio time.
    #[serde(default)]
    pub rtf: Option<f32>,
    #[serde(default)]
    pub error: Option<String>,
}

impl RequestRecord {
    pub fn new(id: impl Into<String>, kind: ModelKind, model: impl Into<String>, peer: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            kind,
            model: model.into(),
            peer: peer.into(),
            started_at: crate::now_ms(),
            finished_at: None,
            state: RequestState::Queued,
            progress: None,
            prompt_tokens: None,
            completion_tokens: None,
            tok_per_s: None,
            audio_s: None,
            rtf: None,
            error: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::round_trip;

    #[test]
    fn record_round_trips() {
        let mut r = RequestRecord::new("req_1", ModelKind::Asr, "whisper-small", "192.0.2.10:5555");
        r.state = RequestState::Running;
        r.progress = Some(0.45);
        r.audio_s = Some(3725.0);
        let v = serde_json::to_value(&r).unwrap();
        assert_eq!(v["state"], "running");
        assert_eq!(v["kind"], "asr");
        round_trip(&r);
    }
}
