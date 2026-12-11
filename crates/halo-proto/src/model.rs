use serde::{Deserialize, Serialize};

/// What a model does; decides which backend trait opens it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelKind {
    Asr,
    Llm,
    Vlm,
    Detect,
    Face,
    Embed,
    Classify,
    Pose,
}

impl ModelKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Asr => "asr",
            Self::Llm => "llm",
            Self::Vlm => "vlm",
            Self::Detect => "detect",
            Self::Face => "face",
            Self::Embed => "embed",
            Self::Classify => "classify",
            Self::Pose => "pose",
        }
    }

    /// Text generation models (chat endpoints, 2048-token context).
    pub fn is_generative(self) -> bool {
        matches!(self, Self::Llm | Self::Vlm)
    }

    /// Models of HailoRT's GenAI API (Speech2Text, LLM, VLM).
    pub fn is_genai(self) -> bool {
        matches!(self, Self::Asr | Self::Llm | Self::Vlm)
    }

    /// Classic vision nets opened through the InferModel API.
    pub fn is_vision_net(self) -> bool {
        matches!(
            self,
            Self::Detect | Self::Face | Self::Embed | Self::Classify | Self::Pose
        )
    }
}

impl std::fmt::Display for ModelKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.pad(self.as_str())
    }
}

/// Lifecycle of one catalog model. Serialized with a `state` tag:
/// `{"state":"downloading","progress":0.4}`, `{"state":"error","msg":"…"}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "lowercase")]
pub enum ModelState {
    /// HEF file not on disk.
    Absent,
    /// Being pulled; `progress` in 0..=1.
    Downloading {
        progress: f32,
    },
    /// On disk, not on the device.
    Unloaded,
    Loading,
    /// Loaded and idle.
    Ready,
    /// Loaded and running a request.
    Busy,
    Unloading,
    Error {
        msg: String,
    },
}

impl ModelState {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Absent => "absent",
            Self::Downloading { .. } => "downloading",
            Self::Unloaded => "unloaded",
            Self::Loading => "loading",
            Self::Ready => "ready",
            Self::Busy => "busy",
            Self::Unloading => "unloading",
            Self::Error { .. } => "error",
        }
    }

    /// Resident on the device (ready or busy).
    pub fn is_loaded(&self) -> bool {
        matches!(self, Self::Ready | Self::Busy)
    }
}

/// One catalog entry as the server reports it. `state` is flattened, so the
/// JSON reads `{"id":…,"kind":"asr","state":"ready",…}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub kind: ModelKind,
    #[serde(flatten)]
    pub state: ModelState,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub pinned: bool,
    /// Host RAM the RAM guard reserves while the model loads (its load
    /// peak), in MB. A loaded model needs far less.
    #[serde(default)]
    pub host_mb: u64,
    /// Device memory the model takes once loaded, in MB: the catalog's
    /// figure or an estimate from its HEF sizes. The device budget reserves
    /// it for the load.
    #[serde(default)]
    pub device_mb: u64,
    /// Network groups ("core ops") the model configures on the device; the
    /// device has 26, shared by every process.
    #[serde(default)]
    pub network_groups: u32,
    /// Token context of llm/vlm models.
    #[serde(default)]
    pub context_length: Option<u32>,
    #[serde(default)]
    pub last_used: Option<u64>,
    #[serde(default)]
    pub loaded_since: Option<u64>,
    /// Requests waiting in this model's FIFO (not counting the running one).
    #[serde(default)]
    pub queue_len: u32,
    /// Generation speed of the last finished llm/vlm request.
    #[serde(default)]
    pub tok_per_s: Option<f32>,
}

impl ModelInfo {
    pub fn new(id: impl Into<String>, kind: ModelKind, state: ModelState) -> Self {
        Self {
            id: id.into(),
            kind,
            state,
            aliases: Vec::new(),
            pinned: false,
            host_mb: 0,
            device_mb: 0,
            network_groups: 0,
            context_length: None,
            last_used: None,
            loaded_since: None,
            queue_len: 0,
            tok_per_s: None,
        }
    }
}

/// Answer of `POST /halo/models/{id}/load|unload|pull` and
/// `POST /halo/requests/{id}/abort`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionResponse {
    pub ok: bool,
    #[serde(default)]
    pub message: String,
    #[serde(default)]
    pub model: Option<ModelInfo>,
    /// The action needs a fresh halod (unloading an ASR/LLM/VLM): halod
    /// restarts once its running requests are done (HTTP 202).
    #[serde(default)]
    pub restarting: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::round_trip;

    #[test]
    fn state_is_flattened_into_model_info() {
        let mut m = ModelInfo::new(
            "whisper-small",
            ModelKind::Asr,
            ModelState::Downloading { progress: 0.5 },
        );
        m.aliases = vec!["whisper-1".into()];
        let v = serde_json::to_value(&m).unwrap();
        assert_eq!(v["state"], "downloading");
        assert_eq!(v["progress"], 0.5);
        assert_eq!(v["kind"], "asr");
        round_trip(&m);
    }

    #[test]
    fn every_state_round_trips() {
        for state in [
            ModelState::Absent,
            ModelState::Downloading { progress: 0.25 },
            ModelState::Unloaded,
            ModelState::Loading,
            ModelState::Ready,
            ModelState::Busy,
            ModelState::Unloading,
            ModelState::Error { msg: "boom".into() },
        ] {
            let m = ModelInfo::new("m", ModelKind::Llm, state.clone());
            assert_eq!(round_trip(&m).state.name(), state.name());
        }
    }

    #[test]
    fn missing_optional_fields_default() {
        let m: ModelInfo = serde_json::from_str(r#"{"id":"x","kind":"detect","state":"ready"}"#).unwrap();
        assert_eq!(m.state, ModelState::Ready);
        assert_eq!(m.queue_len, 0);
        assert!(m.last_used.is_none());
    }
}
