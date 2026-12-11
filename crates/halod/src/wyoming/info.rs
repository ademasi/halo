//! The `info` answer to `describe`: one `asr` program, halod, whose models
//! are the catalog's asr models, the default one first.

use halo_hailo::AsrFamily;
use halo_proto::{ModelInfo, ModelKind, ModelState};
use serde_json::{Value, json};

use super::event::Event;
use crate::config::Config;

/// The program's name in `info`: Home Assistant names its speech-to-text
/// entity and config entry after it.
pub const PROGRAM: &str = "halod";
const PROGRAM_URL: &str = "https://github.com/ademasi/halo";

/// What `info` says about one asr model; read from the files once.
#[derive(Debug, Clone, PartialEq)]
pub struct AsrEntry {
    pub id: String,
    pub family: AsrFamily,
    pub languages: Vec<String>,
}

/// The catalog's asr models, `default` first, then in catalog order.
pub fn asr_entries(cfg: &Config, default: &str) -> Vec<AsrEntry> {
    let mut specs: Vec<_> = cfg.models.iter().filter(|m| m.kind == ModelKind::Asr).collect();
    specs.sort_by_key(|m| m.id != default);
    specs
        .into_iter()
        .map(|m| {
            let path = cfg.hef_path(m);
            AsrEntry {
                id: m.id.clone(),
                family: halo_hailo::asr_family(&path),
                languages: halo_hailo::asr_languages(&path),
            }
        })
        .collect()
}

/// (author, URL, architecture) of a family.
fn about(family: AsrFamily) -> (&'static str, &'static str, &'static str) {
    match family {
        AsrFamily::Whisper => ("OpenAI", "https://github.com/openai/whisper", "Whisper"),
        AsrFamily::Cohere => ("Cohere Labs", "https://huggingface.co/CohereLabs", "Cohere Transcribe"),
        AsrFamily::Parakeet => (
            "NVIDIA",
            "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3",
            "Parakeet TDT",
        ),
    }
}

/// The `info` event. A model counts as installed when its files are on
/// disk (`models` is the manager's current view).
pub fn info(entries: &[AsrEntry], models: &[ModelInfo]) -> Event {
    let version = env!("CARGO_PKG_VERSION");
    let installed = |id: &str| {
        models
            .iter()
            .find(|m| m.id == id)
            .is_some_and(|m| !matches!(m.state, ModelState::Absent | ModelState::Downloading { .. }))
    };
    let asr_models: Vec<Value> = entries
        .iter()
        .map(|e| {
            let (author, url, arch) = about(e.family);
            json!({
                "name": e.id,
                "attribution": {"name": author, "url": url},
                "installed": installed(&e.id),
                "description": format!("{arch} on the Hailo-10H"),
                "version": version,
                "languages": e.languages,
            })
        })
        .collect();
    let program = json!({
        "name": PROGRAM,
        "attribution": {"name": "halo", "url": PROGRAM_URL},
        "installed": true,
        "description": "Speech-to-text on the Hailo-10H (halod)",
        "version": version,
        "models": asr_models,
        "supports_transcript_streaming": true,
        "requires_external_vad": true,
        "prefers_auto_gain_enabled": true,
        "prefers_noise_reduction_enabled": true,
    });
    Event::with_data(
        "info",
        json!({
            "asr": [program],
            "tts": [],
            "handle": [],
            "intent": [],
            "wake": [],
            "mic": [],
            "snd": [],
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_model_first_and_installed_flags() {
        let cfg = Config::default();
        let entries = asr_entries(&cfg, "whisper-base");
        let ids: Vec<&str> = entries.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, ["whisper-base", "whisper-small", "whisper-tiny"]);
        assert!(
            entries
                .iter()
                .all(|e| e.family == AsrFamily::Whisper && e.languages.len() == 99)
        );

        let mut models = vec![
            ModelInfo::new("whisper-base", ModelKind::Asr, ModelState::Ready),
            ModelInfo::new("whisper-small", ModelKind::Asr, ModelState::Absent),
        ];
        models.push(ModelInfo::new("whisper-tiny", ModelKind::Asr, ModelState::Unloaded));
        let ev = info(&entries, &models);
        assert_eq!(ev.kind, "info");
        let program = &ev.data["asr"][0];
        assert_eq!(program["name"], "halod");
        assert_eq!(program["supports_transcript_streaming"], true);
        let installed: Vec<&Value> = program["models"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| &m["installed"])
            .collect();
        assert_eq!(installed, [&json!(true), &json!(false), &json!(true)]);
        assert_eq!(program["models"][0]["attribution"]["name"], "OpenAI");
        assert_eq!(ev.data["tts"], json!([]));
    }
}
