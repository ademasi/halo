//! Server config, `$XDG_CONFIG_HOME/halod/config.json`. Unknown keys are
//! ignored; missing keys take the defaults below.

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Context;
use halo_proto::ModelKind;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub listen: String,
    pub token: String,
    /// Base for relative `hef` paths and target of pulls.
    pub models_dir: PathBuf,
    /// Never load a model if it would leave less host RAM than this.
    pub min_free_mb: u64,
    /// Idle time after which a vision net is unloaded; 0 = never.
    pub vision_idle_unload_s: u64,
    /// ASR/LLM/VLM models are never unloaded inside a running halod (see
    /// `manager::recycle`): once every loaded one has been idle this long and
    /// no request is running, halod restarts with nothing loaded; 0 = never.
    pub genai_idle_recycle_s: u64,
    pub default_chat: String,
    pub default_vlm: String,
    pub default_asr: String,
    /// System prompt for chat requests that bring none; "" = none. Without
    /// one, Qwen3-VL-2B tends to answer image questions in Chinese.
    pub default_system_prompt: String,
    pub models: Vec<ModelSpec>,
}

/// The built-in `default_system_prompt`.
pub const DEFAULT_SYSTEM_PROMPT: &str = "You are a helpful assistant. Answer in the language of the user's question; \
if unsure, answer in English. Be concise.";

/// One catalog entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub id: String,
    pub kind: ModelKind,
    /// Absolute, `~/`-relative, or relative to `models_dir`.
    pub hef: PathBuf,
    /// Where `pull` downloads the HEF from.
    #[serde(default)]
    pub url: Option<String>,
    /// Loaded at start and never unloaded for idleness or to make room.
    #[serde(default)]
    pub pinned: bool,
    /// Host RAM needed while loading the model, in MB (the RAM guard checks
    /// it; a loaded model needs far less). Default: [`STREAMED_HEF_MB`] for
    /// llm/vlm, else the HEF size + 100 MB.
    #[serde(default)]
    pub host_mb: Option<u64>,
    /// Device memory the model takes, in MB, for the dashboard's estimate.
    /// Default: HEF size × 1.1 + 30 MB (measured with `hailortcli monitor`:
    /// Whisper-Small 439, Qwen2.5-1.5B 2496, Qwen2-VL-2B 3326).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_mb: Option<u64>,
    #[serde(default)]
    pub aliases: Vec<String>,
}

impl ModelSpec {
    pub fn new(id: &str, kind: ModelKind, hef: &str) -> Self {
        Self {
            id: id.into(),
            kind,
            hef: hef.into(),
            url: None,
            pinned: false,
            host_mb: None,
            device_mb: None,
            aliases: Vec::new(),
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("/"));
        Self {
            listen: "0.0.0.0:8840".into(),
            token: String::new(),
            models_dir: home.join("hailo/models"),
            min_free_mb: 600,
            vision_idle_unload_s: 120,
            genai_idle_recycle_s: 600,
            default_chat: "qwen3-vl-2b".into(),
            default_vlm: "qwen3-vl-2b".into(),
            default_asr: "whisper-small".into(),
            default_system_prompt: DEFAULT_SYSTEM_PROMPT.into(),
            models: seed_catalog(),
        }
    }
}

/// GenAI HEFs (names from hailo_model_zoo_genai `docs/MODELS.rst`).
const GENAI_URL: &str = "https://dev-public.hailo.ai/v5.4.0/blob/";
/// Classic vision HEFs from the Hailo model zoo.
const ZOO_URL: &str = "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.4.0/hailo10h/";

/// Host RAM to load an llm/vlm. HailoRT streams their HEFs to the device in
/// 64 MB chunks: one process loading Whisper-Small, Qwen2.5-1.5B (2.4 GB HEF)
/// and Qwen2-VL-2B (3.2 GB) peaked at 432 MB RSS (measured on a CM5 + Hailo-10H, 2026-10).
pub const STREAMED_HEF_MB: u64 = 400;

/// The built-in catalog (docs/design.md). Whisper and vision HEFs are read whole
/// while loading (Whisper-Small: 425 MB peak RSS), so their `host_mb` is the
/// HEF size (ranged GET against the URLs below, 2026-10-10) + 100 MB.
/// Qwen3-VL-2B is the one default language model, for text and images;
/// qwen3-1.7b is there to be asked for by name. A classify net (e.g.
/// resnet_v1_18) can be added in the config; none ships by default.
fn seed_catalog() -> Vec<ModelSpec> {
    use ModelKind::*;
    let genai = [
        ("whisper-small", Asr, "Whisper-Small", 490),
        ("whisper-base", Asr, "Whisper-Base", 225),
        ("whisper-tiny", Asr, "Whisper-Tiny", 175),
        ("qwen3-vl-2b", Vlm, "Qwen3-VL-2B-Instruct", STREAMED_HEF_MB),
        ("qwen3-1.7b", Llm, "Qwen3-1.7B-Instruct", STREAMED_HEF_MB),
    ];
    let zoo = [
        ("yolov11s", Detect, 116),
        ("yolov8n", Detect, 107),
        ("yolov8s_pose", Pose, 114),
        ("yolov8m_pose", Pose, 129),
        ("scrfd_10g", Face, 105),
        ("arcface_mobilefacenet", Embed, 103),
    ];
    let genai = genai.into_iter().map(|(id, kind, name, mb)| {
        let mut m = ModelSpec::new(id, kind, &format!("{name}.hef"));
        m.url = Some(format!("{GENAI_URL}{name}.hef"));
        m.host_mb = Some(mb);
        if !name.eq_ignore_ascii_case(id) {
            m.aliases = vec![name.into()];
        }
        if id == "whisper-small" {
            // The names OpenAI clients and flm-transcribe send.
            m.aliases = vec!["whisper-1".into(), "whisper-v3".into()];
        }
        m
    });
    let zoo = zoo.into_iter().map(|(id, kind, mb)| {
        let mut m = ModelSpec::new(id, kind, &format!("{id}.hef"));
        m.url = Some(format!("{ZOO_URL}{id}.hef"));
        m.host_mb = Some(mb);
        m
    });
    genai.chain(zoo).collect()
}

impl Config {
    pub fn default_path() -> PathBuf {
        dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("halod/config.json")
    }

    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let cfg: Self = serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        cfg.validate().with_context(|| format!("checking {}", path.display()))?;
        Ok(cfg)
    }

    /// Model ids and aliases must be unique (case-insensitively).
    pub fn validate(&self) -> anyhow::Result<()> {
        let mut names = std::collections::HashSet::new();
        for m in &self.models {
            for name in std::iter::once(&m.id).chain(&m.aliases) {
                anyhow::ensure!(
                    names.insert(name.to_ascii_lowercase()),
                    "model name \"{name}\" is used twice"
                );
            }
        }
        Ok(())
    }

    /// Defaults that point nowhere useful; the server still starts.
    pub fn warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (key, id, kinds) in [
            (
                "default_chat",
                &self.default_chat,
                &[ModelKind::Llm, ModelKind::Vlm][..],
            ),
            ("default_vlm", &self.default_vlm, &[ModelKind::Vlm]),
            ("default_asr", &self.default_asr, &[ModelKind::Asr]),
        ] {
            match self.model(id) {
                None => out.push(format!("{key} \"{id}\" is not in the catalog")),
                Some(m) if !kinds.contains(&m.kind) => out.push(format!("{key} \"{id}\" is a {} model", m.kind)),
                Some(_) => {}
            }
        }
        out
    }

    pub fn model(&self, id: &str) -> Option<&ModelSpec> {
        self.models.iter().find(|m| m.id == id)
    }

    /// Where a model's HEF lives on disk.
    pub fn hef_path(&self, spec: &ModelSpec) -> PathBuf {
        let hef = &spec.hef;
        if let Ok(rest) = hef.strip_prefix("~") {
            return dirs::home_dir().unwrap_or_default().join(rest);
        }
        if hef.is_absolute() {
            hef.clone()
        } else {
            self.models_dir.join(hef)
        }
    }

    /// How long a vision net may sit idle before it is unloaded.
    pub fn vision_idle_unload(&self) -> Option<Duration> {
        let secs = self.vision_idle_unload_s;
        (secs > 0).then(|| Duration::from_secs(secs))
    }

    /// How long every loaded ASR/LLM/VLM must sit idle before halod
    /// restarts to free the device.
    pub fn genai_idle_recycle(&self) -> Option<Duration> {
        let secs = self.genai_idle_recycle_s;
        (secs > 0).then(|| Duration::from_secs(secs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_file_takes_defaults_and_ignores_unknown_keys() {
        let c: Config =
            serde_json::from_str(r#"{"token":"t","whatever":1,"models":[{"id":"m","kind":"llm","hef":"m.hef"}]}"#)
                .unwrap();
        assert_eq!(c.token, "t");
        assert_eq!(c.listen, "0.0.0.0:8840");
        assert_eq!(c.models.len(), 1);
        assert_eq!(c.hef_path(&c.models[0]), c.models_dir.join("m.hef"));
        let home = ModelSpec::new("h", ModelKind::Asr, "~/x.hef");
        assert_eq!(c.hef_path(&home), dirs::home_dir().unwrap().join("x.hef"));
    }

    #[test]
    fn defaults_reference_catalog_models() {
        let c = Config::default();
        c.validate().unwrap();
        assert!(c.warnings().is_empty());
        for id in [&c.default_chat, &c.default_vlm, &c.default_asr] {
            assert!(c.model(id).is_some(), "{id}");
        }
    }

    #[test]
    fn seed_catalog_matches_the_spec() {
        let c = Config::default();
        let ids: Vec<&str> = c.models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "whisper-small",
                "whisper-base",
                "whisper-tiny",
                "qwen3-vl-2b",
                "qwen3-1.7b",
                "yolov11s",
                "yolov8n",
                "yolov8s_pose",
                "yolov8m_pose",
                "scrfd_10g",
                "arcface_mobilefacenet",
            ]
        );
        assert!(c.models.iter().all(|m| !m.pinned), "nothing loads at start");
        assert_eq!(
            (c.default_chat.as_str(), c.default_vlm.as_str()),
            ("qwen3-vl-2b", "qwen3-vl-2b")
        );
        assert!(c.models.iter().all(|m| m.url.is_some() && m.host_mb.is_some()));
        let small = c.model("whisper-small").unwrap();
        assert_eq!(c.hef_path(small), c.models_dir.join("Whisper-Small.hef"));
        assert_eq!(
            small.url.as_deref(),
            Some("https://dev-public.hailo.ai/v5.4.0/blob/Whisper-Small.hef")
        );
    }

    #[test]
    fn example_config_is_the_seed_catalog() {
        let text = include_str!("../../../config.example.json");
        let example: Config = serde_json::from_str(text).unwrap();
        example.validate().unwrap();
        let seed = Config::default();
        assert_eq!(example.models, seed.models);
        assert_eq!(
            (&example.default_chat, &example.default_vlm, &example.default_asr),
            (&seed.default_chat, &seed.default_vlm, &seed.default_asr)
        );
    }

    #[test]
    fn validate_rejects_duplicates_and_bad_defaults() {
        let mut c = Config::default();
        c.models[1].aliases.push("WHISPER-SMALL".into());
        assert!(c.validate().unwrap_err().to_string().contains("twice"));
        let c = Config {
            default_asr: "yolov8n".into(),
            default_chat: "missing".into(),
            ..Config::default()
        };
        assert_eq!(c.warnings().len(), 2);
        c.validate().unwrap();
    }

    #[test]
    fn idle_timeouts() {
        let c = Config {
            vision_idle_unload_s: 0,
            ..Config::default()
        };
        assert_eq!(c.vision_idle_unload(), None);
        assert_eq!(c.genai_idle_recycle(), Some(Duration::from_secs(600)));
        // Keys of older configs are ignored.
        let old: Config = serde_json::from_str(r#"{"llm_idle_unload_s":5,"device_budget_mb":1}"#).unwrap();
        assert_eq!(old.genai_idle_recycle_s, 600);
    }
}
