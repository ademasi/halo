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
    /// GenAI models (Whisper, LLM, VLM) are never unloaded inside a running
    /// halod (see `manager::recycle`): once every loaded one has been idle
    /// this long and no request is running, halod restarts with nothing
    /// loaded; 0 = never. An ASR model made of classic nets (a manifest:
    /// Cohere, Parakeet) is unloaded on its own after this long idle.
    pub genai_idle_recycle_s: u64,
    /// Network groups ("core ops") the device configures at most, shared by
    /// every process on it (HailoRT 5.5: 26). A load that would go over
    /// makes room or is refused (see `manager::budget`).
    pub device_network_groups: u32,
    /// Network groups left to other processes on the device.
    pub network_group_reserve: u32,
    /// Device memory in MB; 0 = the device's own reading (7221 on the
    /// Hailo-10H), else its nominal size.
    pub device_mem_mb: u64,
    /// Device memory a load must leave free, in MB: loaded models grow a
    /// little once they run (Qwen3-VL-2B: +210 MB after its first chat).
    pub device_mem_reserve_mb: u64,
    pub default_chat: String,
    pub default_vlm: String,
    pub default_asr: String,
    /// System prompt for chat requests that bring none; "" = none. Without
    /// one, Qwen3-VL-2B tends to answer image questions in Chinese.
    pub default_system_prompt: String,
    pub models: Vec<ModelSpec>,
    /// Wyoming speech-to-text server (Home Assistant's Assist); None = off.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wyoming: Option<WyomingConfig>,
}

/// The `wyoming` section. Wyoming has no authentication: anyone who reaches
/// `listen` can transcribe, so it defaults to loopback.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WyomingConfig {
    pub listen: String,
    /// ASR model for requests that name no catalog asr model; "" =
    /// `default_asr`.
    pub model: String,
}

/// Default `wyoming.listen`: Wyoming's usual ASR port, loopback only.
pub const WYOMING_LISTEN: &str = "127.0.0.1:10300";

impl Default for WyomingConfig {
    fn default() -> Self {
        Self {
            listen: WYOMING_LISTEN.into(),
            model: String::new(),
        }
    }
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
    /// Device memory the model takes, in MB: what the device budget
    /// reserves for its load, and the dashboard's estimate. Default: its
    /// HEFs' size × 1.1 + 30 MB (measured with `hailortcli monitor`:
    /// Whisper-Small 439, Qwen2.5-1.5B 2496, Qwen2-VL-2B 3326; it falls
    /// short for Qwen3-VL-2B, ~3800-4000, and Parakeet, 1615).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_mb: Option<u64>,
    /// Network groups the model configures on the device. Default: counted
    /// in its HEFs (Whisper 2, Qwen3-VL-2B 3, Qwen3-1.7B 2, a vision net 1,
    /// a manifest model one per net).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub network_groups: Option<u32>,
    /// Vision nets: requests the net works on at once, each on its own
    /// thread with its own device buffers (a lane), so the chip computes one
    /// frame while the host letterboxes the next and decodes the last.
    /// Default [`DEFAULT_CONCURRENCY`]; 1 = one at a time. GenAI models
    /// always run one request at a time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency: Option<u32>,
    /// Vision nets: HailoRT batch size. Default: HailoRT's (1 for
    /// multi-context nets such as the YOLOs). Above 1 the scheduler runs up
    /// to that many queued frames through each context before switching;
    /// it needs `concurrency` at least as high to have them queued.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<u16>,
    /// Detect nets: HailoRT's NMS score threshold (0..=1). Candidates under
    /// it never leave the NMS, so it is a floor under a request's
    /// `threshold`. Default: the HEF's (0.2 for the model zoo YOLOs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nms_score_threshold: Option<f32>,
    /// Detect nets: NMS IoU threshold (0..=1). Default: the HEF's (0.7).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nms_iou_threshold: Option<f32>,
    /// Detect nets: boxes NMS keeps per class, best first. Default: the
    /// HEF's (100).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nms_max_boxes_per_class: Option<u32>,
    #[serde(default)]
    pub aliases: Vec<String>,
}

/// Default `concurrency` of a vision net. A detection spends ~22 ms in the
/// chip and its queue when run alone, of which the chip computes a third
/// (hailortcli run2: YOLOv11s ~141 frames/s), so a few frames in flight keep
/// it busy.
pub const DEFAULT_CONCURRENCY: u32 = 4;
/// Most lanes one vision net may have.
pub const MAX_CONCURRENCY: u32 = 16;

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
            network_groups: None,
            concurrency: None,
            batch_size: None,
            nms_score_threshold: None,
            nms_iou_threshold: None,
            nms_max_boxes_per_class: None,
            aliases: Vec::new(),
        }
    }

    /// Requests the model works on at once: `concurrency` for a vision net
    /// (1..=[`MAX_CONCURRENCY`]), 1 for everything else.
    pub fn lanes(&self) -> usize {
        if !self.kind.is_vision_net() {
            return 1;
        }
        self.concurrency
            .unwrap_or(DEFAULT_CONCURRENCY)
            .clamp(1, MAX_CONCURRENCY) as usize
    }

    /// The HailoRT batch size and, for a detect net, the NMS settings to
    /// open a vision net with. Values out of range keep the HEF's.
    pub fn net_options(&self) -> halo_hailo::NetOptions {
        let unit = |t: Option<f32>| t.filter(|t| (0.0..=1.0).contains(t));
        let nms = if self.kind == ModelKind::Detect {
            halo_hailo::NmsOptions {
                score_threshold: unit(self.nms_score_threshold),
                iou_threshold: unit(self.nms_iou_threshold),
                max_boxes_per_class: self.nms_max_boxes_per_class.filter(|&n| n > 0),
            }
        } else {
            halo_hailo::NmsOptions::default()
        };
        halo_hailo::NetOptions {
            batch_size: self.batch_size.filter(|&b| b > 0),
            nms,
        }
    }

    fn has_nms_settings(&self) -> bool {
        self.nms_score_threshold.is_some() || self.nms_iou_threshold.is_some() || self.nms_max_boxes_per_class.is_some()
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
            device_network_groups: halo_hailo::MAX_NETWORK_GROUPS,
            network_group_reserve: 0,
            device_mem_mb: 0,
            device_mem_reserve_mb: 256,
            default_chat: "qwen3-vl-2b".into(),
            default_vlm: "qwen3-vl-2b".into(),
            default_asr: "whisper-small".into(),
            default_system_prompt: DEFAULT_SYSTEM_PROMPT.into(),
            models: seed_catalog(),
            wyoming: None,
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
        ("yolov8m_pose", Pose, 129),
        ("yolov8s_pose", Pose, 114),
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

impl WyomingConfig {
    fn warnings(&self, cfg: &Config) -> Vec<String> {
        let mut out = Vec::new();
        if !self.model.is_empty() {
            match cfg.named(&self.model) {
                None => out.push(format!(
                    "wyoming.model \"{}\" is not in the catalog, using default_asr",
                    self.model
                )),
                Some(m) if m.kind != ModelKind::Asr => out.push(format!(
                    "wyoming.model \"{}\" is a {} model, using default_asr",
                    self.model, m.kind
                )),
                Some(_) => {}
            }
        }
        if let Ok(addr) = self.listen.parse::<std::net::SocketAddr>()
            && !addr.ip().is_loopback()
        {
            out.push(format!(
                "wyoming.listen {addr} is not loopback: Wyoming has no authentication, anyone who reaches it can transcribe"
            ));
        }
        out
    }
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
        if let Some(w) = &self.wyoming {
            out.extend(w.warnings(self));
        }
        if self.network_group_reserve >= self.device_network_groups {
            out.push(format!(
                "network_group_reserve {} leaves none of the device's {} network groups: nothing can load",
                self.network_group_reserve, self.device_network_groups
            ));
        }
        for m in &self.models {
            let id = &m.id;
            if m.network_groups == Some(0) {
                out.push(format!("{id}: network_groups 0 means counting them in the HEFs"));
            }
            if m.kind != ModelKind::Detect && m.has_nms_settings() {
                out.push(format!("{id}: the nms_* settings apply to detect nets only, ignored"));
            }
            for (key, t) in [
                ("nms_score_threshold", m.nms_score_threshold),
                ("nms_iou_threshold", m.nms_iou_threshold),
            ] {
                if let Some(t) = t.filter(|t| m.kind == ModelKind::Detect && !(0.0..=1.0).contains(t)) {
                    out.push(format!("{id}: {key} {t} is outside 0..=1, using the HEF's"));
                }
            }
            if m.kind == ModelKind::Detect && m.nms_max_boxes_per_class == Some(0) {
                out.push(format!("{id}: nms_max_boxes_per_class 0 means the HEF's"));
            }
            if !m.kind.is_vision_net() && (m.concurrency.is_some() || m.batch_size.is_some()) {
                out.push(format!(
                    "{id}: concurrency and batch_size apply to vision nets only, ignored"
                ));
                continue;
            }
            if let Some(n) = m.concurrency.filter(|n| !(1..=MAX_CONCURRENCY).contains(n)) {
                out.push(format!(
                    "{id}: concurrency {n} is outside 1..={MAX_CONCURRENCY}, using {}",
                    m.lanes()
                ));
            }
            if m.batch_size == Some(0) {
                out.push(format!("{id}: batch_size 0 means HailoRT's default"));
            }
        }
        out
    }

    pub fn model(&self, id: &str) -> Option<&ModelSpec> {
        self.models.iter().find(|m| m.id == id)
    }

    /// The model with this id or alias, case-insensitively.
    pub fn named(&self, name: &str) -> Option<&ModelSpec> {
        let name = name.trim();
        self.models
            .iter()
            .find(|m| m.id.eq_ignore_ascii_case(name) || m.aliases.iter().any(|a| a.eq_ignore_ascii_case(name)))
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

    /// How long every loaded GenAI model must sit idle before halod
    /// restarts to free the device (and a classic-net ASR model before it
    /// is unloaded, which gives its host RAM back).
    pub fn genai_idle_recycle(&self) -> Option<Duration> {
        let secs = self.genai_idle_recycle_s;
        (secs > 0).then(|| Duration::from_secs(secs))
    }

    /// Network groups halod may use: the device's minus the reserve.
    pub fn network_group_budget(&self) -> u32 {
        self.device_network_groups.saturating_sub(self.network_group_reserve)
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
                "yolov8m_pose",
                "yolov8s_pose",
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
        assert_eq!(
            (
                example.device_network_groups,
                example.network_group_reserve,
                example.device_mem_mb,
                example.device_mem_reserve_mb
            ),
            (
                seed.device_network_groups,
                seed.network_group_reserve,
                seed.device_mem_mb,
                seed.device_mem_reserve_mb
            )
        );
    }

    #[test]
    fn device_budget_settings() {
        let c = Config::default();
        assert_eq!((c.device_network_groups, c.network_group_budget()), (26, 26));
        let c: Config = serde_json::from_str(
            r#"{"network_group_reserve":2,"models":[
                {"id":"a","kind":"asr","hef":"a/cohere.json","network_groups":14,"device_mb":700},
                {"id":"z","kind":"detect","hef":"z.hef","network_groups":0}
            ]}"#,
        )
        .unwrap();
        assert_eq!(c.network_group_budget(), 24);
        assert_eq!(c.models[0].network_groups, Some(14));
        let warnings = c.warnings();
        assert!(
            warnings
                .iter()
                .any(|w| w == "z: network_groups 0 means counting them in the HEFs"),
            "{warnings:?}"
        );
        let c = Config {
            network_group_reserve: 30,
            ..Config::default()
        };
        assert_eq!(c.network_group_budget(), 0);
        assert!(c.warnings()[0].contains("nothing can load"), "{:?}", c.warnings());
        // Unset, it stays out of a written config.
        let v = serde_json::to_value(ModelSpec::new("x", ModelKind::Detect, "x.hef")).unwrap();
        assert!(v.get("network_groups").is_none(), "{v}");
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
    fn concurrency_and_batch_size() {
        let c: Config = serde_json::from_str(
            r#"{"models":[
                {"id":"d","kind":"detect","hef":"d.hef"},
                {"id":"p","kind":"pose","hef":"p.hef","concurrency":2,"batch_size":4},
                {"id":"one","kind":"detect","hef":"o.hef","concurrency":1},
                {"id":"big","kind":"face","hef":"f.hef","concurrency":99,"batch_size":0},
                {"id":"w","kind":"asr","hef":"w.hef","concurrency":4}
            ]}"#,
        )
        .unwrap();
        let lanes: Vec<usize> = c.models.iter().map(ModelSpec::lanes).collect();
        assert_eq!(lanes, [DEFAULT_CONCURRENCY as usize, 2, 1, MAX_CONCURRENCY as usize, 1]);
        let batch: Vec<Option<u16>> = c.models.iter().map(|m| m.net_options().batch_size).collect();
        assert_eq!(batch, [None, Some(4), None, None, None]);
        let warnings = c.warnings();
        assert_eq!(warnings.len(), 3 + 3, "{warnings:?}"); // three defaults point nowhere
        assert!(
            warnings.iter().any(|w| w.starts_with("big: concurrency 99")),
            "{warnings:?}"
        );
        assert!(
            warnings.iter().any(|w| w.starts_with("big: batch_size 0")),
            "{warnings:?}"
        );
        assert!(
            warnings.iter().any(|w| w.starts_with("w: concurrency and batch_size")),
            "{warnings:?}"
        );
        // Unset, they stay out of a written config.
        let v = serde_json::to_value(&c.models[0]).unwrap();
        assert!(v.get("concurrency").is_none() && v.get("batch_size").is_none(), "{v}");
    }

    #[test]
    fn nms_settings() {
        let c: Config = serde_json::from_str(
            r#"{"models":[
                {"id":"d","kind":"detect","hef":"d.hef"},
                {"id":"floor","kind":"detect","hef":"f.hef","nms_score_threshold":0.4,
                 "nms_iou_threshold":0.5,"nms_max_boxes_per_class":20},
                {"id":"bad","kind":"detect","hef":"b.hef","nms_score_threshold":1.5,
                 "nms_iou_threshold":-0.1,"nms_max_boxes_per_class":0},
                {"id":"p","kind":"pose","hef":"p.hef","nms_score_threshold":0.4}
            ]}"#,
        )
        .unwrap();
        let nms: Vec<halo_hailo::NmsOptions> = c.models.iter().map(|m| m.net_options().nms).collect();
        let set = halo_hailo::NmsOptions {
            score_threshold: Some(0.4),
            iou_threshold: Some(0.5),
            max_boxes_per_class: Some(20),
        };
        let hef = halo_hailo::NmsOptions::default();
        assert_eq!(nms, [hef, set, hef, hef]);
        let warnings: Vec<String> = c
            .warnings()
            .into_iter()
            .filter(|w| !w.starts_with("default_"))
            .collect();
        assert_eq!(
            warnings,
            [
                "bad: nms_score_threshold 1.5 is outside 0..=1, using the HEF's",
                "bad: nms_iou_threshold -0.1 is outside 0..=1, using the HEF's",
                "bad: nms_max_boxes_per_class 0 means the HEF's",
                "p: the nms_* settings apply to detect nets only, ignored",
            ]
        );
        // Unset, they stay out of a written config.
        let v = serde_json::to_value(&c.models[0]).unwrap();
        assert!(v.as_object().unwrap().keys().all(|k| !k.starts_with("nms_")), "{v}");
        assert_eq!(
            serde_json::to_value(&c.models[1]).unwrap()["nms_max_boxes_per_class"],
            20
        );
    }

    #[test]
    fn wyoming_section() {
        let c = Config::default();
        assert_eq!(c.wyoming, None, "off by default");
        assert!(serde_json::to_value(&c).unwrap().get("wyoming").is_none());
        let c: Config = serde_json::from_str(r#"{"wyoming":{}}"#).unwrap();
        let w = c.wyoming.as_ref().unwrap();
        assert_eq!((w.listen.as_str(), w.model.as_str()), ("127.0.0.1:10300", ""));
        assert!(c.warnings().is_empty(), "{:?}", c.warnings());
        let c: Config = serde_json::from_str(r#"{"wyoming":null}"#).unwrap();
        assert_eq!(c.wyoming, None);

        let c: Config =
            serde_json::from_str(r#"{"wyoming":{"listen":"0.0.0.0:10301","model":"qwen3-vl-2b"}}"#).unwrap();
        assert_eq!(
            c.warnings(),
            [
                "wyoming.model \"qwen3-vl-2b\" is a vlm model, using default_asr",
                "wyoming.listen 0.0.0.0:10301 is not loopback: Wyoming has no authentication, anyone who reaches it can transcribe",
            ]
        );
        let c: Config = serde_json::from_str(r#"{"wyoming":{"listen":"[::1]:10300","model":"nope"}}"#).unwrap();
        assert_eq!(
            c.warnings(),
            ["wyoming.model \"nope\" is not in the catalog, using default_asr"]
        );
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
