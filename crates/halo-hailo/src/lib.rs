//! The contract between `halod` and the accelerator.
//!
//! Hailo objects are blocking and not `Sync`: the model manager gives every
//! loaded model its own OS thread (a vision net one per lane, see [`Net`])
//! and only ever touches it from there. That is why the model traits are
//! `Send` but not `Sync`.

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::Arc;

mod chunked;
pub mod cohere;
pub mod fake;
#[cfg(feature = "hailo")]
mod hailo;
pub mod parakeet;

use halo_proto::ModelKind;
pub use halo_proto::Segment;

/// Network groups ("core ops") one device configures at most, shared by
/// every process using it: HailoRT 5.5's
/// `CONTROL_PROTOCOL__MAX_CONTEXT_SWITCH_APPLICATIONS`. One more fails to
/// configure with HAILO_INVALID_OPERATION ("Can't add 1 core-ops from HEF
/// ... maximum allowed core-ops: 26").
pub const MAX_NETWORK_GROUPS: u32 = 26;

/// True if `path` is a JSON manifest of classic nets (Cohere Transcribe's
/// `cohere.json`, a Parakeet `parakeet.json`) rather than a HEF.
pub fn is_manifest(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "json")
}

/// The HEFs of a manifest model, in load order; None for a plain HEF or a
/// manifest that does not parse.
pub fn manifest_hefs(path: &Path) -> Option<Vec<PathBuf>> {
    if !is_manifest(path) {
        return None;
    }
    if parakeet::is_parakeet_manifest(path) {
        let m = parakeet::Manifest::load(path).ok()?;
        return Some(m.nets().into_iter().map(|n| m.path(&n.hef)).collect());
    }
    let m = cohere::Manifest::load(path).ok()?;
    Some(m.nets().into_iter().map(|n| m.path(&n.hef)).collect())
}

/// The speech-to-text models halod runs, told apart by their catalog file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsrFamily {
    /// A Whisper HEF on HailoRT's GenAI API.
    Whisper,
    /// A Cohere Transcribe manifest (`cohere.json`).
    Cohere,
    /// A Parakeet TDT manifest (`parakeet.json`, `"kind": "parakeet-tdt"`).
    Parakeet,
}

/// Which ASR family the catalog file `path` of an asr model holds: a JSON
/// manifest is Parakeet's or Cohere's (as `open_asr` decides), anything else
/// a Whisper HEF.
pub fn asr_family(path: &Path) -> AsrFamily {
    if !is_manifest(path) {
        AsrFamily::Whisper
    } else if parakeet::is_parakeet_manifest(path) {
        AsrFamily::Parakeet
    } else {
        AsrFamily::Cohere
    }
}

/// The languages Whisper transcribes, as its tokenizer names them (the
/// multilingual checkpoints up to large-v2).
pub const WHISPER_LANGUAGES: [&str; 99] = [
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi",
    "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur", "hr", "bg", "lt", "la", "mi", "ml",
    "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs",
    "kk", "sq", "sw", "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am",
    "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln",
    "ha", "ba", "jw", "su",
];

/// The 25 European languages of parakeet-tdt-0.6b-v3 and its fine-tunes.
pub const PARAKEET_LANGUAGES: [&str; 25] = [
    "bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu", "it", "lt", "lv", "mt", "nl", "pl", "pt",
    "ro", "ru", "sk", "sl", "sv", "uk",
];

/// The languages an ASR model transcribes, as ISO-639-1 codes: Whisper's
/// 99, Parakeet's 25, the prompt languages of a Cohere manifest (empty if
/// it cannot be read). Read from the files, not the device.
pub fn asr_languages(path: &Path) -> Vec<String> {
    let owned = |codes: &[&str]| codes.iter().map(|&c| c.to_owned()).collect();
    match asr_family(path) {
        AsrFamily::Whisper => owned(&WHISPER_LANGUAGES),
        AsrFamily::Parakeet => owned(&PARAKEET_LANGUAGES),
        AsrFamily::Cohere => {
            #[derive(serde::Deserialize)]
            struct Prompts {
                prompts: std::collections::BTreeMap<String, serde::de::IgnoredAny>,
            }
            std::fs::read_to_string(path)
                .ok()
                .and_then(|t| serde_json::from_str::<Prompts>(&t).ok())
                .map(|p| p.prompts.into_keys().filter(|l| l != "auto").collect())
                .unwrap_or_default()
        }
    }
}

/// True if the model runs on HailoRT's GenAI API: Whisper HEFs, LLMs and
/// VLMs. Those give their device back only when the process exits. Classic
/// nets (vision nets, and ASR models given as a manifest) are freed when
/// closed.
pub fn is_genai(kind: ModelKind, hef: &Path) -> bool {
    match kind {
        ModelKind::Llm | ModelKind::Vlm => true,
        ModelKind::Asr => !is_manifest(hef),
        _ => false,
    }
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    /// Another process holds the chip with a different VDevice group id.
    #[error("hailo device busy (another process holds it with a different group id)")]
    DeviceBusy,
    #[error("bad HEF: {0}")]
    Hef(String),
    #[error("hailo runtime error: {0}")]
    Runtime(String),
    /// A sink returned `ControlFlow::Break`, or the request was aborted.
    #[error("aborted")]
    Aborted,
    #[error("prompt is {need} tokens but the model context is {max} tokens")]
    ContextOverflow { need: u32, max: u32 },
    #[error("unsupported: {0}")]
    Unsupported(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeviceInfo {
    /// e.g. "HAILO10H".
    pub arch: String,
    pub fw_version: String,
}

/// The accelerator. One per process; shared by every model thread.
pub trait Device: Send + Sync {
    fn info(&self) -> DeviceInfo;
    fn temperature_c(&self) -> Option<f32>;
    fn open_asr(&self, hef: &Path) -> Result<Box<dyn Asr>>;
    fn open_llm(&self, hef: &Path) -> Result<Box<dyn Llm>>;
    fn open_vlm(&self, hef: &Path) -> Result<Box<dyn Vlm>>;
    /// Classic vision net (InferModel API). More lanes of it come from
    /// [`Net::open_lane`].
    fn open_net(&self, hef: &Path, o: &NetOptions) -> Result<Box<dyn Net>>;

    /// Host RAM a loaded model is expected to take, in MB, when the catalog
    /// does not say. Default: HEF size + 100 MB.
    fn host_mb_estimate(&self, hef: &Path) -> u64 {
        let bytes = std::fs::metadata(hef).map(|m| m.len()).unwrap_or(0);
        bytes / (1024 * 1024) + 100
    }

    /// True once the runtime has lost its connection to the device. It does
    /// not come back: only a new process can use the device again.
    fn lost(&self) -> bool {
        false
    }

    /// The accelerator's own memory in MB, if known.
    fn memory_mb(&self) -> Option<u64> {
        None
    }

    /// `(used, total)` MB of the accelerator's memory as the device reports
    /// it, models and runtime together; None if it cannot be read.
    fn memory_reading_mb(&self) -> Option<(u64, u64)> {
        None
    }

    /// Network groups the model configures on the device once loaded: those
    /// of its HEF, or the sum over the nets of a manifest model. Read from
    /// the files without touching the device; None if they cannot be read.
    fn network_groups(&self, _hef: &Path) -> Option<u32> {
        None
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct AsrOptions {
    /// ISO-639-1 code; None = auto-detect.
    pub language: Option<String>,
    /// Translate to English instead of transcribing.
    pub translate: bool,
}

/// What an [`Asr`] reports while it works.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AsrEvent<'a> {
    /// A finished segment, timestamps relative to the start of `pcm16k`.
    Segment(&'a Segment),
    /// Fraction of `pcm16k` processed, 0..=1, non-decreasing.
    Progress(f32),
}

pub trait Asr: Send {
    /// Transcribe 16 kHz mono f32 audio of any length. The backend chunks it
    /// itself and reports every segment and its progress through `sink` as it
    /// goes; returning `ControlFlow::Break` from the sink stops at the next
    /// chunk boundary with `Err(Error::Aborted)`. On success returns all
    /// segments (the same ones the sink saw).
    fn transcribe(
        &mut self,
        pcm16k: &[f32],
        o: &AsrOptions,
        sink: &mut dyn FnMut(AsrEvent) -> ControlFlow<()>,
    ) -> Result<Vec<Segment>>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct GenParams {
    pub max_tokens: u32,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub seed: Option<u32>,
    pub stop: Vec<String>,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            temperature: None,
            top_p: None,
            top_k: None,
            seed: None,
            stop: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// End of turn or a stop sequence.
    Stop,
    /// Hit `max_tokens`.
    Length,
    /// The sink returned `Break`.
    Aborted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenStats {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub finish: Finish,
}

/// Text generation. Requests are stateless: the backend clears the context
/// before each one.
///
/// `messages`: one OpenAI-style JSON object per message
/// (`{"role":"user","content":"…"}`, content a string or a list of `text`
/// parts). `tools`: one JSON function schema per tool. The model's raw text is
/// streamed to `sink`; tool calls arrive as text (Qwen:
/// `<tool_call>{json}</tool_call>`) and are parsed by `halod`.
/// `ControlFlow::Break` from the sink aborts and returns `Finish::Aborted`.
/// A prompt longer than the context fails with `Error::ContextOverflow`.
/// A VLM takes tools too (the Hailo backend renders them into the system
/// prompt, since its VLM API has no tools argument).
pub trait Llm: Send {
    fn generate(
        &mut self,
        messages: &[String],
        tools: &[String],
        p: &GenParams,
        sink: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<GenStats>;
    /// Prompt tokens of `messages` with `tools`, as `generate` would count them.
    fn count_tokens(&mut self, messages: &[String], tools: &[String]) -> Result<u32>;
    fn max_context(&self) -> u32;
}

/// An RGB frame, row-major, `rgb.len() == width * height * 3`.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

/// Vision-language model. Frames must already be resized to
/// [`Vlm::frame_shape`] by the caller.
pub trait Vlm: Llm {
    /// (height, width, channels).
    fn frame_shape(&self) -> (u32, u32, u32);
    fn generate_vision(
        &mut self,
        messages: &[String],
        tools: &[String],
        frames: &[Frame],
        p: &GenParams,
        sink: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<GenStats>;
}

/// A dequantized output tensor.
///
/// NMS outputs keep Hailo's `HAILO_NMS_BY_CLASS` float layout in `data`
/// (per class: box count, then count × `[y_min, x_min, y_max, x_max, score]`,
/// coordinates normalized to the net input) with
/// `shape = [classes, max_boxes_per_class, 5]` ([`NmsOptions`] can change
/// the boxes per class). Other outputs are NHWC, e.g.
/// `[h, w, c]` or `[1, n]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub name: String,
    pub shape: Vec<u32>,
    pub data: Vec<f32>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct NetOptions {
    /// HailoRT batch size; None leaves it to HailoRT (1 for multi-context
    /// nets). Above 1, the scheduler runs up to that many queued frames
    /// through each context of a multi-context net before it switches
    /// contexts or nets, and fewer when fewer are queued.
    pub batch_size: Option<u16>,
    /// The NMS post-process of nets with an NMS output; ignored by others.
    pub nms: NmsOptions,
}

/// Settings of HailoRT's NMS post-process (e.g. YOLOv8-Post-Process), which
/// decodes the raw heads and runs NMS before the output reaches halod. None
/// keeps the HEF's own value (`hailortcli parse-hef` prints them; the model
/// zoo YOLOs: score 0.2, IoU 0.7, 100 boxes per class).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NmsOptions {
    /// Candidates scoring under this never reach the output, so it is a
    /// floor under any threshold a caller filters at.
    pub score_threshold: Option<f32>,
    /// Boxes of one class overlapping a better one by at least this much are
    /// suppressed.
    pub iou_threshold: Option<f32>,
    /// Boxes kept per class after NMS, best first; sizes the output.
    pub max_boxes_per_class: Option<u32>,
}

/// A vision net, or one lane of it.
///
/// A lane is a handle on the same loaded net with buffers of its own. Lanes
/// infer concurrently, each from its own thread, and the device queues and
/// pipelines their frames, so the chip works on one frame while the host
/// prepares the next. The net stays loaded until its last lane is dropped.
pub trait Net: Send {
    /// (height, width, channels).
    fn input_shape(&self) -> (u32, u32, u32);
    /// `frame` must match `input_shape`.
    fn infer(&mut self, frame: &Frame) -> Result<Vec<Tensor>>;
    /// Another lane of this net. `Err(Error::Unsupported)` if the backend has
    /// none; then one thread serves the net.
    fn open_lane(&self) -> Result<Box<dyn Net>> {
        Err(Error::Unsupported("this net has a single lane".into()))
    }
    /// Frames the device queues for this net at once, if known.
    fn device_queue(&self) -> Option<usize> {
        None
    }
}

/// The real device (VDevice with group id "SHARED", scheduler on).
#[cfg(feature = "hailo")]
pub fn open_hailo() -> Result<Arc<dyn Device>> {
    hailo::open()
}

/// libhailort version, e.g. "5.4.0". Does not touch the device.
#[cfg(feature = "hailo")]
pub fn hailort_version() -> Result<String> {
    hailo::library_version()
}

/// The fake device used by tests and `halod --fake`.
pub fn open_fake() -> Arc<dyn Device> {
    Arc::new(fake::FakeDevice)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asr_families_and_languages() {
        let dir = std::env::temp_dir().join(format!("halo-asr-langs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cohere = dir.join("cohere.json");
        std::fs::write(&cohere, r#"{"model":"c","prompts":{"auto":[1],"fr":[2],"en":[3]}}"#).unwrap();
        let parakeet = dir.join("parakeet.json");
        std::fs::write(&parakeet, r#"{"model":"p","kind":"parakeet-tdt"}"#).unwrap();
        let whisper = dir.join("Whisper-Small.hef");

        assert_eq!(asr_family(&whisper), AsrFamily::Whisper);
        assert_eq!(asr_family(&cohere), AsrFamily::Cohere);
        assert_eq!(asr_family(&parakeet), AsrFamily::Parakeet);
        assert_eq!(asr_languages(&cohere), ["en", "fr"]);
        let p = asr_languages(&parakeet);
        assert!(p.len() == 25 && p.contains(&"fr".into()) && p.contains(&"en".into()));
        let w = asr_languages(&whisper);
        assert!(w.len() == 99 && w[..2] == ["en", "zh"]);
        // Unreadable manifest: no languages known.
        assert!(asr_languages(&dir.join("missing.json")).is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }
}
