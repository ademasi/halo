//! Deterministic, fast stand-in for the Hailo-10H, used by every test
//! without the `hailo` feature and by `halod --fake`.
//!
//! - ASR: one segment per 10 s window that is not silent (any |sample| >
//!   1e-3), text `"fake segment {i}"` where `i` is the 0-based window index;
//!   progress after every window.
//! - LLM: when `tools` is non-empty and the last message has role `user`, the
//!   reply is Qwen's `<tool_call>\n{"name": <first tool>, "arguments": {}}\n</tool_call>`;
//!   otherwise it is the last message's text with its words reversed. Streamed
//!   word by word, 5 ms per word. Tokens = words + 3 per message; context 2048.
//! - VLM: frame shape 512×288×3 (w×h, as Qwen3-VL-2B on the 10H); with frames the reply is `"fake image WxH"`.
//! - Nets: chosen by HEF file name (`*pose*` YOLOv8 pose, other `yolo*`
//!   detect, `scrfd*` faces, `arcface*` embedding, anything else ImageNet
//!   classify), fixed outputs in the real output layouts (see
//!   [`crate::Tensor`]). Any number of lanes, which run independently; the
//!   batch size is ignored. The detector applies the [`NmsOptions`] score
//!   floor and boxes per class to its fixed boxes, as HailoRT would.
//!
//! `HALO_FAKE_DELAY_MS` adds that many ms per ASR window, per generated word
//! and per net inference.

use std::ops::ControlFlow;
use std::path::Path;
use std::time::Duration;

use serde_json::Value;

use crate::{
    Asr, AsrEvent, AsrOptions, Device, DeviceInfo, Error, Finish, Frame, GenParams, GenStats, Llm, Net, NetOptions,
    NmsOptions, Result, Segment, Tensor, Vlm,
};

pub const SAMPLE_RATE: usize = 16_000;
pub const ASR_WINDOW_S: usize = 10;
pub const MAX_CONTEXT: u32 = 2048;
/// Qwen3-VL-2B's frame on the Hailo-10H: 512 wide, 288 high.
pub const VLM_FRAME: (u32, u32, u32) = (288, 512, 3);
const SILENCE: f32 = 1e-3;
const WORD_DELAY: Duration = Duration::from_millis(5);

pub struct FakeDevice;

impl Device for FakeDevice {
    fn info(&self) -> DeviceInfo {
        DeviceInfo {
            arch: "FAKE".into(),
            fw_version: "0.0.0".into(),
        }
    }

    fn temperature_c(&self) -> Option<f32> {
        Some(42.0)
    }

    fn open_asr(&self, _hef: &Path) -> Result<Box<dyn Asr>> {
        extra_delay();
        Ok(Box::new(FakeAsr))
    }

    fn open_llm(&self, _hef: &Path) -> Result<Box<dyn Llm>> {
        extra_delay();
        Ok(Box::new(FakeLlm))
    }

    fn open_vlm(&self, _hef: &Path) -> Result<Box<dyn Vlm>> {
        extra_delay();
        Ok(Box::new(FakeLlm))
    }

    fn open_net(&self, hef: &Path, o: &NetOptions) -> Result<Box<dyn Net>> {
        extra_delay();
        Ok(Box::new(FakeNet::for_hef(hef).with_nms(o.nms)))
    }

    fn host_mb_estimate(&self, _hef: &Path) -> u64 {
        100
    }

    fn memory_mb(&self) -> Option<u64> {
        Some(8192)
    }
}

fn extra_delay() {
    let ms = std::env::var("HALO_FAKE_DELAY_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok());
    if let Some(ms) = ms.filter(|&ms| ms > 0) {
        std::thread::sleep(Duration::from_millis(ms));
    }
}

pub struct FakeAsr;

impl Asr for FakeAsr {
    fn transcribe(
        &mut self,
        pcm16k: &[f32],
        _o: &AsrOptions,
        sink: &mut dyn FnMut(AsrEvent) -> ControlFlow<()>,
    ) -> Result<Vec<Segment>> {
        let window = SAMPLE_RATE * ASR_WINDOW_S;
        let windows = pcm16k.len().div_ceil(window).max(1);
        let mut out = Vec::new();
        for (i, chunk) in pcm16k.chunks(window).enumerate() {
            extra_delay();
            if chunk.iter().any(|s| s.abs() > SILENCE) {
                let seg = Segment {
                    start: (i * ASR_WINDOW_S) as f32,
                    end: (i * window + chunk.len()) as f32 / SAMPLE_RATE as f32,
                    text: format!("fake segment {i}"),
                };
                if sink(AsrEvent::Segment(&seg)).is_break() {
                    return Err(Error::Aborted);
                }
                out.push(seg);
            }
            if sink(AsrEvent::Progress((i + 1) as f32 / windows as f32)).is_break() {
                return Err(Error::Aborted);
            }
        }
        Ok(out)
    }
}

pub struct FakeLlm;

impl FakeLlm {
    fn stream(
        &self,
        prompt_tokens: u32,
        reply: &str,
        p: &GenParams,
        sink: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<GenStats> {
        if prompt_tokens > MAX_CONTEXT {
            return Err(Error::ContextOverflow {
                need: prompt_tokens,
                max: MAX_CONTEXT,
            });
        }
        let mut reply = reply;
        if let Some(cut) = p
            .stop
            .iter()
            .filter(|s| !s.is_empty())
            .filter_map(|s| reply.find(s.as_str()))
            .min()
        {
            reply = &reply[..cut];
        }
        let mut stats = GenStats {
            prompt_tokens,
            completion_tokens: 0,
            finish: Finish::Stop,
        };
        for word in reply.split_inclusive(' ') {
            if stats.completion_tokens >= p.max_tokens {
                stats.finish = Finish::Length;
                break;
            }
            std::thread::sleep(WORD_DELAY);
            extra_delay();
            stats.completion_tokens += 1;
            if sink(word).is_break() {
                stats.finish = Finish::Aborted;
                break;
            }
        }
        Ok(stats)
    }
}

impl Llm for FakeLlm {
    fn generate(
        &mut self,
        messages: &[String],
        tools: &[String],
        p: &GenParams,
        sink: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<GenStats> {
        let prompt_tokens = self.count_tokens(messages, tools)?;
        let reply = fake_reply(messages, tools)?;
        self.stream(prompt_tokens, &reply, p, sink)
    }

    fn count_tokens(&mut self, messages: &[String], tools: &[String]) -> Result<u32> {
        let mut n = 0;
        for m in messages {
            n += 3 + content_text(&parse_message(m)?).split_whitespace().count() as u32;
        }
        for t in tools {
            n += t.split_whitespace().count() as u32;
        }
        Ok(n)
    }

    fn max_context(&self) -> u32 {
        MAX_CONTEXT
    }
}

impl Vlm for FakeLlm {
    fn frame_shape(&self) -> (u32, u32, u32) {
        VLM_FRAME
    }

    fn generate_vision(
        &mut self,
        messages: &[String],
        tools: &[String],
        frames: &[Frame],
        p: &GenParams,
        sink: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<GenStats> {
        let Some(f) = frames.first() else {
            return self.generate(messages, tools, p, sink);
        };
        if f.rgb.len() != (f.width * f.height * 3) as usize {
            return Err(Error::Runtime(format!(
                "frame {}x{} has {} bytes",
                f.width,
                f.height,
                f.rgb.len()
            )));
        }
        let prompt_tokens = self.count_tokens(messages, tools)?;
        self.stream(prompt_tokens, &format!("fake image {}x{}", f.width, f.height), p, sink)
    }
}

fn parse_message(m: &str) -> Result<Value> {
    serde_json::from_str(m).map_err(|e| Error::Runtime(format!("message is not JSON: {e}")))
}

/// Text of a message's `content`: a string, or the `text` parts of a list.
fn content_text(msg: &Value) -> String {
    match &msg["content"] {
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let texts: Vec<&str> = parts.iter().filter_map(|p| p["text"].as_str()).collect();
            texts.join(" ")
        }
        _ => String::new(),
    }
}

fn fake_reply(messages: &[String], tools: &[String]) -> Result<String> {
    let Some(last) = messages.last() else {
        return Ok("nothing to reverse".into());
    };
    let last = parse_message(last)?;
    if let Some(tool) = tools.first().filter(|_| last["role"] == "user") {
        let tool: Value = serde_json::from_str(tool).map_err(|e| Error::Runtime(format!("tool is not JSON: {e}")))?;
        let name = tool["function"]["name"]
            .as_str()
            .or(tool["name"].as_str())
            .unwrap_or("tool");
        let name = serde_json::to_string(name).expect("strings serialize");
        return Ok(format!(
            "<tool_call>\n{{\"name\": {name}, \"arguments\": {{}}}}\n</tool_call>"
        ));
    }
    let words: Vec<String> = content_text(&last)
        .split_whitespace()
        .rev()
        .map(str::to_owned)
        .collect();
    Ok(if words.is_empty() {
        "nothing to reverse".into()
    } else {
        words.join(" ")
    })
}

/// Which fixed outputs a fake net produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FakeNetKind {
    Detect,
    Faces,
    Embed,
    Classify,
    Pose,
}

pub struct FakeNet {
    pub kind: FakeNetKind,
    /// Detector only: what HailoRT's NMS would apply to the fixed boxes.
    pub nms: NmsOptions,
}

impl FakeNet {
    pub fn for_hef(hef: &Path) -> Self {
        let name = hef
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let kind = if name.contains("pose") {
            FakeNetKind::Pose
        } else if name.contains("yolo") {
            FakeNetKind::Detect
        } else if name.contains("scrfd") {
            FakeNetKind::Faces
        } else if name.contains("arcface") {
            FakeNetKind::Embed
        } else {
            FakeNetKind::Classify
        };
        Self {
            kind,
            nms: NmsOptions::default(),
        }
    }

    pub fn with_nms(self, nms: NmsOptions) -> Self {
        Self { nms, ..self }
    }
}

/// Classes, boxes per class and the two fixed boxes of the fake detector:
/// (class, [y_min, x_min, y_max, x_max, score]) normalized to the input.
pub const FAKE_NMS_CLASSES: u32 = 80;
pub const FAKE_NMS_MAX_BOXES: u32 = 100;
/// The fake HEF's NMS score threshold, as the model zoo YOLOs'.
pub const FAKE_NMS_SCORE_FLOOR: f32 = 0.2;
pub const FAKE_DETECTIONS: [(u32, [f32; 5]); 2] = [(0, [0.2, 0.3, 0.8, 0.7, 0.9]), (15, [0.5, 0.5, 0.9, 0.95, 0.6])];

/// ImageNet class with the highest fake logit (281 = tabby cat).
pub const FAKE_TOP_CLASS: u32 = 281;

impl Net for FakeNet {
    fn input_shape(&self) -> (u32, u32, u32) {
        match self.kind {
            FakeNetKind::Detect | FakeNetKind::Faces | FakeNetKind::Pose => (640, 640, 3),
            FakeNetKind::Embed => (112, 112, 3),
            FakeNetKind::Classify => (224, 224, 3),
        }
    }

    fn open_lane(&self) -> Result<Box<dyn Net>> {
        Ok(Box::new(FakeNet {
            kind: self.kind,
            nms: self.nms,
        }))
    }

    fn infer(&mut self, frame: &Frame) -> Result<Vec<Tensor>> {
        let (h, w, c) = self.input_shape();
        if (frame.height, frame.width) != (h, w) || frame.rgb.len() != (h * w * c) as usize {
            return Err(Error::Runtime(format!(
                "fake net expects {w}x{h}x{c}, got {}x{} ({} bytes)",
                frame.width,
                frame.height,
                frame.rgb.len()
            )));
        }
        extra_delay();
        Ok(match self.kind {
            FakeNetKind::Detect => vec![fake_nms(&self.nms)],
            FakeNetKind::Faces => fake_scrfd(h, w),
            FakeNetKind::Pose => fake_yolov8_pose(h, w),
            FakeNetKind::Embed => vec![Tensor {
                name: "fake/fc1".into(),
                shape: vec![1, 512],
                data: (0..512).map(|i| (i % 7) as f32 - 3.0).collect(),
            }],
            FakeNetKind::Classify => {
                let mut data = vec![0.0; 1000];
                data[FAKE_TOP_CLASS as usize] = 5.0;
                data[282] = 3.0;
                data[285] = 2.0;
                vec![Tensor {
                    name: "fake/fc1000".into(),
                    shape: vec![1, 1000],
                    data,
                }]
            }
        })
    }
}

/// The fixed boxes in `HAILO_NMS_BY_CLASS` layout, without those under the
/// score floor and at most `max_boxes_per_class` per class (the HEF's
/// [`FAKE_NMS_SCORE_FLOOR`] and [`FAKE_NMS_MAX_BOXES`] unless set).
fn fake_nms(nms: &NmsOptions) -> Tensor {
    let floor = nms.score_threshold.unwrap_or(FAKE_NMS_SCORE_FLOOR);
    let max_boxes = nms.max_boxes_per_class.unwrap_or(FAKE_NMS_MAX_BOXES);
    let mut data = Vec::new();
    for class in 0..FAKE_NMS_CLASSES {
        let boxes: Vec<&[f32; 5]> = FAKE_DETECTIONS
            .iter()
            .filter(|(c, b)| *c == class && b[4] >= floor)
            .map(|(_, b)| b)
            .take(max_boxes as usize)
            .collect();
        data.push(boxes.len() as f32);
        boxes.into_iter().for_each(|b| data.extend_from_slice(b));
    }
    Tensor {
        name: "fake/nms".into(),
        shape: vec![FAKE_NMS_CLASSES, max_boxes, 5],
        data,
    }
}

/// Stride and grid cell (row, col) of the single fake face; anchor 0.
pub const FAKE_FACE: (u32, u32, u32) = (32, 8, 10);

/// SCRFD heads for strides 8/16/32, 2 anchors per cell, NHWC: scores
/// `[h,w,2]`, box distances `[h,w,8]` and landmark offsets `[h,w,20]`, both in
/// stride units. One face (score 0.9) at [`FAKE_FACE`].
fn fake_scrfd(h: u32, w: u32) -> Vec<Tensor> {
    let mut out = Vec::new();
    for stride in [8u32, 16, 32] {
        let (gh, gw) = (h / stride, w / stride);
        let cells = (gh * gw) as usize;
        let mut score = vec![0.0; cells * 2];
        let mut bbox = vec![0.0; cells * 8];
        let mut kps = vec![0.0; cells * 20];
        let (fs, row, col) = FAKE_FACE;
        if stride == fs {
            let cell = (row * gw + col) as usize;
            score[cell * 2] = 0.9;
            bbox[cell * 8..cell * 8 + 4].copy_from_slice(&[2.0, 3.0, 2.0, 3.0]);
            kps[cell * 20..cell * 20 + 10].copy_from_slice(&[-0.8, -0.8, 0.8, -0.8, 0.0, 0.0, -0.6, 1.0, 0.6, 1.0]);
        }
        for (name, data, c) in [("score", score, 2), ("bbox", bbox, 8), ("kps", kps, 20)] {
            out.push(Tensor {
                name: format!("fake/{name}_{stride}"),
                shape: vec![gh, gw, c],
                data,
            });
        }
    }
    out
}

/// Stride and grid cell (row, col) of the single fake person.
pub const FAKE_POSE: (u32, u32, u32) = (32, 10, 10);
/// Its score, already a probability like the real score heads.
pub const FAKE_POSE_SCORE: f32 = 0.85;
/// Its box distances (left, top, right, bottom) from the cell centre, in
/// strides: a box of 272..400 × 176..464 net-input pixels.
pub const FAKE_POSE_BOX: [u32; 4] = [2, 5, 2, 4];
/// Its 17 keypoints in net-input pixels, a person standing upright and
/// facing the camera (so their left is on the image's right).
pub const FAKE_POSE_KEYPOINTS: [[f32; 2]; 17] = [
    [336.0, 200.0],
    [344.0, 192.0],
    [328.0, 192.0],
    [352.0, 196.0],
    [320.0, 196.0],
    [368.0, 240.0],
    [304.0, 240.0],
    [384.0, 288.0],
    [288.0, 288.0],
    [388.0, 332.0],
    [284.0, 332.0],
    [356.0, 336.0],
    [316.0, 336.0],
    [360.0, 400.0],
    [312.0, 400.0],
    [364.0, 456.0],
    [308.0, 456.0],
];
/// Keypoints the fake person hides (visibility logit -4 instead of 4): the
/// ears.
pub const FAKE_POSE_HIDDEN: [usize; 2] = [3, 4];

/// YOLOv8 pose heads for strides 8/16/32, NHWC: box `[h,w,64]` (4 sides ×
/// 16 DFL logits), person score `[h,w,1]` and keypoints `[h,w,51]` (17 × raw
/// x, y and visibility logit). One person at [`FAKE_POSE`]: each side's
/// logits peak at its distance, keypoints are stored as the decoder expects
/// them (`(2 * raw - 0.5) * stride` from the cell centre).
fn fake_yolov8_pose(h: u32, w: u32) -> Vec<Tensor> {
    let mut out = Vec::new();
    for stride in [8u32, 16, 32] {
        let (gh, gw) = (h / stride, w / stride);
        let cells = (gh * gw) as usize;
        let mut bbox = vec![0.0; cells * 64];
        let mut score = vec![0.0; cells];
        let mut kpts = vec![0.0; cells * 51];
        let (fs, row, col) = FAKE_POSE;
        if stride == fs {
            let cell = (row * gw + col) as usize;
            score[cell] = FAKE_POSE_SCORE;
            for (side, bin) in FAKE_POSE_BOX.into_iter().enumerate() {
                bbox[cell * 64 + side * 16 + bin as usize] = 30.0;
            }
            let s = stride as f32;
            let (cx, cy) = ((col as f32 + 0.5) * s, (row as f32 + 0.5) * s);
            for (j, [x, y]) in FAKE_POSE_KEYPOINTS.into_iter().enumerate() {
                let visibility = if FAKE_POSE_HIDDEN.contains(&j) { -4.0 } else { 4.0 };
                let k = cell * 51 + j * 3;
                kpts[k..k + 3].copy_from_slice(&[((x - cx) / s + 0.5) / 2.0, ((y - cy) / s + 0.5) / 2.0, visibility]);
            }
        }
        for (name, data, c) in [("bbox", bbox, 64), ("score", score, 1), ("kpts", kpts, 51)] {
            out.push(Tensor {
                name: format!("fake/{name}_{stride}"),
                shape: vec![gh, gw, c],
                data,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> String {
        serde_json::json!({ "role": role, "content": content }).to_string()
    }

    #[test]
    fn asr_skips_silent_windows_and_reports_progress() {
        let mut pcm = vec![0.0f32; SAMPLE_RATE * 25];
        pcm[SAMPLE_RATE * 12] = 0.5; // only window 1 has sound
        let mut seen = Vec::new();
        let mut progress = Vec::new();
        let segs = FakeAsr
            .transcribe(&pcm, &AsrOptions::default(), &mut |ev| {
                match ev {
                    AsrEvent::Segment(s) => seen.push(s.clone()),
                    AsrEvent::Progress(p) => progress.push(p),
                }
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(segs, seen);
        assert_eq!(
            segs,
            vec![Segment {
                start: 10.0,
                end: 20.0,
                text: "fake segment 1".into()
            }]
        );
        assert_eq!(progress.len(), 3);
        assert_eq!(*progress.last().unwrap(), 1.0);
    }

    #[test]
    fn asr_abort() {
        let pcm = vec![0.1f32; SAMPLE_RATE * 30];
        let r = FakeAsr.transcribe(&pcm, &AsrOptions::default(), &mut |_| ControlFlow::Break(()));
        assert_eq!(r, Err(Error::Aborted));
    }

    #[test]
    fn llm_reverses_words() {
        let mut out = String::new();
        let stats = FakeLlm
            .generate(
                &[msg("user", "hello big world")],
                &[],
                &GenParams::default(),
                &mut |d| {
                    out.push_str(d);
                    ControlFlow::Continue(())
                },
            )
            .unwrap();
        assert_eq!(out, "world big hello");
        assert_eq!(
            stats,
            GenStats {
                prompt_tokens: 6,
                completion_tokens: 3,
                finish: Finish::Stop
            }
        );
    }

    #[test]
    fn llm_limits_stop_and_abort() {
        let m = [msg("user", "a b c d e")];
        let mut out = String::new();
        let p = GenParams {
            max_tokens: 2,
            ..Default::default()
        };
        let s = FakeLlm.generate(&m, &[], &p, &mut |d| {
            out.push_str(d);
            ControlFlow::Continue(())
        });
        assert_eq!(s.unwrap().finish, Finish::Length);
        assert_eq!(out, "e d ");

        out.clear();
        let p = GenParams {
            stop: vec![" c".into()],
            ..Default::default()
        };
        FakeLlm
            .generate(&m, &[], &p, &mut |d| {
                out.push_str(d);
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(out, "e d");

        let s = FakeLlm
            .generate(&m, &[], &GenParams::default(), &mut |_| ControlFlow::Break(()))
            .unwrap();
        assert_eq!((s.finish, s.completion_tokens), (Finish::Aborted, 1));
    }

    #[test]
    fn llm_tool_call_and_overflow() {
        let tool = serde_json::json!({"type":"function","function":{"name":"get_weather","parameters":{}}});
        let mut out = String::new();
        FakeLlm
            .generate(
                &[msg("user", "weather?")],
                &[tool.to_string()],
                &GenParams::default(),
                &mut |d| {
                    out.push_str(d);
                    ControlFlow::Continue(())
                },
            )
            .unwrap();
        assert_eq!(
            out,
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {}}\n</tool_call>"
        );

        let long = msg("user", &"w ".repeat(3000));
        let r = FakeLlm.generate(&[long], &[], &GenParams::default(), &mut |_| ControlFlow::Continue(()));
        assert_eq!(
            r,
            Err(Error::ContextOverflow {
                need: 3003,
                max: MAX_CONTEXT
            })
        );
    }

    #[test]
    fn vlm_describes_frame() {
        let (h, w, _) = FakeLlm.frame_shape();
        let frame = Frame {
            width: w,
            height: h,
            rgb: vec![0; (w * h * 3) as usize],
        };
        let mut out = String::new();
        FakeLlm
            .generate_vision(
                &[msg("user", "what?")],
                &[],
                &[frame],
                &GenParams::default(),
                &mut |d| {
                    out.push_str(d);
                    ControlFlow::Continue(())
                },
            )
            .unwrap();
        assert_eq!(out, "fake image 512x288");
    }

    #[test]
    fn nets_check_input_and_emit_layouts() {
        let mut net = FakeNet::for_hef(Path::new("/m/yolov8n.hef"));
        assert_eq!(net.kind, FakeNetKind::Detect);
        let bad = Frame {
            width: 1,
            height: 1,
            rgb: vec![0; 3],
        };
        assert!(net.infer(&bad).is_err());
        let ok = Frame {
            width: 640,
            height: 640,
            rgb: vec![0; 640 * 640 * 3],
        };
        let t = net.infer(&ok).unwrap();
        assert_eq!(t[0].data.len(), 80 + 2 * 5);

        let mut faces = FakeNet::for_hef(Path::new("scrfd_10g.hef"));
        assert_eq!(faces.infer(&ok).unwrap().len(), 9);
        let mut pose = FakeNet::for_hef(Path::new("/m/yolov8s_pose.hef"));
        assert_eq!(pose.kind, FakeNetKind::Pose);
        let heads = pose.infer(&ok).unwrap();
        let shapes: Vec<&[u32]> = heads.iter().map(|t| t.shape.as_slice()).collect();
        assert_eq!(shapes[..3], [&[80, 80, 64][..], &[80, 80, 1], &[80, 80, 51]]);
        assert_eq!(shapes[8], &[20, 20, 51]);
        assert!(
            heads
                .iter()
                .all(|t| t.data.len() == t.shape.iter().product::<u32>() as usize)
        );
        assert_eq!(
            FakeNet::for_hef(Path::new("arcface_mobilefacenet.hef")).input_shape(),
            (112, 112, 3)
        );
        assert_eq!(
            FakeNet::for_hef(Path::new("resnet_v1_18.hef")).kind,
            FakeNetKind::Classify
        );
        // A lane is the same net.
        let mut lane = pose.open_lane().unwrap();
        assert_eq!(lane.infer(&ok).unwrap(), heads);
    }

    #[test]
    fn detector_applies_nms_options() {
        let frame = Frame {
            width: 640,
            height: 640,
            rgb: vec![0; 640 * 640 * 3],
        };
        let counts = |t: &Tensor| -> Vec<(usize, f32)> {
            // (class, count) of every class with boxes; the counts lead each class.
            let (mut i, mut out) = (0, Vec::new());
            for class in 0..t.shape[0] as usize {
                let n = t.data[i];
                if n > 0.0 {
                    out.push((class, n));
                }
                i += 1 + 5 * n as usize;
            }
            out
        };
        let o = NetOptions {
            nms: NmsOptions {
                score_threshold: Some(0.7),
                max_boxes_per_class: Some(1),
                ..NmsOptions::default()
            },
            ..NetOptions::default()
        };
        let mut net = FakeDevice.open_net(Path::new("yolov11s.hef"), &o).unwrap();
        let t = net.infer(&frame).unwrap().remove(0);
        assert_eq!(t.shape, [FAKE_NMS_CLASSES, 1, 5]);
        assert_eq!(counts(&t), [(0, 1.0)], "the 0.6 cat is under the floor");
        // Lanes keep the options; the HEF's defaults keep both boxes.
        let t = net.open_lane().unwrap().infer(&frame).unwrap().remove(0);
        assert_eq!(counts(&t), [(0, 1.0)]);
        let mut net = FakeDevice
            .open_net(Path::new("yolov11s.hef"), &NetOptions::default())
            .unwrap();
        let t = net.infer(&frame).unwrap().remove(0);
        assert_eq!(t.shape, [FAKE_NMS_CLASSES, FAKE_NMS_MAX_BOXES, 5]);
        assert_eq!(counts(&t), [(0, 1.0), (15, 1.0)]);
    }
}
