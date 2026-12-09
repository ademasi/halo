//! Cohere Transcribe 2.0 Nano with its encoder and decoder compiled as
//! classic HEFs (cohere-hailo), not a Hailo GenAI model: the host computes
//! the mel features, keeps the decoder's KV cache, picks tokens and decodes
//! the text; the chip runs every layer of the network.
//!
//! A model is a directory with a `cohere.json` manifest ([`Manifest`]); the
//! catalog's `hef` field points at that file. It holds one or more windows,
//! each an encoder HEF for a fixed audio length and the decoder HEF built
//! for that encoder's output length; a chunk goes to the shortest window
//! that holds it (short voice commands to a 10 s window, long audio in
//! chunks of up to 35 s).
//!
//! This module is backend-independent: [`CohereNets`] runs the nets
//! (HailoRT in `hailo::cohere`).

pub mod decode;
pub mod mel;
pub mod vocab;

use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::chunked::{self, SAMPLE_RATE};
use crate::{Asr, AsrEvent, AsrOptions, Error, Result, Segment};
use decode::{StepIn, StepOut, StepShape, Tables};
use mel::{HOP, Mel, N_MELS};

/// `cohere.json`. Paths are relative to its directory.
#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub model: String,
    pub windows: Vec<Window>,
    /// Model dimensions.
    pub vocab: usize,
    pub hidden: usize,
    pub enc_dim: usize,
    pub layers: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eos: u32,
    /// Additive mask value the nets were calibrated with.
    pub mask_neg: f32,
    /// "additive" (masks as 0 / mask_neg, the default) or "multiplicative"
    /// (1 / 0: HEFs built with the DFC's set_input_mask_to_softmax).
    #[serde(default)]
    pub mask_mode: Option<String>,
    /// Prompt ids per language code, and "auto" (the model detects it).
    pub prompts: BTreeMap<String, Vec<u32>>,
    /// [vocab][hidden] f16, little-endian.
    pub embed: PathBuf,
    /// [max_pos][head_dim] f32 cos table, then the same for sin.
    pub rope: PathBuf,
    /// [257][128] f32.
    pub mel_filters: PathBuf,
    pub tokenizer: PathBuf,
    #[serde(skip)]
    pub dir: PathBuf,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Window {
    /// Mel frames of the encoder input (100 per second).
    pub frames: usize,
    /// Encoder output frames.
    pub enc_len: usize,
    /// Decoder cache slots, prompt included.
    pub tokens: usize,
    pub encoder: Net,
    pub decoder: Net,
}

/// A HEF and how its streams map to the exported ONNX graph's tensors.
#[derive(Debug, Clone, Deserialize)]
pub struct Net {
    pub hef: PathBuf,
    pub inputs: Vec<Tensor>,
    pub outputs: Vec<Tensor>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Tensor {
    /// ONNX name (features, m1, past_k, logits, ...).
    pub name: String,
    /// HEF stream name; matched on its last `/` component.
    pub stream: String,
    /// ONNX shape.
    pub shape: Vec<usize>,
}

impl Manifest {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::Runtime(format!("{}: {e}", path.display())))?;
        let mut m: Self =
            serde_json::from_str(&text).map_err(|e| Error::Runtime(format!("{}: {e}", path.display())))?;
        m.dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        m.windows.sort_by_key(|w| w.frames);
        if m.windows.is_empty() {
            return Err(Error::Runtime(format!("{}: no windows", path.display())));
        }
        Ok(m)
    }

    pub fn path(&self, p: &Path) -> PathBuf {
        self.dir.join(p)
    }

    /// Every file the model needs, for the catalog's size estimate.
    pub fn files(&self) -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = [&self.embed, &self.rope, &self.mel_filters, &self.tokenizer]
            .into_iter()
            .map(|p| self.path(p))
            .collect();
        for w in &self.windows {
            v.push(self.path(&w.encoder.hef));
            v.push(self.path(&w.decoder.hef));
        }
        v
    }
}

/// Runs the nets of a [`Manifest`], window `w` being its index in
/// `Manifest::windows` (shortest first). Buffers are in the ONNX layouts.
pub trait CohereNets: Send {
    /// features [1, 1, 128, frames], m1 and m2 [1, 1, 1, n] after the first
    /// and second subsampling stages, m3 [1, 1, 1, enc_len] (also fed as the
    /// conv modules' frame_mask [1, enc_len, 1]) and key_bias [1, 1, enc_len]
    /// -> enc [1, enc_len, enc_dim].
    fn encode(&mut self, w: usize, inputs: &EncoderIn, enc: &mut [f32]) -> Result<()>;
    fn step(&mut self, w: usize, inputs: &StepIn, out: &mut StepOut) -> Result<()>;
}

pub struct EncoderIn<'a> {
    /// [1, 1, 128, frames] (mel-major) and the same as `feats_t` [1, 1,
    /// frames, 128] (time-major, what the Hailo encoder takes); a net uses one.
    pub features: &'a [f32],
    pub feats_t: &'a [f32],
    pub m1: &'a [f32],
    pub m2: &'a [f32],
    pub m3: &'a [f32],
    pub key_bias: &'a [f32],
}

/// Frames after one stride-2 conv (kernel 3, padding 1): (n + 2 - 3) / 2 + 1.
fn half(n: usize) -> usize {
    if n == 0 { 0 } else { (n - 1) / 2 + 1 }
}

/// Encoder output frames for `frames` mel frames (three stride-2 stages).
pub fn enc_len(frames: usize) -> usize {
    half(half(half(frames)))
}

pub struct CohereAsr<N> {
    m: Manifest,
    nets: N,
    mel: Mel,
    vocab: vocab::Vocab,
    tables: Tables,
}

fn read(m: &Manifest, p: &Path) -> Result<Vec<u8>> {
    let p = m.path(p);
    std::fs::read(&p).map_err(|e| Error::Runtime(format!("{}: {e}", p.display())))
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

impl<N: CohereNets> CohereAsr<N> {
    pub fn new(m: Manifest, nets: N) -> Result<Self> {
        let mel = Mel::new(&f32s(&read(&m, &m.mel_filters)?))?;
        let tok = read(&m, &m.tokenizer)?;
        let vocab = vocab::Vocab::from_tokenizer_json(&String::from_utf8_lossy(&tok))?;
        let embed: Vec<u16> = read(&m, &m.embed)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        let rope = f32s(&read(&m, &m.rope)?);
        let (cos, sin) = rope.split_at(rope.len() / 2);
        let tables = Tables {
            hidden: m.hidden,
            head_dim: m.head_dim,
            embed,
            cos: cos.to_vec(),
            sin: sin.to_vec(),
        };
        let check = |ok: bool, what: &str| {
            if ok {
                Ok(())
            } else {
                Err(Error::Runtime(format!("{}: {what}", m.dir.display())))
            }
        };
        check(tables.embed.len() == m.vocab * m.hidden, "embedding size")?;
        check(vocab.len() == m.vocab, "tokenizer vocabulary size")?;
        for w in &m.windows {
            check(enc_len(w.frames) == w.enc_len, "window enc_len")?;
            check(w.tokens < tables.max_pos(), "RoPE table shorter than the cache")?;
        }
        Ok(Self {
            m,
            nets,
            mel,
            vocab,
            tables,
        })
    }

    pub fn manifest(&self) -> &Manifest {
        &self.m
    }

    /// Transcribes one chunk (at most the longest window) into one segment
    /// spanning it; also returns the window used and the decoder steps.
    pub fn chunk(&mut self, audio: &[f32], prompt: &[u32], penalty: f32) -> Result<(String, usize, usize)> {
        let frames = Mel::frames(audio.len());
        let w = self
            .m
            .windows
            .iter()
            .position(|w| w.frames >= frames)
            .ok_or_else(|| Error::Runtime("chunk longer than the longest window".into()))?;
        let win = &self.m.windows[w];
        let (nf, s) = (win.frames, win.enc_len);
        let mut features = vec![0.0f32; N_MELS * nf];
        let valid = self.mel.features(audio, nf, &mut features);
        // Frame masks after each subsampling stage, and the attention biases.
        let mask = |n: usize, valid: usize| (0..n).map(|i| if i < valid { 1.0 } else { 0.0 }).collect::<Vec<f32>>();
        let (v1, v2, v3) = (half(valid), half(half(valid)), enc_len(valid));
        let (m1, m2, m3) = (mask(half(nf), v1), mask(half(half(nf)), v2), mask(s, v3));
        let (keep, drop) = if self.m.mask_mode.as_deref() == Some("multiplicative") {
            (1.0, 0.0)
        } else {
            (0.0, self.m.mask_neg)
        };
        let key_bias: Vec<f32> = m3.iter().map(|&v| if v > 0.5 { keep } else { drop }).collect();
        let mut feats_t = vec![0.0f32; N_MELS * nf];
        for (m, row) in features.chunks_exact(nf).enumerate() {
            for (t, &v) in row.iter().enumerate() {
                feats_t[t * N_MELS + m] = v;
            }
        }
        let mut enc = vec![0.0f32; s * self.m.enc_dim];
        let inputs = EncoderIn {
            features: &features,
            feats_t: &feats_t,
            m1: &m1,
            m2: &m2,
            m3: &m3,
            key_bias: &key_bias,
        };
        self.nets.encode(w, &inputs, &mut enc)?;
        let shape = StepShape {
            vocab: self.m.vocab,
            nkv: self.m.layers * self.m.kv_heads,
            slots: win.tokens,
            eos: self.m.eos,
            keep,
            drop,
        };
        let nets = &mut self.nets;
        let (ids, steps) = decode::greedy(&self.tables, shape, &enc, &key_bias, prompt, penalty, &mut |i, o| {
            nets.step(w, i, o)
        })?;
        Ok((self.vocab.decode(&ids), w, steps))
    }

    fn prompt(&self, o: &AsrOptions) -> Result<Vec<u32>> {
        if o.translate {
            return Err(Error::Unsupported(format!("{} does not translate", self.m.model)));
        }
        let lang = o.language.as_deref().unwrap_or("auto");
        self.m
            .prompts
            .get(lang)
            .cloned()
            .ok_or_else(|| Error::Unsupported(format!("{} has no language \"{lang}\"", self.m.model)))
    }
}

impl<N: CohereNets> Asr for CohereAsr<N> {
    fn transcribe(
        &mut self,
        pcm16k: &[f32],
        o: &AsrOptions,
        sink: &mut dyn FnMut(AsrEvent) -> ControlFlow<()>,
    ) -> Result<Vec<Segment>> {
        let prompt = self.prompt(o)?;
        let longest = self.m.windows.last().map_or(0, |w| w.frames) * HOP;
        chunked::transcribe(pcm16k, longest, 1.0, sink, |audio, penalty| {
            let (text, _, _) = self.chunk(audio, &prompt, penalty.unwrap_or(1.0))?;
            Ok(vec![Segment {
                start: 0.0,
                end: audio.len() as f32 / SAMPLE_RATE as f32,
                text,
            }])
        })
    }
}

#[cfg(test)]
mod tests;
