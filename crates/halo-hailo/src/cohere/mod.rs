//! Cohere Transcribe 2.0 Nano with every layer on the chip as classic HEFs,
//! not a Hailo GenAI model. The host computes the log-mel features, chains
//! the encoder nets, turns the last net's key mean squares into the
//! decoder's `inv_r`, keeps the decoder's KV cache, picks tokens and decodes
//! the text.
//!
//! Per 10 s window:
//! 1. log-mel on the host ([`mel`]);
//! 2. the front end net (subsampling), then the encoder block nets in order
//!    (each net's output is the next one's input); the last one also does
//!    the final norm and outputs the decoder's encoder input `enc_in` and
//!    the cross keys' mean squares `ms` ([`tail`]);
//! 3. host: `inv_r = khead / sqrt(ms)` (plus a recomputation for the few
//!    frames where the chip's `ms` is too coarse, [`tail::inv_r`]);
//! 4. the decoder step net, once per token, from position P: the first P
//!    prompt tokens' K/V are constants written by the host ([`decode`]).
//!
//! A model is a directory with a `cohere.json` manifest ([`Manifest`]); the
//! catalog's `hef` field points at that file. Longer audio is cut at pauses
//! into windows of at most the encoder's length (`chunked.rs`).
//!
//! This module is backend-independent: [`Nets`] runs the nets (HailoRT in
//! `hailo::cohere`).

pub mod decode;
pub mod mel;
pub mod tail;
pub mod vocab;

use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::Deserialize;

use crate::chunked::{self, SAMPLE_RATE};
use crate::{Asr, AsrEvent, AsrOptions, Error, Result, Segment};
use decode::Decoder;
use mel::{HOP, Mel, N_MELS};

/// Chunks whose 95th-percentile 20 ms level is below this (dBFS) are
/// skipped. Lower than Whisper's -50 dB: the features are normalised per
/// window and the model transcribes quiet recordings well (speech at
/// -62 dB in FLEURS); this skips only (near-)digital silence.
const SILENCE_DB: f32 = -75.0;

/// `cohere.json`. Paths are relative to its directory. Dimensions come from
/// the nets' tensor shapes.
#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub model: String,
    /// Prompt ids per language code, and "auto" (the model detects it).
    pub prompts: BTreeMap<String, Vec<u32>>,
    pub eos: u32,
    /// Subsampling front end: feats_t [1, 1, frames, 128], m1, m2 -> sub
    /// [1, S, C].
    pub front: Net,
    /// Encoder block nets in order: x [1, S, C], frame_mask [1, S, 1],
    /// key_mask [1, S, heads * S] -> y [1, S, C]; the last one outputs
    /// enc_in [1, S, C] and ms [1, S, layers * heads] instead.
    pub blocks: Vec<Net>,
    /// Decoder step: tok, tok_n, cos, sin, past_k0.., past_v0.., bias, enc,
    /// inv_r, enc_keep -> logits, new_k, new_v.
    pub decoder: Net,
    pub tail: Tail,
    pub prefix: Prefix,
    /// [C] f32: the front end's output times this is the first block's input.
    pub stream_scale: PathBuf,
    /// [C] f32: enc_in = encoder states / enc_scale.
    pub enc_scale: PathBuf,
    /// [layers * heads * key_dim][C] f32: the decoder's cross-key weights.
    pub ck: PathBuf,
    /// [vocab][hidden] token embeddings, `embed_dtype` (f32, f16 or bf16).
    pub embed: PathBuf,
    #[serde(default = "default_dtype")]
    pub embed_dtype: String,
    /// [vocab] f32: rms of each embedding row (tok_n = tok / rms).
    pub embed_rms: PathBuf,
    /// [max_pos][head_dim] f32 cos table, then the same for sin.
    pub rope: PathBuf,
    /// [257][128] f32.
    pub mel_filters: PathBuf,
    pub tokenizer: PathBuf,
    #[serde(skip)]
    pub dir: PathBuf,
}

fn default_dtype() -> String {
    "f32".into()
}

#[derive(Debug, Clone, Deserialize)]
pub struct Tail {
    /// Per decoder (layer, head): the scale of its keys in `ms`.
    pub khead: Vec<f32>,
    /// Frames where some inv_r exceeds this get it from enc_in on the host
    /// (0 = off).
    #[serde(default)]
    pub fix: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Prefix {
    /// The first prompt tokens, the same in every prompt.
    pub ids: Vec<u32>,
    /// [P][layers][kv width] f32 each: their K and V.
    pub k: PathBuf,
    pub v: PathBuf,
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
    /// ONNX name (x, key_mask, past_k0, logits, ...).
    pub name: String,
    /// HEF stream name; matched on its last `/` component.
    pub stream: String,
    /// ONNX shape.
    pub shape: Vec<usize>,
}

impl Tensor {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// (index, length) of a net's input or output.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Port {
    pub i: usize,
    pub len: usize,
}

fn bad(what: impl std::fmt::Display) -> Error {
    Error::Runtime(format!("cohere manifest: {what}"))
}

impl Net {
    fn find(v: &[Tensor], name: &str, hef: &Path) -> Result<Port> {
        v.iter()
            .position(|t| t.name == name)
            .map(|i| Port { i, len: v[i].len() })
            .ok_or_else(|| bad(format!("{}: no tensor {name}", hef.display())))
    }

    pub fn input(&self, name: &str) -> Result<Port> {
        Self::find(&self.inputs, name, &self.hef)
    }

    pub fn output(&self, name: &str) -> Result<Port> {
        Self::find(&self.outputs, name, &self.hef)
    }
}

impl Manifest {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::Runtime(format!("{}: {e}", path.display())))?;
        let mut m: Self =
            serde_json::from_str(&text).map_err(|e| Error::Runtime(format!("{}: {e}", path.display())))?;
        m.dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        if m.blocks.is_empty() {
            return Err(bad("no encoder blocks"));
        }
        Ok(m)
    }

    pub fn path(&self, p: &Path) -> PathBuf {
        self.dir.join(p)
    }

    /// The nets in [`Nets`] order: front end, blocks, decoder.
    pub fn nets(&self) -> Vec<&Net> {
        std::iter::once(&self.front)
            .chain(&self.blocks)
            .chain(std::iter::once(&self.decoder))
            .collect()
    }

    /// Every file the model needs, for the catalog's size estimate.
    pub fn files(&self) -> Vec<PathBuf> {
        let tables = [
            &self.stream_scale,
            &self.enc_scale,
            &self.ck,
            &self.embed,
            &self.embed_rms,
            &self.rope,
            &self.mel_filters,
            &self.tokenizer,
            &self.prefix.k,
            &self.prefix.v,
        ];
        tables
            .into_iter()
            .chain(self.nets().into_iter().map(|n| &n.hef))
            .map(|p| self.path(p))
            .collect()
    }
}

/// Runs the nets of a [`Manifest`]: net 0 is the front end, 1..=B the
/// blocks, B + 1 the decoder; inputs and outputs are indexed in the
/// manifest's order and hold ONNX-layout float values (a backend quantizes
/// them). Inputs keep their values between runs.
pub trait Nets: Send {
    /// Writes `x` into input `input` of net `net` from element `at`.
    fn set(&mut self, net: usize, input: usize, at: usize, x: &[f32]) -> Result<()>;
    fn run(&mut self, net: usize) -> Result<()>;
    fn get(&mut self, net: usize, output: usize, y: &mut [f32]) -> Result<()>;
}

/// Frames after one stride-2 conv (kernel 3, padding 1).
fn half(n: usize) -> usize {
    if n == 0 { 0 } else { (n - 1) / 2 + 1 }
}

/// Encoder output frames for `frames` mel frames (three stride-2 stages).
pub fn enc_len(frames: usize) -> usize {
    half(half(half(frames)))
}

fn mask(n: usize, valid: usize) -> Vec<f32> {
    (0..n).map(|i| if i < valid { 1.0 } else { 0.0 }).collect()
}

fn read(m: &Manifest, p: &Path) -> Result<Vec<u8>> {
    let p = m.path(p);
    std::fs::read(&p).map_err(|e| Error::Runtime(format!("{}: {e}", p.display())))
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn read_f32(m: &Manifest, p: &Path, len: Option<usize>) -> Result<Vec<f32>> {
    let v = f32s(&read(m, p)?);
    match len {
        Some(n) if v.len() != n => Err(bad(format!("{}: {} values, expected {n}", p.display(), v.len()))),
        _ => Ok(v),
    }
}

/// Ports of the encoder nets.
struct Front {
    feats: Port,
    m1: Port,
    m2: Port,
    out: Port,
}

struct Block {
    x: Port,
    frame_mask: Port,
    key_mask: Port,
    /// y, or enc_in for the last block.
    y: Port,
}

/// Wall time of one window's stages, ms.
#[derive(Debug, Default, Clone, Copy)]
pub struct WindowTimes {
    pub mel: f64,
    pub encoder: f64,
    pub prep: f64,
    pub decoder: f64,
}

pub struct CohereAsr<N> {
    m: Manifest,
    nets: N,
    mel: Mel,
    vocab: vocab::Vocab,
    frames: usize,
    s: usize,
    c: usize,
    enc_heads: usize,
    front: Front,
    blocks: Vec<Block>,
    ms: Port,
    stream_scale: Vec<f32>,
    enc_scale: Vec<f32>,
    ck: Vec<f32>,
    dec: Decoder,
    /// Valid encoder frames the blocks' masks were last written for.
    masks_for: Option<usize>,
    debug: bool,
}

impl<N: Nets> CohereAsr<N> {
    pub fn new(m: Manifest, mut nets: N) -> Result<Self> {
        let f = &m.front;
        let front = Front {
            feats: f.input("feats_t")?,
            m1: f.input("m1")?,
            m2: f.input("m2")?,
            out: f.output("sub")?,
        };
        let frames = front.feats.len / N_MELS;
        let check = |ok: bool, what: &str| if ok { Ok(()) } else { Err(bad(what)) };
        check(frames * N_MELS == front.feats.len, "feats_t is not [frames, 128]")?;
        check(
            front.m1.len == half(frames) && front.m2.len == half(half(frames)),
            "m1 / m2 lengths",
        )?;
        let s = enc_len(frames);
        let c = front.out.len / s.max(1);
        check(s * c == front.out.len && s > 0, "sub is not [S, C]")?;
        let nb = m.blocks.len();
        let mut blocks = Vec::new();
        for (k, b) in m.blocks.iter().enumerate() {
            let blk = Block {
                x: b.input("x")?,
                frame_mask: b.input("frame_mask")?,
                key_mask: b.input("key_mask")?,
                y: b.output(if k + 1 == nb { "enc_in" } else { "y" })?,
            };
            check(blk.x.len == s * c && blk.y.len == s * c, "block x / y lengths")?;
            check(
                blk.frame_mask.len == s && blk.key_mask.len.is_multiple_of(s * s),
                "block mask lengths",
            )?;
            blocks.push(blk);
        }
        let enc_heads = blocks[0].key_mask.len / (s * s);
        check(
            blocks.iter().all(|b| b.key_mask.len == enc_heads * s * s),
            "key_mask lengths differ",
        )?;
        let ms = m.blocks[nb - 1].output("ms")?;
        let mel = Mel::new(&read_f32(&m, &m.mel_filters, None)?)?;
        let tok = read(&m, &m.tokenizer)?;
        let vocab = vocab::Vocab::from_tokenizer_json(&String::from_utf8_lossy(&tok))?;
        let stream_scale = read_f32(&m, &m.stream_scale, Some(c))?;
        let enc_scale = read_f32(&m, &m.enc_scale, Some(c))?;
        let heads = m.tail.khead.len();
        check(heads > 0 && ms.len == s * heads, "ms is not [S, khead]")?;
        let ck = read_f32(&m, &m.ck, None)?;
        check(
            !ck.is_empty() && ck.len() % (heads * c) == 0,
            "ck is not [heads * key_dim, C]",
        )?;
        let dec = Decoder::new(&m, s, c, heads, vocab.len())?;
        for (lang, p) in &m.prompts {
            check(
                p.len() > m.prefix.ids.len() && p.starts_with(&m.prefix.ids),
                &format!("prompt {lang} does not start with the prefix"),
            )?;
        }
        dec.init(&mut nets, 1 + nb)?;
        Ok(Self {
            frames,
            s,
            c,
            enc_heads,
            front,
            blocks,
            ms,
            stream_scale,
            enc_scale,
            ck,
            dec,
            mel,
            vocab,
            nets,
            m,
            masks_for: None,
            debug: std::env::var_os("HALO_COHERE_DEBUG").is_some(),
        })
    }

    pub fn manifest(&self) -> &Manifest {
        &self.m
    }

    /// Samples one window holds.
    pub fn window_len(&self) -> usize {
        self.frames * HOP
    }

    /// Transcribes one window (at most [`Self::window_len`] samples): the
    /// generated ids (prompt and EOS excluded), decoder steps and timings.
    pub fn window(&mut self, audio: &[f32], prompt: &[u32], penalty: f32) -> Result<(Vec<u32>, usize, WindowTimes)> {
        let (nf, s, c) = (self.frames, self.s, self.c);
        let mut t = WindowTimes::default();
        let t0 = Instant::now();
        if Mel::frames(audio.len()) > nf {
            return Err(Error::Runtime("window longer than the encoder's".into()));
        }
        let mut feats = vec![0.0f32; nf * N_MELS];
        let nv = self.mel.features(audio, nf, &mut feats);
        let v3 = enc_len(nv).min(s);
        t.mel = ms_since(t0);
        if nv < 2 {
            return Ok((Vec::new(), 0, t));
        }
        let t1 = Instant::now();
        let n = &mut self.nets;
        let f = &self.front;
        n.set(0, f.feats.i, 0, &feats)?;
        n.set(0, f.m1.i, 0, &mask(f.m1.len, half(nv)))?;
        n.set(0, f.m2.i, 0, &mask(f.m2.len, half(half(nv))))?;
        n.run(0)?;
        let mut x = vec![0.0f32; s * c];
        n.get(0, f.out.i, &mut x)?;
        for row in x.chunks_exact_mut(c) {
            for (v, sc) in row.iter_mut().zip(&self.stream_scale) {
                *v *= sc;
            }
        }
        if self.masks_for != Some(v3) {
            self.masks_for = None;
            let m3 = mask(s, v3);
            let row = m3.repeat(self.enc_heads);
            for (k, b) in self.blocks.iter().enumerate() {
                n.set(1 + k, b.frame_mask.i, 0, &m3)?;
                for r in 0..s {
                    n.set(1 + k, b.key_mask.i, r * row.len(), &row)?;
                }
            }
            self.masks_for = Some(v3);
        }
        for (k, b) in self.blocks.iter().enumerate() {
            n.set(1 + k, b.x.i, 0, &x)?;
            n.run(1 + k)?;
            n.get(1 + k, b.y.i, &mut x)?;
        }
        let nb = self.blocks.len();
        let mut ms = vec![0.0f32; self.ms.len];
        n.get(nb, self.ms.i, &mut ms)?;
        t.encoder = ms_since(t1);
        let t2 = Instant::now();
        let inv_r = tail::inv_r(
            &ms,
            v3,
            &self.m.tail.khead,
            &x,
            &self.enc_scale,
            &self.ck,
            self.m.tail.fix,
        );
        t.prep = ms_since(t2);
        let t3 = Instant::now();
        let (ids, steps) = self
            .dec
            .window(n, 1 + nb, &x, &inv_r, v3, prompt, self.m.eos, penalty)?;
        t.decoder = ms_since(t3);
        Ok((ids, steps, t))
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

fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

impl<N: Nets> Asr for CohereAsr<N> {
    fn transcribe(
        &mut self,
        pcm16k: &[f32],
        o: &AsrOptions,
        sink: &mut dyn FnMut(AsrEvent) -> ControlFlow<()>,
    ) -> Result<Vec<Segment>> {
        let prompt = self.prompt(o)?;
        let longest = self.window_len();
        chunked::transcribe(
            pcm16k,
            longest,
            SILENCE_DB,
            chunked::CutAt::LatestPause,
            1.0,
            sink,
            |audio, penalty| {
                let (ids, steps, t) = self.window(audio, &prompt, penalty.unwrap_or(1.0))?;
                let text = self.vocab.decode(&ids);
                if self.debug {
                    eprintln!(
                        "cohere: {:.2} s, {steps} steps, mel {:.1} encoder {:.1} prep {:.1} decoder {:.1} ms, ids {ids:?}",
                        audio.len() as f32 / SAMPLE_RATE as f32,
                        t.mel,
                        t.encoder,
                        t.prep,
                        t.decoder
                    );
                }
                Ok(vec![Segment {
                    start: 0.0,
                    end: audio.len() as f32 / SAMPLE_RATE as f32,
                    text,
                }])
            },
        )
    }
}

#[cfg(test)]
mod tests;
