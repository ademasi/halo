//! Parakeet TDT 0.6B v3 family (FluidVoice's Fluid Speech Pro) with every
//! layer on the chip as classic HEFs. The host computes the log-mel
//! features (the same front end as Cohere's, [`crate::cohere::mel`]), chains
//! the encoder nets, and walks the TDT decoder: one decoder-step call per
//! emitted token, the host taking the argmaxes.
//!
//! Per 10 s window:
//! 1. log-mel on the host;
//! 2. the subsampling net, the FrameCleaner net, then the conformer block
//!    nets in order (each net's output is the next one's input); the last
//!    one ends in the joint's encoder projection `enc` [S, 640];
//! 3. greedy TDT ([`Self::decode`]): the decoder step net runs the
//!    prediction LSTM on the last token and the joint over a W-frame slice
//!    of `enc` starting at the next frame to read, and returns the new state
//!    and the slice's token and duration logits; the host takes the argmaxes,
//!    skips blanks by their duration, and calls again when it emits a token
//!    or leaves the slice.
//!
//! A model is a directory with a `parakeet.json` manifest ([`Manifest`]);
//! the catalog's `hef` field points at that file. Longer audio is cut at
//! pauses into windows of at most the encoder's length (`chunked.rs`).

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::Deserialize;

use crate::chunked::{self, SAMPLE_RATE};
use crate::cohere::mel::{HOP, Mel, N_MELS};
use crate::cohere::vocab::Vocab;
use crate::cohere::{Net, Nets, Port, enc_len};
use crate::{Asr, AsrEvent, AsrOptions, Error, Result, Segment};

/// Chunks whose 95th-percentile 20 ms level is below this (dBFS) are skipped
/// (as for Cohere: only near-digital silence).
const SILENCE_DB: f32 = -75.0;
/// Seconds per encoder frame (8x subsampling of 10 ms mel frames).
const FRAME_S: f32 = 0.08;

/// `parakeet.json`. Paths are relative to its directory.
#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub model: String,
    /// Must be "parakeet-tdt".
    pub kind: String,
    /// Subsampling: feats_t [1, 1, frames, 128], m1, m2 -> x [1, S, C].
    pub front: Net,
    /// FrameCleaner: x, cleaner_mask [1, S, C] -> y [1, S, C].
    pub cleaner: Net,
    /// Conformer block nets in order: x, frame_mask [1, S, 1], key_mask
    /// [1, S, heads * S] -> y [1, S, C]; the last one outputs enc [1, S, P].
    pub blocks: Vec<Net>,
    /// Decoder step: emb, h0, c0, h1, c1 [1, 1, P], enc [1, W, P] -> h0o,
    /// c0o, h1o, c1o, ltok [1, W, vocab + 1], ldur [1, W, durations].
    pub decoder: Net,
    /// [vocab + 1][P] f32: the prediction net's embeddings (the blank row is
    /// never read).
    pub embed: PathBuf,
    /// [257][128] f32.
    pub mel_filters: PathBuf,
    pub tokenizer: PathBuf,
    /// Frames each duration class advances.
    pub durations: Vec<usize>,
    #[serde(default = "default_max_symbols")]
    pub max_symbols: usize,
    #[serde(skip)]
    pub dir: PathBuf,
}

fn default_max_symbols() -> usize {
    10
}

fn bad(what: impl std::fmt::Display) -> Error {
    Error::Runtime(format!("parakeet manifest: {what}"))
}

impl Manifest {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::Runtime(format!("{}: {e}", path.display())))?;
        let mut m: Self =
            serde_json::from_str(&text).map_err(|e| Error::Runtime(format!("{}: {e}", path.display())))?;
        m.dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        if m.kind != "parakeet-tdt" {
            return Err(bad(format!("kind {:?}, expected \"parakeet-tdt\"", m.kind)));
        }
        if m.blocks.is_empty() {
            return Err(bad("no encoder blocks"));
        }
        if m.durations.is_empty() || m.max_symbols == 0 {
            return Err(bad("durations / max_symbols"));
        }
        Ok(m)
    }

    pub fn path(&self, p: &Path) -> PathBuf {
        self.dir.join(p)
    }

    /// The nets in [`Nets`] order: subsampling, cleaner, blocks, decoder.
    pub fn nets(&self) -> Vec<&Net> {
        [&self.front, &self.cleaner]
            .into_iter()
            .chain(&self.blocks)
            .chain(std::iter::once(&self.decoder))
            .collect()
    }

    /// Every file the model needs, for the catalog's size estimate.
    pub fn files(&self) -> Vec<PathBuf> {
        [&self.embed, &self.mel_filters, &self.tokenizer]
            .into_iter()
            .chain(self.nets().into_iter().map(|n| &n.hef))
            .map(|p| self.path(p))
            .collect()
    }
}

/// True if the manifest at `path` is a Parakeet one (`"kind":
/// "parakeet-tdt"`), so the backend can tell it from a Cohere manifest.
pub fn is_parakeet_manifest(path: &Path) -> bool {
    #[derive(Deserialize)]
    struct Kind {
        #[serde(default)]
        kind: String,
    }
    std::fs::read_to_string(path)
        .ok()
        .and_then(|t| serde_json::from_str::<Kind>(&t).ok())
        .is_some_and(|k| k.kind == "parakeet-tdt")
}

fn half(n: usize) -> usize {
    if n == 0 { 0 } else { (n - 1) / 2 + 1 }
}

fn mask(n: usize, valid: usize) -> Vec<f32> {
    (0..n).map(|i| if i < valid { 1.0 } else { 0.0 }).collect()
}

fn read_f32(m: &Manifest, p: &Path, len: Option<usize>) -> Result<Vec<f32>> {
    let path = m.path(p);
    let b = std::fs::read(&path).map_err(|e| Error::Runtime(format!("{}: {e}", path.display())))?;
    let v: Vec<f32> = b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    match len {
        Some(n) if v.len() != n => Err(bad(format!("{}: {} values, expected {n}", p.display(), v.len()))),
        _ => Ok(v),
    }
}

/// First index of the largest value (numpy's argmax).
fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

struct Front {
    feats: Port,
    m1: Port,
    m2: Port,
    out: Port,
}

struct Cleaner {
    x: Port,
    mask: Port,
    y: Port,
}

struct Block {
    x: Port,
    frame_mask: Port,
    key_mask: Port,
    /// y, or enc for the last block.
    y: Port,
}

/// Decoder step ports: emb, h0, c0, h1, c1, enc in; h0o, c0o, h1o, c1o,
/// ltok, ldur out.
pub(crate) struct Step {
    pub(crate) emb: Port,
    pub(crate) state_in: [Port; 4],
    pub(crate) enc: Port,
    pub(crate) state_out: [Port; 4],
    pub(crate) ltok: Port,
    pub(crate) ldur: Port,
}

/// The greedy TDT walk over one window's encoder projection with the
/// decoder step net `net`.
pub(crate) struct Walker {
    /// Prediction / joint width.
    pub(crate) p: usize,
    /// Encoder frames the decoder step scores per call.
    pub(crate) w: usize,
    /// Token classes, blank (the last) included.
    pub(crate) v: usize,
    pub(crate) durations: Vec<usize>,
    pub(crate) max_symbols: usize,
    /// [v][p] embeddings.
    pub(crate) embed: Vec<f32>,
    pub(crate) net: usize,
    pub(crate) step: Step,
}

/// One window's greedy TDT result.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Walk {
    pub ids: Vec<u32>,
    /// Encoder frame each token was emitted at.
    pub frames: Vec<usize>,
    /// The frame after the last token (its frame plus its duration).
    pub end: usize,
    /// Decoder step calls.
    pub calls: usize,
}

struct StepOut {
    state: [Vec<f32>; 4],
    ltok: Vec<f32>,
    ldur: Vec<f32>,
}

/// At most this many tokens per window (NeMo-free safety cap; 10 s of
/// speech is ~60).
const MAX_TOKENS: usize = 400;

impl Walker {
    /// One decoder step call: `emb` and `state` in, the slice of `enc` from
    /// frame `t0` (zeros past the window); the new state and the slice's
    /// logits into `out`.
    fn call<N: Nets>(
        &self,
        n: &mut N,
        emb: &[f32],
        state: &[Vec<f32>; 4],
        enc: &[f32],
        t0: usize,
        out: &mut StepOut,
    ) -> Result<()> {
        let (p, w, d, st) = (self.p, self.w, self.net, &self.step);
        n.set(d, st.emb.i, 0, emb)?;
        for (q, v) in st.state_in.iter().zip(state) {
            n.set(d, q.i, 0, v)?;
        }
        let have = enc.len() / p;
        let mut slice = vec![0.0f32; w * p];
        let k = have.saturating_sub(t0).min(w);
        slice[..k * p].copy_from_slice(&enc[t0 * p..(t0 + k) * p]);
        n.set(d, st.enc.i, 0, &slice)?;
        n.run(d)?;
        for (q, v) in st.state_out.iter().zip(out.state.iter_mut()) {
            n.get(d, q.i, v)?;
        }
        n.get(d, st.ltok.i, &mut out.ltok)?;
        n.get(d, st.ldur.i, &mut out.ldur)?;
        Ok(())
    }

    /// Greedy TDT over `nv` valid frames of `enc` [S, P] (NeMo's rule: a
    /// blank advances by its duration, at least 1; a token with duration 0
    /// stays on the frame, at most `max_symbols` times in a row). A call is
    /// made per emitted token, with the slice starting at the next frame to
    /// read, and with the same inputs again when a run of blanks leaves the
    /// slice.
    pub(crate) fn decode<N: Nets>(&self, n: &mut N, enc: &[f32], nv: usize) -> Result<Walk> {
        let (p, w, v) = (self.p, self.w, self.v);
        let nd = self.durations.len();
        let blank = v - 1;
        let mut emb_in = vec![0.0f32; p];
        let mut st_in: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; p]);
        let mut out = StepOut {
            state: std::array::from_fn(|_| vec![0.0f32; p]),
            ltok: vec![0.0f32; w * v],
            ldur: vec![0.0f32; w * nd],
        };
        let (mut t, mut t0, mut sym) = (0usize, 0usize, 0usize);
        self.call(n, &emb_in, &st_in, enc, 0, &mut out)?;
        let mut calls = 1;
        let (mut ids, mut frames, mut end) = (Vec::new(), Vec::new(), 0);
        while t < nv && ids.len() < MAX_TOKENS {
            if t >= t0 + w {
                t0 = t;
                self.call(n, &emb_in, &st_in, enc, t0, &mut out)?;
                calls += 1;
            }
            let r = t - t0;
            let k = argmax(&out.ltok[r * v..(r + 1) * v]);
            let dur = self.durations[argmax(&out.ldur[r * nd..(r + 1) * nd])];
            if k == blank {
                t += dur.max(1);
                sym = 0;
                continue;
            }
            ids.push(k as u32);
            frames.push(t);
            if dur == 0 {
                sym += 1;
                if sym >= self.max_symbols {
                    t += 1;
                    sym = 0;
                }
            } else {
                t += dur;
                sym = 0;
            }
            end = t.max(frames[frames.len() - 1] + 1).min(nv);
            emb_in.copy_from_slice(&self.embed[k * p..(k + 1) * p]);
            st_in.clone_from(&out.state);
            if t < nv && ids.len() < MAX_TOKENS {
                t0 = t;
                self.call(n, &emb_in, &st_in, enc, t0, &mut out)?;
                calls += 1;
            }
        }
        Ok(Walk {
            ids,
            frames,
            end,
            calls,
        })
    }
}

/// Wall time of one window's stages, ms.
#[derive(Debug, Default, Clone, Copy)]
pub struct WindowTimes {
    pub mel: f64,
    pub encoder: f64,
    pub decoder: f64,
}

pub struct ParakeetAsr<N> {
    m: Manifest,
    nets: N,
    mel: Mel,
    vocab: Vocab,
    frames: usize,
    s: usize,
    c: usize,
    /// Prediction / joint width.
    p: usize,
    heads: usize,
    front: Front,
    cleaner: Cleaner,
    blocks: Vec<Block>,
    walker: Walker,
    /// Valid encoder frames the masks were last written for.
    masks_for: Option<usize>,
    debug: bool,
}

impl<N: Nets> ParakeetAsr<N> {
    pub fn new(m: Manifest, nets: N) -> Result<Self> {
        let check = |ok: bool, what: &str| if ok { Ok(()) } else { Err(bad(what)) };
        let f = &m.front;
        let front = Front {
            feats: f.input("feats_t")?,
            m1: f.input("m1")?,
            m2: f.input("m2")?,
            out: f.output("x")?,
        };
        let frames = front.feats.len / N_MELS;
        check(frames * N_MELS == front.feats.len, "feats_t is not [frames, 128]")?;
        check(
            front.m1.len == half(frames) && front.m2.len == half(half(frames)),
            "m1 / m2 lengths",
        )?;
        let s = enc_len(frames);
        let c = front.out.len / s.max(1);
        check(s > 0 && s * c == front.out.len, "x is not [S, C]")?;
        let cl = &m.cleaner;
        let cleaner = Cleaner {
            x: cl.input("x")?,
            mask: cl.input("cleaner_mask")?,
            y: cl.output("y")?,
        };
        check(
            cleaner.x.len == s * c && cleaner.mask.len == s * c && cleaner.y.len == s * c,
            "cleaner lengths",
        )?;
        let nb = m.blocks.len();
        let mut blocks = Vec::new();
        for (k, b) in m.blocks.iter().enumerate() {
            let blk = Block {
                x: b.input("x")?,
                frame_mask: b.input("frame_mask")?,
                key_mask: b.input("key_mask")?,
                y: b.output(if k + 1 == nb { "enc" } else { "y" })?,
            };
            check(blk.x.len == s * c, "block x length")?;
            check(k + 1 == nb || blk.y.len == s * c, "block y length")?;
            check(
                blk.frame_mask.len == s && blk.key_mask.len.is_multiple_of(s * s),
                "block mask lengths",
            )?;
            blocks.push(blk);
        }
        let heads = blocks[0].key_mask.len / (s * s);
        check(
            blocks.iter().all(|b| b.key_mask.len == heads * s * s),
            "key_mask lengths differ",
        )?;
        let p = blocks[nb - 1].y.len / s;
        check(p * s == blocks[nb - 1].y.len, "enc is not [S, P]")?;
        let d = &m.decoder;
        let step = Step {
            emb: d.input("emb")?,
            state_in: [d.input("h0")?, d.input("c0")?, d.input("h1")?, d.input("c1")?],
            enc: d.input("enc")?,
            state_out: [d.output("h0o")?, d.output("c0o")?, d.output("h1o")?, d.output("c1o")?],
            ltok: d.output("ltok")?,
            ldur: d.output("ldur")?,
        };
        let w = step.enc.len / p.max(1);
        check(w > 0 && w * p == step.enc.len && w <= s, "decoder enc is not [W, P]")?;
        check(
            step.emb.len == p && step.state_in.iter().chain(&step.state_out).all(|q| q.len == p),
            "decoder state lengths",
        )?;
        let v = step.ltok.len / w;
        check(v > 1 && v * w == step.ltok.len, "ltok is not [W, vocab + 1]")?;
        check(step.ldur.len == w * m.durations.len(), "ldur is not [W, durations]")?;
        let mel = Mel::new(&read_f32(&m, &m.mel_filters, None)?)?;
        let tok = std::fs::read(m.path(&m.tokenizer))
            .map_err(|e| Error::Runtime(format!("{}: {e}", m.tokenizer.display())))?;
        let vocab = Vocab::from_tokenizer_json(&String::from_utf8_lossy(&tok))?;
        check(vocab.len() + 1 >= v, "tokenizer smaller than the token logits")?;
        let embed = read_f32(&m, &m.embed, Some(v * p))?;
        let walker = Walker {
            p,
            w,
            v,
            durations: m.durations.clone(),
            max_symbols: m.max_symbols,
            embed,
            net: 2 + nb,
            step,
        };
        Ok(Self {
            frames,
            s,
            c,
            p,
            heads,
            front,
            cleaner,
            blocks,
            walker,
            mel,
            vocab,
            nets,
            m,
            masks_for: None,
            debug: std::env::var_os("HALO_PARAKEET_DEBUG").is_some(),
        })
    }

    pub fn manifest(&self) -> &Manifest {
        &self.m
    }

    /// Samples one window holds.
    pub fn window_len(&self) -> usize {
        self.frames * HOP
    }

    /// Transcribes one window (at most [`Self::window_len`] samples).
    pub fn window(&mut self, audio: &[f32]) -> Result<(Walk, WindowTimes)> {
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
            return Ok((Walk::default(), t));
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
        if self.masks_for != Some(v3) {
            self.masks_for = None;
            let m3 = mask(s, v3);
            let rows: Vec<f32> = m3.iter().flat_map(|&v| std::iter::repeat_n(v, c)).collect();
            n.set(1, self.cleaner.mask.i, 0, &rows)?;
            let row = m3.repeat(self.heads);
            for (k, b) in self.blocks.iter().enumerate() {
                n.set(2 + k, b.frame_mask.i, 0, &m3)?;
                for r in 0..s {
                    n.set(2 + k, b.key_mask.i, r * row.len(), &row)?;
                }
            }
            self.masks_for = Some(v3);
        }
        n.set(1, self.cleaner.x.i, 0, &x)?;
        n.run(1)?;
        n.get(1, self.cleaner.y.i, &mut x)?;
        let nb = self.blocks.len();
        for (k, b) in self.blocks.iter().enumerate() {
            n.set(2 + k, b.x.i, 0, &x)?;
            n.run(2 + k)?;
            if k + 1 < nb {
                n.get(2 + k, b.y.i, &mut x)?;
            }
        }
        let mut enc = vec![0.0f32; s * self.p];
        n.get(1 + nb, self.blocks[nb - 1].y.i, &mut enc)?;
        t.encoder = ms_since(t1);
        let t2 = Instant::now();
        let walk = self.walker.decode(&mut self.nets, &enc, v3)?;
        t.decoder = ms_since(t2);
        Ok((walk, t))
    }
}

fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

impl<N: Nets> Asr for ParakeetAsr<N> {
    /// The language is detected by the model (25 European languages); the
    /// option is accepted and ignored. Translation is not supported.
    fn transcribe(
        &mut self,
        pcm16k: &[f32],
        o: &AsrOptions,
        sink: &mut dyn FnMut(AsrEvent) -> ControlFlow<()>,
    ) -> Result<Vec<Segment>> {
        if o.translate {
            return Err(Error::Unsupported(format!("{} does not translate", self.m.model)));
        }
        let longest = self.window_len();
        // The retry penalty as the default: TDT has no repetition penalty, so
        // a looping window is never re-run.
        chunked::transcribe(
            pcm16k,
            longest,
            SILENCE_DB,
            chunked::CutAt::LatestPause,
            chunked::RETRY_PENALTY,
            sink,
            |audio, _penalty| {
                let (w, t) = self.window(audio)?;
                let text = self.vocab.decode(&w.ids);
                if self.debug {
                    eprintln!(
                        "parakeet: {} samples, {} tokens, {} decoder calls, mel {:.1} encoder {:.1} decoder {:.1} ms, ids {:?}",
                        audio.len(),
                        w.ids.len(),
                        w.calls,
                        t.mel,
                        t.encoder,
                        t.decoder,
                        w.ids
                    );
                }
                // Times from the token frames: the first token's frame to the
                // frame after the last one (the whole window if empty).
                let len = audio.len() as f32 / SAMPLE_RATE as f32;
                let (start, end) = match w.frames.first() {
                    Some(&a) => ((a as f32 * FRAME_S).min(len), (w.end as f32 * FRAME_S).min(len)),
                    None => (0.0, len),
                };
                Ok(vec![Segment { start, end, text }])
            },
        )
    }
}

#[cfg(test)]
mod tests;
