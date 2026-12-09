//! Greedy decoding of Cohere Transcribe with the step decoder: one token per
//! call, the self-attention KV cache kept on the host and sent with every
//! step (design "a2" in cohere-hailo: the chip recomputes the cross K/V from
//! the encoder output each step, which costs less PCIe than sending them).
//!
//! The decoder net, per step:
//! - in: `tok` [1, 1, E] (embedding of the current token, a host lookup),
//!   `cos`, `sin` [1, 1, D] (its RoPE row), `past_k`, `past_v`
//!   [1, L, NKV * D] slot-major (NKV = layers x KV heads; slot t holds layer
//!   i, KV head j at (i * KV heads + j) * D), `bias` [1, 1, L + 1] (0 for filled
//!   cache slots, `neg` for empty ones, or 1 / 0 for a multiplicative mask;
//!   L + 1 entries, the last one, for the current token, always kept), `enc`
//!   [1, S, C], `enc_bias`
//!   [1, 1, S] (0 for the clip's encoder frames, `neg` for the padding);
//! - out: `logits` [1, 1, V], `new_k`, `new_v` [1, 1, NKV * D].
//!
//! Slot-major because that is the layout the Hailo DFC handles as plain 3-D
//! features (cohere-hailo `DecoderStepHailo`); a step's new K/V is one
//! contiguous copy into its slot.

use crate::Result;

/// Host tables: token embeddings (f16 bits) and the decoder's RoPE rows.
pub struct Tables {
    pub hidden: usize,
    pub head_dim: usize,
    /// [vocab][hidden], IEEE half bits.
    pub embed: Vec<u16>,
    /// [max_pos][head_dim]
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

impl Tables {
    fn embed_into(&self, id: u32, out: &mut [f32]) {
        let row = &self.embed[id as usize * self.hidden..(id as usize + 1) * self.hidden];
        for (o, &h) in out.iter_mut().zip(row) {
            *o = f16_to_f32(h);
        }
    }

    fn rope(&self, pos: usize) -> (&[f32], &[f32]) {
        let r = pos * self.head_dim..(pos + 1) * self.head_dim;
        (&self.cos[r.clone()], &self.sin[r])
    }

    pub fn max_pos(&self) -> usize {
        self.cos.len() / self.head_dim
    }
}

pub struct StepIn<'a> {
    pub tok: &'a [f32],
    pub cos: &'a [f32],
    pub sin: &'a [f32],
    pub past_k: &'a [f32],
    pub past_v: &'a [f32],
    pub bias: &'a [f32],
    pub enc: &'a [f32],
    pub enc_bias: &'a [f32],
}

pub struct StepOut {
    pub logits: Vec<f32>,
    pub new_k: Vec<f32>,
    pub new_v: Vec<f32>,
}

impl StepOut {
    pub fn new(vocab: usize, nkv: usize, head_dim: usize) -> Self {
        Self {
            logits: vec![0.0; vocab],
            new_k: vec![0.0; nkv * head_dim],
            new_v: vec![0.0; nkv * head_dim],
        }
    }
}

/// Shapes of one decoder net.
#[derive(Debug, Clone, Copy)]
pub struct StepShape {
    pub vocab: usize,
    /// Layers x KV heads.
    pub nkv: usize,
    /// Cache slots (prompt included).
    pub slots: usize,
    pub eos: u32,
    /// Mask values for a usable and an unusable slot / encoder frame: 0 and
    /// the negative bias the net was calibrated with (additive masks), or 1
    /// and 0 (the DFC's multiplicative softmax mask, `mask_mode` in the
    /// manifest).
    pub keep: f32,
    pub drop: f32,
}

/// Greedy decode after `prompt`; `step` runs the decoder net once.
/// `penalty` > 1 applies the usual repetition penalty to the tokens already
/// generated. Stops at EOS or when the cache is full. Returns the generated
/// ids (prompt and EOS excluded) and the number of steps.
pub fn greedy(
    t: &Tables,
    shape: StepShape,
    enc: &[f32],
    enc_bias: &[f32],
    prompt: &[u32],
    penalty: f32,
    step: &mut dyn FnMut(&StepIn, &mut StepOut) -> Result<()>,
) -> Result<(Vec<u32>, usize)> {
    let (d, l) = (t.head_dim, shape.slots);
    let mut past_k = vec![0.0f32; shape.nkv * l * d];
    let mut past_v = vec![0.0f32; shape.nkv * l * d];
    // One entry per cache slot plus the current token's own (always 0): the mask add then sits right before
    // the softmax, which is where the Hailo DFC can turn it into its multiplicative softmax mask.
    let mut bias = vec![shape.drop; l + 1];
    bias[l] = shape.keep;
    let mut tok = vec![0.0f32; t.hidden];
    let mut out = StepOut::new(shape.vocab, shape.nkv, d);
    let mut ids: Vec<u32> = prompt.to_vec();
    let (mut pos, mut steps) = (0usize, 0usize);
    assert!(!prompt.is_empty() && l < t.max_pos());
    loop {
        t.embed_into(ids[pos], &mut tok);
        let (cos, sin) = t.rope(pos);
        step(
            &StepIn {
                tok: &tok,
                cos,
                sin,
                past_k: &past_k,
                past_v: &past_v,
                bias: &bias,
                enc,
                enc_bias,
            },
            &mut out,
        )?;
        steps += 1;
        if pos == l {
            break; // cache full: nowhere to keep this token's K/V
        }
        let row = shape.nkv * d;
        past_k[pos * row..(pos + 1) * row].copy_from_slice(&out.new_k);
        past_v[pos * row..(pos + 1) * row].copy_from_slice(&out.new_v);
        bias[pos] = shape.keep;
        pos += 1;
        if pos < ids.len() {
            continue; // still feeding the prompt
        }
        if penalty > 1.0 {
            for &id in &ids[prompt.len()..] {
                let v = &mut out.logits[id as usize];
                *v = if *v > 0.0 { *v / penalty } else { *v * penalty };
            }
        }
        let next = argmax(&out.logits);
        if next == shape.eos {
            break;
        }
        ids.push(next);
    }
    Ok((ids.split_off(prompt.len()), steps))
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// IEEE 754 half to single precision.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let man = u32::from(h & 0x3ff);
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, _) => {
            // Subnormal: normalise.
            let shift = man.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | ((man << shift) & 0x3ff) << 13
        }
        (0x1f, _) => sign | 0x7f80_0000 | (man << 13),
        _ => sign | ((exp + 112) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats() {
        for (h, f) in [
            (0x3c00, 1.0),
            (0xc000, -2.0),
            (0x3555, 0.333_251_95),
            (0x0001, 5.960_464_5e-8),
            (0x03ff, 6.097_555e-5),
            (0x7bff, 65504.0),
            (0x0000, 0.0),
        ] {
            assert_eq!(f16_to_f32(h), f, "{h:#06x}");
        }
        assert!(f16_to_f32(0x7c00).is_infinite());
    }

    const E: usize = 4;
    const D: usize = 2;
    const NKV: usize = 3;

    fn tables() -> Tables {
        // Embedding of id i: [i, i, i, i] (exact in f16 for small i).
        let embed = (0..10u16)
            .flat_map(|i| {
                let h = if i == 0 {
                    0
                } else {
                    (15 + i.ilog2() as u16) << 10 | ((i << (10 - i.ilog2())) & 0x3ff)
                };
                [h; E]
            })
            .collect();
        let max_pos = 16;
        Tables {
            hidden: E,
            head_dim: D,
            embed,
            cos: (0..max_pos * D).map(|i| (i / D) as f32).collect(),
            sin: (0..max_pos * D).map(|i| -((i / D) as f32)).collect(),
        }
    }

    /// A fake decoder that checks the cache bookkeeping and emits `script`
    /// after the prompt.
    fn run(slots: usize, prompt: &[u32], script: &[u32], penalty: f32) -> (Vec<u32>, usize) {
        let t = tables();
        let shape = StepShape {
            vocab: 10,
            nkv: NKV,
            slots,
            eos: 3,
            keep: 0.0,
            drop: -50.0,
        };
        let mut calls = 0usize;
        let mut fed = Vec::new();
        let enc = [0.5f32; 6];
        let r = greedy(&t, shape, &enc, &[0.0; 3], prompt, penalty, &mut |inp, out| {
            let pos = calls;
            calls += 1;
            fed.push(inp.tok[0] as u32);
            assert!(inp.tok.iter().all(|&v| v == inp.tok[0]));
            assert_eq!(inp.cos, &[pos as f32; D]);
            assert_eq!(inp.sin, &[-(pos as f32); D]);
            assert_eq!(inp.bias.len(), slots + 1);
            assert_eq!(inp.bias[slots], 0.0);
            // Slots before pos are filled with what earlier steps returned.
            for s in 0..slots {
                assert_eq!(inp.bias[s], if s < pos { 0.0 } else { -50.0 }, "slot {s} at step {pos}");
                for h in 0..NKV {
                    let k = inp.past_k[(s * NKV + h) * D];
                    assert_eq!(k, if s < pos { (100 * s + h) as f32 } else { 0.0 });
                }
            }
            for h in 0..NKV {
                out.new_k[h * D..(h + 1) * D].fill((100 * pos + h) as f32);
                out.new_v[h * D..(h + 1) * D].fill(-1.0);
            }
            out.logits.fill(0.0);
            let n_gen = pos + 1 - prompt.len().min(pos + 1);
            if pos + 1 >= prompt.len() {
                out.logits[script.get(n_gen).copied().unwrap_or(3) as usize] = 1.0;
                out.logits[9] = 0.9; // runner-up
            }
            Ok(())
        })
        .unwrap();
        // The tokens fed are the prompt, then each generated token in turn.
        let mut expect = prompt.to_vec();
        expect.extend(&r.0);
        assert_eq!(
            &fed[..expect.len().min(fed.len())],
            &expect[..expect.len().min(fed.len())]
        );
        r
    }

    #[test]
    fn feeds_the_prompt_then_generates_until_eos() {
        let (ids, steps) = run(8, &[5, 6], &[7, 8, 3], 1.0);
        assert_eq!(ids, vec![7, 8]);
        assert_eq!(steps, 4); // 2 prompt steps (the 2nd yields 7), then 8, then EOS
    }

    #[test]
    fn stops_when_the_cache_is_full() {
        let (ids, steps) = run(4, &[5, 6], &[7, 8, 7, 8, 7, 8], 1.0);
        // Slots 0..4 hold 5, 6, 7, 8; the 5th step (token 7) has no slot.
        assert_eq!(ids, vec![7, 8, 7]);
        assert_eq!(steps, 5);
    }

    #[test]
    fn repetition_penalty_demotes_generated_tokens() {
        // Without penalty: 7 7 7 ...; with 1.2, the 2nd 7 (logit 1.0 / 1.2)
        // loses to the runner-up 9 (0.9).
        assert_eq!(run(6, &[5], &[7, 7, 3], 1.0).0, vec![7, 7]);
        assert_eq!(run(6, &[5], &[7, 7, 3], 1.2).0[..2], [7, 9]);
    }
}
