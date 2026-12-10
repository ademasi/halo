//! Greedy decoding with the decoder step net: one token per call, the
//! self-attention KV cache in the net's input buffers (the host writes each
//! step's new K/V row back), the cross-attention keys and values computed on
//! the chip from `enc` and `inv_r`, which stay in place for the window.
//!
//! The decoder net, per step:
//! - in: `tok` [1, 1, E] (the current token's embedding) and `tok_n` (the
//!   same divided by its rms), `cos`, `sin` [1, 1, H * D] (its RoPE row,
//!   repeated per head), `past_k{i}`, `past_v{i}` [1, L, W] per layer i,
//!   `bias` [1, 1, H * (L + 1)] (per head: 1 for the filled cache slots, 0
//!   for the empty ones, then 1 for the current token: a multiplicative
//!   mask), `enc` [1, S, C], `inv_r` [1, 1, layers * H * S], `enc_keep`
//!   [1, 1, H * S] (1 for the window's encoder frames, 0 for the padding);
//! - out: `logits` [1, 1, V], `new_k`, `new_v` [1, layers, W].
//!
//! The first P prompt tokens ("▁ <|startofcontext|> <|startoftranscript|>
//! <|pnc|>") carry a huge activation that every later token attends to (an
//! attention sink). The quantized net cannot reproduce it, but their K/V
//! hardly depend on the audio: the host writes constants into those slots
//! once and the chip starts at position P.

use super::{Manifest, Nets, Port, bad, read, read_f32};
use crate::Result;

pub(super) struct Ports {
    tok: Port,
    tok_n: Port,
    cos: Port,
    sin: Port,
    past_k: Vec<Port>,
    past_v: Vec<Port>,
    bias: Port,
    enc: Port,
    inv_r: Port,
    enc_keep: Port,
    logits: Port,
    new_k: Port,
    new_v: Port,
}

pub(super) struct Decoder {
    p: Ports,
    hidden: usize,
    heads: usize,
    head_dim: usize,
    /// Cache slots.
    slots: usize,
    /// Cache row width (KV heads x head dim).
    width: usize,
    /// [vocab][hidden]
    embed: Vec<f32>,
    embed_rms: Vec<f32>,
    /// [max_pos][head_dim]
    cos: Vec<f32>,
    sin: Vec<f32>,
    /// [P][layers][width]
    prefix_k: Vec<f32>,
    prefix_v: Vec<f32>,
    prefix_len: usize,
    /// Cache rows from here on may hold a previous window's values.
    dirty: usize,
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let man = u32::from(h & 0x3ff);
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, _) => {
            // subnormal: normalise
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
        (31, 0) => sign | 0x7f80_0000,
        (31, _) => sign | 0x7fc0_0000,
        _ => sign | ((exp + 127 - 15) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

impl Decoder {
    /// `s`, `c`: encoder frames and channels; `heads`: decoder layers x heads.
    pub(super) fn new(m: &Manifest, s: usize, c: usize, heads: usize, vocab: usize) -> Result<Self> {
        let d = &m.decoder;
        let past = |kind: &str| -> Vec<Port> { (0..).map_while(|i| d.input(&format!("{kind}{i}")).ok()).collect() };
        let p = Ports {
            tok: d.input("tok")?,
            tok_n: d.input("tok_n")?,
            cos: d.input("cos")?,
            sin: d.input("sin")?,
            past_k: past("past_k"),
            past_v: past("past_v"),
            bias: d.input("bias")?,
            enc: d.input("enc")?,
            inv_r: d.input("inv_r")?,
            enc_keep: d.input("enc_keep")?,
            logits: d.output("logits")?,
            new_k: d.output("new_k")?,
            new_v: d.output("new_v")?,
        };
        let check = |ok: bool, what: &str| if ok { Ok(()) } else { Err(bad(what)) };
        let layers = p.past_k.len();
        check(layers > 0 && p.past_v.len() == layers, "decoder caches")?;
        check(
            p.new_k.len.is_multiple_of(layers) && p.new_v.len == p.new_k.len,
            "new_k / new_v",
        )?;
        let width = p.new_k.len / layers;
        let slots = p.past_k[0].len / width;
        check(
            p.past_k.iter().chain(&p.past_v).all(|q| q.len == slots * width),
            "cache lengths",
        )?;
        check(p.enc.len == s * c && p.inv_r.len == s * heads, "enc / inv_r lengths")?;
        check(
            p.enc_keep.len.is_multiple_of(s) && p.bias.len.is_multiple_of(slots + 1),
            "enc_keep / bias lengths",
        )?;
        let dec_heads = p.enc_keep.len / s;
        check(
            p.bias.len == dec_heads * (slots + 1) && heads.is_multiple_of(dec_heads),
            "decoder heads",
        )?;
        check(p.logits.len == vocab, "logits are not the vocabulary")?;
        let hidden = p.tok.len;
        check(
            p.tok_n.len == hidden && p.cos.len.is_multiple_of(dec_heads) && p.sin.len == p.cos.len,
            "tok / cos",
        )?;
        let head_dim = p.cos.len / dec_heads;
        let embed = match m.embed_dtype.as_str() {
            "f32" => read_f32(m, &m.embed, None)?,
            "f16" | "bf16" => {
                let bf = m.embed_dtype == "bf16";
                read(m, &m.embed)?
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| {
                        let h = u16::from_le_bytes(*b);
                        if bf {
                            f32::from_bits(u32::from(h) << 16)
                        } else {
                            f16_to_f32(h)
                        }
                    })
                    .collect()
            }
            other => return Err(bad(format!("embed_dtype {other}"))),
        };
        check(embed.len() == vocab * hidden, "embedding size")?;
        let embed_rms = read_f32(m, &m.embed_rms, Some(vocab))?;
        let rope = read_f32(m, &m.rope, None)?;
        let (cos, sin) = rope.split_at(rope.len() / 2);
        check(
            cos.len() % head_dim == 0 && cos.len() / head_dim > slots,
            "RoPE table shorter than the cache",
        )?;
        let prefix_len = m.prefix.ids.len();
        let n = prefix_len * layers * width;
        check(prefix_len < slots, "prefix longer than the cache")?;
        Ok(Self {
            hidden,
            heads: dec_heads,
            head_dim,
            slots,
            width,
            embed,
            embed_rms,
            cos: cos.to_vec(),
            sin: sin.to_vec(),
            prefix_k: read_f32(m, &m.prefix.k, Some(n))?,
            prefix_v: read_f32(m, &m.prefix.v, Some(n))?,
            prefix_len,
            dirty: slots,
            p,
        })
    }

    fn layers(&self) -> usize {
        self.p.past_k.len()
    }

    /// Fills the caches once: the prefix rows, zeros after them.
    pub(super) fn init(&self, nets: &mut dyn Nets, net: usize) -> Result<()> {
        let (w, nl, pl) = (self.width, self.layers(), self.prefix_len);
        let zeros = vec![0.0f32; (self.slots - pl) * w];
        for i in 0..nl {
            for (port, pre) in [(self.p.past_k[i], &self.prefix_k), (self.p.past_v[i], &self.prefix_v)] {
                for r in 0..pl {
                    nets.set(net, port.i, r * w, &pre[(r * nl + i) * w..(r * nl + i + 1) * w])?;
                }
                nets.set(net, port.i, pl * w, &zeros)?;
            }
        }
        Ok(())
    }

    /// Greedy decoding of one window after `prompt`. `penalty` > 1 applies
    /// the usual repetition penalty to the tokens already generated. Stops
    /// at `eos` or when the cache is full. Returns the generated ids (prompt
    /// and EOS excluded) and the number of steps.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn window(
        &mut self,
        nets: &mut dyn Nets,
        net: usize,
        enc: &[f32],
        inv_r: &[f32],
        valid: usize,
        prompt: &[u32],
        eos: u32,
        penalty: f32,
    ) -> Result<(Vec<u32>, usize)> {
        let (w, l, nl, pl, h) = (self.width, self.slots, self.layers(), self.prefix_len, self.heads);
        let p = &self.p;
        let s = p.enc_keep.len / h;
        nets.set(net, p.enc.i, 0, enc)?;
        nets.set(net, p.inv_r.i, 0, inv_r)?;
        nets.set(net, p.enc_keep.i, 0, &super::mask(s, valid).repeat(h))?;
        // The reference zeroes the whole cache per window: rows a previous window wrote go back to 0.
        if self.dirty > pl {
            let zeros = vec![0.0f32; (self.dirty - pl) * w];
            for port in p.past_k.iter().chain(&p.past_v) {
                nets.set(net, port.i, pl * w, &zeros)?;
            }
            self.dirty = pl;
        }
        let mut bias = vec![0.0f32; h * (l + 1)];
        for row in bias.chunks_exact_mut(l + 1) {
            row[..pl].fill(1.0);
            row[l] = 1.0;
        }
        let (hd, e) = (self.head_dim, self.hidden);
        let mut tok = vec![0.0f32; e];
        let mut tok_n = vec![0.0f32; e];
        let (mut cos, mut sin) = (vec![0.0f32; h * hd], vec![0.0f32; h * hd]);
        let (mut new_k, mut new_v) = (vec![0.0f32; nl * w], vec![0.0f32; nl * w]);
        let mut logits = vec![0.0f32; p.logits.len];
        let mut ids = prompt.to_vec();
        let (mut pos, mut steps) = (pl, 0usize);
        loop {
            let t = ids[pos] as usize;
            tok.copy_from_slice(&self.embed[t * e..(t + 1) * e]);
            let rms = self.embed_rms[t];
            for (n, v) in tok_n.iter_mut().zip(&tok) {
                *n = v / rms;
            }
            for k in 0..h {
                cos[k * hd..(k + 1) * hd].copy_from_slice(&self.cos[pos * hd..(pos + 1) * hd]);
                sin[k * hd..(k + 1) * hd].copy_from_slice(&self.sin[pos * hd..(pos + 1) * hd]);
            }
            nets.set(net, p.tok.i, 0, &tok)?;
            nets.set(net, p.tok_n.i, 0, &tok_n)?;
            nets.set(net, p.cos.i, 0, &cos)?;
            nets.set(net, p.sin.i, 0, &sin)?;
            nets.set(net, p.bias.i, 0, &bias)?;
            nets.run(net)?;
            steps += 1;
            nets.get(net, p.new_k.i, &mut new_k)?;
            nets.get(net, p.new_v.i, &mut new_v)?;
            self.dirty = self.dirty.max(pos + 1);
            for i in 0..nl {
                nets.set(net, p.past_k[i].i, pos * w, &new_k[i * w..(i + 1) * w])?;
                nets.set(net, p.past_v[i].i, pos * w, &new_v[i * w..(i + 1) * w])?;
            }
            for row in bias.chunks_exact_mut(l + 1) {
                row[pos] = 1.0;
            }
            pos += 1;
            if pos < ids.len() {
                if pos >= l {
                    break;
                }
                continue;
            }
            nets.get(net, p.logits.i, &mut logits)?;
            if penalty != 1.0 {
                let mut seen = std::collections::HashSet::new();
                for &id in &ids[prompt.len()..] {
                    if seen.insert(id) {
                        let v = &mut logits[id as usize];
                        *v = if *v > 0.0 { *v / penalty } else { *v * penalty };
                    }
                }
            }
            let next = argmax(&logits);
            if next == eos || pos >= l {
                if next != eos {
                    ids.push(next);
                }
                break;
            }
            ids.push(next);
        }
        Ok((ids.split_off(prompt.len()), steps))
    }
}

/// Index of the first largest value (numpy's argmax).
pub(super) fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
    }

    #[test]
    fn argmax_takes_the_first_maximum() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, -1.0]), 1);
        assert_eq!(argmax(&[-2.0]), 0);
    }
}
