//! The decoder's `inv_r` from the last encoder net's outputs.
//!
//! The decoder normalises each cross-attention key per head (RMS norm); the
//! chip gets the reciprocal rms of every (layer, head, frame) key as an
//! input, `inv_r` [layers * heads, S]. The last encoder net computes the
//! keys' mean squares `ms` [S, layers * heads], head j's keys scaled by
//! `khead[j]` to fit its 16-bit output; the host takes
//! `inv_r = khead / sqrt(ms + eps)`, 0 for the padding frames.
//!
//! In about 4 % of frames a few channels of the encoder output are huge
//! (rms ~40 instead of ~0.7); there some heads' keys are tiny and `ms` keeps
//! only a few levels of them. Frames where any head's `inv_r` exceeds `fix`
//! get their mean squares from `enc_in` on the host instead (~3 frames per
//! window): normalise the frame, project it with the cross-key weights, mean
//! square per head.
//!
//! The arithmetic follows the Python reference (numpy, float32) step by
//! step, including numpy's pairwise summation for the means and its einsum
//! accumulation order on aarch64 for the projection, so `inv_r` comes out
//! bit-identical (checked on chip outputs, `tests.rs`).

/// numpy's EPS of the reference, as the float32 numpy rounds it to.
const EPS: f32 = 2.44140625e-10_f64 as f32;

/// numpy's pairwise summation of a contiguous float32 row
/// (`pairwise_sum_FLOAT`, block size 128, 8 accumulators).
pub(crate) fn pairwise_sum(a: &[f32]) -> f32 {
    let n = a.len();
    if n < 8 {
        let mut r = -0.0f32;
        for &v in a {
            r += v;
        }
        r
    } else if n <= 128 {
        let mut r = [0.0f32; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &v in &a[i..] {
            res += v;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// numpy's float32 einsum dot product of two contiguous rows
/// (`sum_of_products_contig_contig_outstride0_two` with 128-bit SIMD, as
/// on aarch64): 4 lanes, 16 values per round fused-multiply-added from the
/// last vector to the first, the lanes summed pairwise at the end.
fn einsum_dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 4];
    let n = a.len() - a.len() % 16;
    for k in (0..n).step_by(16) {
        for (l, acc) in acc.iter_mut().enumerate() {
            let mut t = *acc;
            for v in (0..4).rev() {
                t = a[k + 4 * v + l].mul_add(b[k + 4 * v + l], t);
            }
            *acc = t;
        }
    }
    for k in (n..a.len()).step_by(4) {
        for (l, acc) in acc.iter_mut().enumerate() {
            if k + l < a.len() {
                *acc = a[k + l].mul_add(b[k + l], *acc);
            }
        }
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

/// `x.mean(-1)` of a contiguous float32 row.
fn mean(a: &[f32]) -> f32 {
    pairwise_sum(a) / a.len() as f32
}

/// `inv_r` [heads, S] (heads = layers x decoder heads, the order the
/// decoder takes) from `ms` [S, heads], with the first `valid` frames used.
/// `enc_in` [S, C] is the decoder's encoder input (= normalised states /
/// `enc_scale`), `ck` [heads * key_dim, C] the cross-key weights.
pub fn inv_r(
    ms: &[f32],
    valid: usize,
    khead: &[f32],
    enc_in: &[f32],
    enc_scale: &[f32],
    ck: &[f32],
    fix: f32,
) -> Vec<f32> {
    let j = khead.len();
    let s = ms.len() / j;
    let c = enc_scale.len();
    let valid = valid.min(s);
    // [S, heads] as numpy holds it until the final transpose
    let mut inv = vec![0.0f32; s * j];
    for f in 0..valid {
        for (h, &kh) in khead.iter().enumerate() {
            let m = ms[f * j + h].max(0.0);
            inv[f * j + h] = kh / (m + EPS * kh * kh).sqrt();
        }
    }
    if fix > 0.0 {
        let key_dim = ck.len() / (j * c);
        let mut e = vec![0.0f32; c];
        let mut sq = vec![0.0f32; c];
        let mut k = vec![0.0f32; key_dim];
        for f in 0..valid {
            if !inv[f * j..(f + 1) * j].iter().any(|&v| v > fix) {
                continue;
            }
            for ((d, &x), &sc) in e.iter_mut().zip(&enc_in[f * c..(f + 1) * c]).zip(enc_scale) {
                *d = x * sc;
            }
            for (q, &v) in sq.iter_mut().zip(&e) {
                *q = v * v;
            }
            let r = (mean(&sq) + EPS).sqrt();
            for v in e.iter_mut() {
                *v /= r;
            }
            for h in 0..j {
                for (d, kv) in k.iter_mut().enumerate() {
                    let w = &ck[(h * key_dim + d) * c..(h * key_dim + d + 1) * c];
                    let v = einsum_dot(&e, w);
                    *kv = v * v;
                }
                inv[f * j + h] = 1.0 / (mean(&k) + EPS).sqrt();
            }
        }
    }
    // transpose to [heads, S]
    let mut out = vec![0.0f32; s * j];
    for f in 0..s {
        for h in 0..j {
            out[h * s + f] = inv[f * j + h];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairwise_sum_matches_numpy_order() {
        // 1e8 + 1 + 1 ... in f32: the order of the additions shows.
        let mut a = vec![1.0f32; 300];
        a[0] = 1e8;
        assert_eq!(pairwise_sum(&a), 100000288.0, "numpy's a.sum()");
        assert_eq!(pairwise_sum(&[1.0, 2.0, 3.0]), 6.0);
        // v[k] = ((k^2 * 31 + 7) % 1013) / 7 - 72 in float32; numpy's sum() and mean(), as float32 bits
        for (n, sum, mean) in [
            (768, 0xc369db66, 0xbe9be799),
            (128, 0x442776dc, 0x40a776dc),
            (300, 0x42e52494, 0x3ec38907),
            (13, 0xc3572492, 0xc1846546),
        ] {
            let v: Vec<f32> = (0..n)
                .map(|k: usize| ((k * k * 31 + 7) % 1013) as f32 / 7.0 - 72.0)
                .collect();
            assert_eq!(pairwise_sum(&v).to_bits(), sum, "sum of {n}");
            assert_eq!(super::mean(&v).to_bits(), mean, "mean of {n}");
        }
    }

    #[test]
    fn inv_r_layout_padding_and_fix() {
        // 2 heads, 3 frames (2 valid), C = 2, key_dim 1
        let khead = [1.0, 2.0];
        let ms = [4.0, 16.0, 1e-9, 1.0, 7.0, 7.0];
        let enc_scale = [1.0, 1.0];
        let enc_in = [1.0, 0.0, 3.0, 4.0, 0.0, 0.0];
        let ck = [1.0, 0.0, 0.0, 1.0];
        let out = inv_r(&ms, 2, &khead, &enc_in, &enc_scale, &ck, 0.0);
        assert_eq!(out.len(), 6);
        assert!((out[0] - 0.5).abs() < 1e-6 && (out[3] - 0.5).abs() < 1e-6);
        assert!(out[1] > 1e3, "tiny ms -> huge inv_r without the fix");
        assert_eq!((out[2], out[5]), (0.0, 0.0));
        let out = inv_r(&ms, 2, &khead, &enc_in, &enc_scale, &ck, 60.0);
        // frame 1 recomputed: e = (3, 4) / rms 3.5355 -> keys 0.8485, 1.1314
        assert!((out[1] - 1.0 / 0.848_528_1).abs() < 1e-4, "{}", out[1]);
        assert!((out[4] - 1.0 / 1.131_370_8).abs() < 1e-4, "{}", out[4]);
        assert!((out[0] - 0.5).abs() < 1e-6, "frame 0 untouched");
    }
}
