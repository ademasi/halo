//! Log-mel features of Cohere Transcribe, as its transformers feature
//! extractor computes them with dither off: preemphasis 0.97, centred STFT
//! (n_fft 512, hop 160, symmetric Hann of 400 zero-padded to 512, zero
//! padding), power spectrum, 128 slaney mel bands (the model's own filter
//! bank), `ln(x + 2^-24)`, then per-band mean/std over the clip's frames.
//!
//! Dither changes the near-silent bins only (the WER is the same without
//! it). The arithmetic is numpy's (f64), so the features match the Python
//! reference's numpy front end to the last float32 bit in practice.

use crate::{Error, Result};

pub const N_MELS: usize = 128;
pub const HOP: usize = 160;
const N_FFT: usize = 512;
const N_BINS: usize = N_FFT / 2 + 1;
const WIN: usize = 400;
const PREEMPH: f64 = 0.97;
const LOG_GUARD: f64 = 1.0 / 16_777_216.0; // 2^-24
const EPS: f64 = 1e-5;

pub struct Mel {
    /// Per FFT bin, its non-zero filter weights as (band, weight): a slaney
    /// bank touches at most two bands per bin, and skipping exact zeros
    /// leaves every sum bit-identical (same order, `x + 0.0 == x`).
    filters: Vec<Vec<(usize, f64)>>,
    window: [f64; N_FFT],
    fft: Fft,
}

impl Mel {
    /// `filters`: the model's mel filter bank, [257][128] row-major.
    pub fn new(filters: &[f32]) -> Result<Self> {
        if filters.len() != N_BINS * N_MELS {
            return Err(Error::Runtime(format!(
                "mel filter bank has {} values, expected {N_BINS} x {N_MELS}",
                filters.len()
            )));
        }
        let mut window = [0.0; N_FFT];
        let pad = (N_FFT - WIN) / 2;
        for (n, w) in window[pad..pad + WIN].iter_mut().enumerate() {
            *w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / (WIN - 1) as f64).cos();
        }
        Ok(Self {
            filters: filters
                .as_chunks::<N_MELS>()
                .0
                .iter()
                .map(|row| {
                    row.iter()
                        .enumerate()
                        .filter(|&(_, &v)| v != 0.0)
                        .map(|(m, &v)| (m, f64::from(v)))
                        .collect()
                })
                .collect(),
            window,
            fft: Fft::new(N_FFT),
        })
    }

    /// Frames a clip of `samples` samples yields.
    pub fn frames(samples: usize) -> usize {
        samples / HOP
    }

    /// Normalised features of `wav` (16 kHz mono) into `out`, laid out
    /// [n_frames][N_MELS] (the front end's feats_t [1, 1, T, 128] input),
    /// zero after the clip. Returns the number of valid frames. `wav` must not yield
    /// more than `n_frames` frames.
    pub fn features(&self, wav: &[f32], n_frames: usize, out: &mut [f32]) -> usize {
        let frames = Self::frames(wav.len());
        assert!(frames <= n_frames && out.len() == N_MELS * n_frames);
        out.fill(0.0);
        if frames == 0 {
            return 0;
        }
        // Preemphasis, then N_FFT/2 zeros on each side (centred frames).
        let half = N_FFT / 2;
        let mut x = vec![0.0f64; wav.len() + N_FFT];
        x[half] = f64::from(wav[0]);
        for i in 1..wav.len() {
            x[half + i] = f64::from(wav[i]) - PREEMPH * f64::from(wav[i - 1]);
        }
        let mut mel = vec![0.0f64; frames * N_MELS];
        let (mut re, mut im) = ([0.0f64; N_FFT], [0.0f64; N_FFT]);
        let mut power = [0.0f64; N_BINS];
        for t in 0..frames {
            let seg = &x[t * HOP..t * HOP + N_FFT];
            for k in 0..N_FFT {
                re[k] = seg[k] * self.window[k];
            }
            im.fill(0.0);
            self.fft.run(&mut re, &mut im);
            for k in 0..N_BINS {
                power[k] = re[k] * re[k] + im[k] * im[k];
            }
            let row = &mut mel[t * N_MELS..(t + 1) * N_MELS];
            for (&p, f) in power.iter().zip(&self.filters) {
                for &(m, w) in f {
                    row[m] += p * w;
                }
            }
            for v in row.iter_mut() {
                *v = (*v + LOG_GUARD).ln();
            }
        }
        // Per band: mean and (unbiased) std over the valid frames, summed
        // frame by frame as numpy does along axis 0.
        let denom = (frames.max(2) - 1) as f64;
        for m in 0..N_MELS {
            let mean = (0..frames).map(|t| mel[t * N_MELS + m]).sum::<f64>() / frames as f64;
            let var = (0..frames).map(|t| (mel[t * N_MELS + m] - mean).powi(2)).sum::<f64>() / denom;
            let std = var.sqrt() + EPS;
            for t in 0..frames {
                out[t * N_MELS + m] = ((mel[t * N_MELS + m] - mean) / std) as f32;
            }
        }
        frames
    }
}

/// Iterative radix-2 complex FFT of a fixed power-of-two size.
struct Fft {
    rev: Vec<usize>,
    twiddles: Vec<(f64, f64)>,
}

impl Fft {
    fn new(n: usize) -> Self {
        assert!(n.is_power_of_two());
        let bits = n.trailing_zeros();
        let rev = (0..n).map(|i| i.reverse_bits() >> (usize::BITS - bits)).collect();
        let twiddles = (0..n / 2)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / n as f64;
                (a.cos(), a.sin())
            })
            .collect();
        Self { rev, twiddles }
    }

    fn run(&self, re: &mut [f64], im: &mut [f64]) {
        let n = self.rev.len();
        for i in 0..n {
            let j = self.rev[i];
            if j > i {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let (half, step) = (len / 2, n / len);
            for start in (0..n).step_by(len) {
                for k in 0..half {
                    let (wr, wi) = self.twiddles[k * step];
                    let (a, b) = (start + k, start + k + half);
                    let tr = re[b] * wr - im[b] * wi;
                    let ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len <<= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_matches_a_direct_dft() {
        let n = 16;
        let x: Vec<f64> = (0..n)
            .map(|i| ((i * 7 % 5) as f64 - 2.0) * 0.3 + (i as f64 * 0.4).sin())
            .collect();
        let (mut re, mut im) = (x.clone(), vec![0.0; n]);
        Fft::new(n).run(&mut re, &mut im);
        for k in 0..n {
            let (mut dr, mut di) = (0.0, 0.0);
            for (t, v) in x.iter().enumerate() {
                let a = -2.0 * std::f64::consts::PI * (k * t) as f64 / n as f64;
                dr += v * a.cos();
                di += v * a.sin();
            }
            assert!((dr - re[k]).abs() < 1e-9 && (di - im[k]).abs() < 1e-9, "bin {k}");
        }
    }

    #[test]
    fn features_are_normalised_and_zero_padded() {
        // A flat filter bank is enough to check the layout and normalisation.
        let mel = Mel::new(&vec![0.01; N_BINS * N_MELS]).unwrap();
        let wav: Vec<f32> = (0..16_000)
            .map(|i| (i as f32 * 0.07).sin() * (1.0 + (i / 1600) as f32))
            .collect();
        let n_frames = 150;
        let mut out = vec![1.0; N_MELS * n_frames];
        let n = mel.features(&wav, n_frames, &mut out);
        assert_eq!(n, 100);
        for m in [0, 64, 127] {
            let row: Vec<f32> = (0..n_frames).map(|t| out[t * N_MELS + m]).collect();
            let mean = row[..n].iter().sum::<f32>() / n as f32;
            let var = row[..n].iter().map(|v| (v - mean).powi(2)).sum::<f32>() / (n - 1) as f32;
            assert!(mean.abs() < 1e-4, "mean {mean}");
            assert!((var - 1.0).abs() < 1e-2, "var {var}");
            assert!(row[n..].iter().all(|&v| v == 0.0));
        }
    }
}
