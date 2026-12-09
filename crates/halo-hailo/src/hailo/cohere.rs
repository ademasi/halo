//! Cohere Transcribe on the chip: every window's encoder and decoder as a
//! [`TensorNet`], driven by [`crate::cohere::CohereAsr`].

use std::path::Path;

use super::DevicePtr;
use super::tensor::{TensorNet, Times};
use crate::cohere::decode::{StepIn, StepOut};
use crate::cohere::{CohereAsr, CohereNets, EncoderIn, Manifest};
use crate::{Asr, Result};

struct HailoCohere {
    /// (encoder, decoder) per window.
    nets: Vec<(TensorNet, TensorNet)>,
}

impl CohereNets for HailoCohere {
    fn encode(&mut self, w: usize, i: &EncoderIn, enc: &mut [f32]) -> Result<()> {
        // key_bias as [1, 1, S], or [1, S, S] with identical rows (the DFC's input softmax mask wants the add
        // to take the input without a broadcast)
        let s = i.key_bias.len();
        let full: Vec<f32>;
        let key_bias = if self.nets[w].0.input_len("key_bias") == Some(s * s) {
            full = i.key_bias.repeat(s);
            &full[..]
        } else {
            i.key_bias
        };
        self.nets[w].0.run(
            &[
                ("features", i.features),
                ("feats_t", i.feats_t),
                ("m1", i.m1),
                ("m2", i.m2),
                ("m3", i.m3),
                ("key_bias", key_bias),
                ("frame_mask", i.m3), // [1, S, 1]: the conv modules' mask, same values as m3
            ],
            &mut [("enc", enc)],
        )
    }

    fn step(&mut self, w: usize, i: &StepIn, o: &mut StepOut) -> Result<()> {
        self.nets[w].1.run(
            &[
                ("tok", i.tok),
                ("cos", i.cos),
                ("sin", i.sin),
                ("past_k", i.past_k),
                ("past_v", i.past_v),
                ("bias", i.bias),
                ("enc", i.enc),
                ("enc_bias", i.enc_bias),
            ],
            &mut [
                ("logits", &mut o.logits),
                ("new_k", &mut o.new_k),
                ("new_v", &mut o.new_v),
            ],
        )
    }
}

impl HailoCohere {
    #[allow(dead_code)]
    fn times(&self) -> Vec<(Times, Times)> {
        self.nets.iter().map(|(e, d)| (e.times, d.times)).collect()
    }
}

/// `manifest`: the model's `cohere.json`.
pub(super) fn open_asr(dev: &DevicePtr, manifest: &Path) -> Result<Box<dyn Asr>> {
    let m = Manifest::load(manifest)?;
    let nets = m
        .windows
        .iter()
        .map(|w| {
            Ok((
                TensorNet::open(dev, &m.dir, &w.encoder)?,
                TensorNet::open(dev, &m.dir, &w.decoder)?,
            ))
        })
        .collect::<Result<_>>()?;
    Ok(Box::new(CohereAsr::new(m, HailoCohere { nets })?))
}

/// True if `hef` names a Cohere model (its manifest) rather than a HEF.
pub(super) fn is_manifest(hef: &Path) -> bool {
    hef.extension().is_some_and(|e| e == "json")
}

/// Host RAM while loading: the HEFs are read whole, plus the tables.
pub(super) fn host_mb_estimate(manifest: &Path) -> Option<u64> {
    let m = Manifest::load(manifest).ok()?;
    let bytes: u64 = m
        .files()
        .iter()
        .filter_map(|p| std::fs::metadata(p).ok())
        .map(|md| md.len())
        .sum();
    Some(bytes / (1024 * 1024) + 100)
}
