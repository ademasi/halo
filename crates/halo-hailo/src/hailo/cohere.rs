//! Cohere Transcribe on the chip: every net of the manifest as a
//! [`TensorNet`] on the shared VDevice, all configured at load and resident,
//! driven by [`crate::cohere::CohereAsr`].

use std::path::Path;

use super::DevicePtr;
use super::tensor::TensorNet;
use crate::cohere::{CohereAsr, Manifest, Nets};
use crate::{Asr, Result};

struct HailoCohere {
    /// Front end, blocks, decoder.
    nets: Vec<TensorNet>,
}

impl Nets for HailoCohere {
    fn set(&mut self, net: usize, input: usize, at: usize, x: &[f32]) -> Result<()> {
        self.nets[net].set(input, at, x)
    }

    fn run(&mut self, net: usize) -> Result<()> {
        self.nets[net].run()
    }

    fn get(&mut self, net: usize, output: usize, y: &mut [f32]) -> Result<()> {
        self.nets[net].get(output, y)
    }
}

/// `manifest`: the model's `cohere.json`.
pub(super) fn open_asr(dev: &DevicePtr, manifest: &Path) -> Result<Box<dyn Asr>> {
    let m = Manifest::load(manifest)?;
    let nets = m
        .nets()
        .into_iter()
        .map(|n| TensorNet::open(dev, &m.dir, n))
        .collect::<Result<_>>()?;
    Ok(Box::new(CohereAsr::new(m, HailoCohere { nets })?))
}

/// True if `hef` names a Cohere model (its manifest) rather than a HEF.
pub(super) fn is_manifest(hef: &Path) -> bool {
    hef.extension().is_some_and(|e| e == "json")
}

/// Host RAM while loading: the files, read whole, plus room for the
/// runtime.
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
