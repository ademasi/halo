//! Float tensor nets (cpp/tensor.cc) addressed in ONNX terms: inputs and
//! outputs by their ONNX name and shape, converted to and from the HEF's
//! stream layouts. A 4-D ONNX tensor [1, C, H, W] whose stream is (H, W, C)
//! is transposed; any other tensor must have its stream's size and keeps its
//! memory order (e.g. [1, S, 768] as (1, S, 768)), and is passed without a
//! copy.

use std::ffi::{CString, c_char, c_int};
use std::path::Path;

use super::{DevicePtr, ErrBuf, HaloDevice, c_buf_string};
use crate::cohere::{Net, Tensor};
use crate::{Error, Result};

#[repr(C)]
struct HaloTensorNet {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn halo_tensor_net_open(
        dev: *mut HaloDevice,
        hef: *const c_char,
        out: *mut *mut HaloTensorNet,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    fn halo_tensor_net_close(net: *mut HaloTensorNet);
    fn halo_tensor_net_count(net: *const HaloTensorNet, is_input: c_int) -> usize;
    fn halo_tensor_net_stream(
        net: *const HaloTensorNet,
        is_input: c_int,
        i: usize,
        name: *mut c_char,
        name_len: usize,
        shape: *mut u32,
        floats: *mut usize,
    ) -> c_int;
    fn halo_tensor_net_infer(
        net: *mut HaloTensorNet,
        ins: *const *const f32,
        outs: *const *mut f32,
        times_us: *mut f64,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Layout {
    Same,
    /// ONNX [1, c, h, w], stream (h, w, c).
    Nchw {
        c: usize,
        h: usize,
        w: usize,
    },
}

struct Binding {
    name: String,
    stream: usize,
    floats: usize,
    layout: Layout,
    staging: Vec<f32>,
}

/// Microseconds spent per call, summed: copy-in, device, copy-out.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Times {
    pub calls: u64,
    pub us: [f64; 3],
}

pub(crate) struct TensorNet {
    raw: *mut HaloTensorNet,
    ins: Vec<Binding>,
    outs: Vec<Binding>,
    in_ptrs: Vec<*const f32>,
    out_ptrs: Vec<*mut f32>,
    pub times: Times,
}

// SAFETY: the C++ net is used from one thread at a time (&mut self); HailoRT
// objects may move between threads.
unsafe impl Send for TensorNet {}

impl Drop for TensorNet {
    fn drop(&mut self) {
        // SAFETY: made by halo_tensor_net_open, closed once.
        unsafe { halo_tensor_net_close(self.raw) }
    }
}

fn last(name: &str) -> &str {
    name.rsplit('/').next().unwrap_or(name)
}

fn layout(t: &Tensor, [h, w, c]: [u32; 3], floats: usize) -> Result<Layout> {
    let numel: usize = t.shape.iter().product();
    let (h, w, c) = (h as usize, w as usize, c as usize);
    if numel != floats {
        return Err(Error::Hef(format!(
            "{}: ONNX shape {:?} has {numel} values, its stream ({h}, {w}, {c}) {floats}",
            t.name, t.shape
        )));
    }
    Ok(match t.shape[..] {
        [1, tc, th, tw] if (th, tw, tc) == (h, w, c) && tc > 1 => Layout::Nchw { c, h, w },
        _ => Layout::Same,
    })
}

impl TensorNet {
    pub(crate) fn open(dev: &DevicePtr, dir: &Path, spec: &Net) -> Result<Self> {
        let path = dir.join(&spec.hef);
        let hef = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| Error::Hef(format!("{}: NUL in path", path.display())))?;
        let (mut raw, mut err) = (std::ptr::null_mut(), ErrBuf::new());
        // SAFETY: valid device and NUL-terminated path; raw receives an owned pointer.
        let status = unsafe { halo_tensor_net_open(dev.as_ptr(), hef.as_ptr(), &mut raw, err.ptr(), err.len()) };
        err.check(status)
            .map_err(|e| Error::Hef(format!("{}: {e}", path.display())))?;
        let mut net = Self {
            raw,
            ins: Vec::new(),
            outs: Vec::new(),
            in_ptrs: Vec::new(),
            out_ptrs: Vec::new(),
            times: Times::default(),
        };
        let streams = |is_input: c_int| -> Vec<(String, [u32; 3], usize)> {
            // SAFETY: valid net; buffers sized as passed.
            let n = unsafe { halo_tensor_net_count(raw, is_input) };
            (0..n)
                .map(|i| {
                    let (mut name, mut shape, mut floats) = ([0 as c_char; 256], [0u32; 3], 0usize);
                    unsafe {
                        halo_tensor_net_stream(
                            raw,
                            is_input,
                            i,
                            name.as_mut_ptr(),
                            name.len(),
                            shape.as_mut_ptr(),
                            &mut floats,
                        )
                    };
                    (c_buf_string(&name), shape, floats)
                })
                .collect()
        };
        let bind = |tensors: &[Tensor], streams: &[(String, [u32; 3], usize)]| -> Result<Vec<Binding>> {
            if tensors.len() != streams.len() {
                return Err(Error::Hef(format!(
                    "{}: {} streams, the manifest lists {}",
                    path.display(),
                    streams.len(),
                    tensors.len()
                )));
            }
            tensors
                .iter()
                .map(|t| {
                    let k = streams
                        .iter()
                        .position(|s| !t.stream.is_empty() && last(&s.0) == last(&t.stream))
                        .ok_or_else(|| {
                            let names: Vec<_> = streams.iter().map(|s| s.0.as_str()).collect();
                            Error::Hef(format!(
                                "{}: no stream \"{}\" for {} (has {names:?})",
                                path.display(),
                                t.stream,
                                t.name
                            ))
                        })?;
                    let (_, shape, floats) = &streams[k];
                    let layout = layout(t, *shape, *floats)?;
                    Ok(Binding {
                        name: t.name.clone(),
                        stream: k,
                        floats: *floats,
                        layout,
                        staging: if layout == Layout::Same {
                            Vec::new()
                        } else {
                            vec![0.0; *floats]
                        },
                    })
                })
                .collect()
        };
        let (ins, outs) = (streams(1), streams(0));
        net.ins = bind(&spec.inputs, &ins)?;
        net.outs = bind(&spec.outputs, &outs)?;
        net.in_ptrs = vec![std::ptr::null(); ins.len()];
        net.out_ptrs = vec![std::ptr::null_mut(); outs.len()];
        Ok(net)
    }

    /// Floats the input `name` takes, if the net has it.
    pub(crate) fn input_len(&self, name: &str) -> Option<usize> {
        self.ins.iter().find(|b| b.name == name).map(|b| b.floats)
    }

    /// `ins` / `outs`: (ONNX name, buffer in the ONNX layout).
    pub(crate) fn run(&mut self, ins: &[(&str, &[f32])], outs: &mut [(&str, &mut [f32])]) -> Result<()> {
        let size_err = |name: &str| Error::Runtime(format!("tensor net: {name} buffer size or name mismatch"));
        // Inputs the HEF does not have are ignored (e.g. frame_mask for an encoder exported without it).
        if ins.len() < self.ins.len() || outs.len() != self.outs.len() {
            return Err(Error::Runtime("tensor net: wrong number of buffers".into()));
        }
        for b in &mut self.ins {
            let (_, x) = ins
                .iter()
                .find(|(n, _)| *n == b.name)
                .ok_or_else(|| size_err(&b.name))?;
            if x.len() != b.floats {
                return Err(size_err(&b.name));
            }
            self.in_ptrs[b.stream] = match b.layout {
                Layout::Same => x.as_ptr(),
                Layout::Nchw { c, h, w } => {
                    nchw_to_hwc(x, &mut b.staging, c, h, w);
                    b.staging.as_ptr()
                }
            };
        }
        for b in &mut self.outs {
            let (_, y) = outs
                .iter_mut()
                .find(|(n, _)| *n == b.name)
                .ok_or_else(|| size_err(&b.name))?;
            if y.len() != b.floats {
                return Err(size_err(&b.name));
            }
            self.out_ptrs[b.stream] = match b.layout {
                Layout::Same => y.as_mut_ptr(),
                Layout::Nchw { .. } => b.staging.as_mut_ptr(),
            };
        }
        let (mut t, mut err) = ([0f64; 3], ErrBuf::new());
        // SAFETY: one valid pointer per stream, each to as many floats as the stream holds.
        let status = unsafe {
            halo_tensor_net_infer(
                self.raw,
                self.in_ptrs.as_ptr(),
                self.out_ptrs.as_ptr(),
                t.as_mut_ptr(),
                err.ptr(),
                err.len(),
            )
        };
        err.check(status)?;
        for b in &self.outs {
            if let Layout::Nchw { c, h, w } = b.layout {
                let (_, y) = outs.iter_mut().find(|(n, _)| *n == b.name).expect("checked above");
                hwc_to_nchw(&b.staging, y, c, h, w);
            }
        }
        self.times.calls += 1;
        for (a, v) in self.times.us.iter_mut().zip(t) {
            *a += v;
        }
        Ok(())
    }
}

fn nchw_to_hwc(x: &[f32], y: &mut [f32], c: usize, h: usize, w: usize) {
    for ci in 0..c {
        for hi in 0..h {
            let src = &x[(ci * h + hi) * w..(ci * h + hi + 1) * w];
            for (wi, v) in src.iter().enumerate() {
                y[(hi * w + wi) * c + ci] = *v;
            }
        }
    }
}

fn hwc_to_nchw(x: &[f32], y: &mut [f32], c: usize, h: usize, w: usize) {
    for hi in 0..h {
        for wi in 0..w {
            let src = &x[(hi * w + wi) * c..(hi * w + wi + 1) * c];
            for (ci, v) in src.iter().enumerate() {
                y[(ci * h + hi) * w + wi] = *v;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_round_trip() {
        let (c, h, w) = (3, 2, 4);
        let x: Vec<f32> = (0..c * h * w).map(|i| i as f32).collect();
        let mut hwc = vec![0.0; x.len()];
        nchw_to_hwc(&x, &mut hwc, c, h, w);
        assert_eq!(hwc[..4], [0.0, 8.0, 16.0, 1.0]);
        let mut back = vec![0.0; x.len()];
        hwc_to_nchw(&hwc, &mut back, c, h, w);
        assert_eq!(back, x);
        let t = |shape: Vec<usize>| Tensor {
            name: "t".into(),
            stream: "n/t".into(),
            shape,
        };
        assert_eq!(
            layout(&t(vec![1, 3, 2, 4]), [2, 4, 3], 24).unwrap(),
            Layout::Nchw { c: 3, h: 2, w: 4 }
        );
        assert_eq!(
            layout(&t(vec![1, 1, 128, 10]), [128, 10, 1], 1280).unwrap(),
            Layout::Same
        );
        assert_eq!(
            layout(&t(vec![1, 438, 768]), [1, 438, 768], 438 * 768).unwrap(),
            Layout::Same
        );
        assert!(layout(&t(vec![1, 4]), [1, 1, 5], 5).is_err());
    }
}
