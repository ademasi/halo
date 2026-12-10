//! Tensor nets (cpp/tensor.cc) addressed in ONNX terms: inputs and outputs
//! by their ONNX name and shape, in the order the manifest lists them.
//!
//! The streams keep the HEF's own uint8 / uint16 buffers. [`TensorNet::set`]
//! quantizes float values straight into an input's bound buffer and
//! [`TensorNet::get`] dequantizes an output, with the stream's scale and
//! zero point and numpy's arithmetic (`clip(rint(x / scale + zp))`, then
//! `(q - zp) * scale`, all in f32), so the chip sees the same bytes as with
//! the Python reference runner. A buffer keeps its contents between frames:
//! inputs that do not change (masks, a window's encoder states, the cache
//! rows already written) are not written again.
//!
//! A 4-D ONNX tensor [1, C, H, W] whose stream is (H, W, C) with C > 1 is
//! transposed; any other tensor must have its stream's size and keeps its
//! memory order (e.g. [1, S, 768] as (1, S, 768), [1, 1, T, 128] as
//! (T, 128, 1)).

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
        scale: *mut f32,
        zp: *mut f32,
        data: *mut *mut u8,
        bytes: *mut usize,
    ) -> c_int;
    fn halo_tensor_net_run(net: *mut HaloTensorNet, times_us: *mut f64, err: *mut c_char, err_len: usize) -> c_int;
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

/// One stream's quantization and its bound buffer (`len` elements of
/// `wide` ? u16 : u8).
#[derive(Debug, Clone, Copy)]
struct Quant {
    scale: f32,
    zp: f32,
    wide: bool,
    data: *mut u8,
    len: usize,
}

impl Quant {
    fn max(&self) -> f32 {
        if self.wide { 65535.0 } else { 255.0 }
    }

    /// numpy: `np.clip(np.rint(x / scale + zp), 0, max)` in f32.
    #[inline]
    fn q(&self, x: f32, max: f32) -> f32 {
        (x / self.scale + self.zp).round_ties_even().clamp(0.0, max)
    }

    /// Quantizes `x` into elements `at..at + x.len()` (stream order).
    fn write(&mut self, at: usize, x: impl ExactSizeIterator<Item = f32>) {
        assert!(at + x.len() <= self.len);
        let max = self.max();
        if self.wide {
            // SAFETY: the DMA buffer is page-aligned and holds `len` u16; one thread at a time per net.
            let b = unsafe { std::slice::from_raw_parts_mut(self.data as *mut u16, self.len) };
            for (d, v) in b[at..].iter_mut().zip(x) {
                *d = self.q(v, max) as u16;
            }
        } else {
            // SAFETY: as above, `len` bytes.
            let b = unsafe { std::slice::from_raw_parts_mut(self.data, self.len) };
            for (d, v) in b[at..].iter_mut().zip(x) {
                *d = self.q(v, max) as u8;
            }
        }
    }

    /// numpy: `(q.astype(f32) - zp) * scale`, element `i` of the buffer.
    #[inline]
    fn read(&self, i: usize) -> f32 {
        // SAFETY: i < len (callers iterate over 0..len); the buffer outlives the net.
        let q = unsafe {
            if self.wide {
                f32::from(*(self.data as *const u16).add(i))
            } else {
                f32::from(*self.data.add(i))
            }
        };
        (q - self.zp) * self.scale
    }
}

struct Port {
    name: String,
    quant: Quant,
    layout: Layout,
}

/// Microseconds spent per frame, summed: waiting for room in the queue,
/// submit to done.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Times {
    pub calls: u64,
    pub us: [f64; 2],
}

pub(crate) struct TensorNet {
    raw: *mut HaloTensorNet,
    ins: Vec<Port>,
    outs: Vec<Port>,
    pub times: Times,
}

// SAFETY: the C++ net and its buffers are used from one thread at a time
// (&mut self); HailoRT objects may move between threads.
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

fn layout(t: &Tensor, [h, w, c]: [u32; 3], elems: usize) -> Result<Layout> {
    let numel: usize = t.shape.iter().product();
    let (h, w, c) = (h as usize, w as usize, c as usize);
    if numel != elems || h * w * c != elems {
        return Err(Error::Hef(format!(
            "{}: ONNX shape {:?} has {numel} values, its stream ({h}, {w}, {c}) {elems}",
            t.name, t.shape
        )));
    }
    Ok(match t.shape[..] {
        [1, tc, th, tw] if (th, tw, tc) == (h, w, c) && tc > 1 => Layout::Nchw { c, h, w },
        _ => Layout::Same,
    })
}

struct StreamInfo {
    name: String,
    shape: [u32; 3],
    scale: f32,
    zp: f32,
    data: *mut u8,
    bytes: usize,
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
            times: Times::default(),
        };
        let streams = |is_input: c_int| -> Vec<StreamInfo> {
            // SAFETY: valid net; out-parameters sized as passed.
            let n = unsafe { halo_tensor_net_count(raw, is_input) };
            (0..n)
                .map(|i| {
                    let mut name = [0 as c_char; 256];
                    let mut s = StreamInfo {
                        name: String::new(),
                        shape: [0; 3],
                        scale: 1.0,
                        zp: 0.0,
                        data: std::ptr::null_mut(),
                        bytes: 0,
                    };
                    unsafe {
                        halo_tensor_net_stream(
                            raw,
                            is_input,
                            i,
                            name.as_mut_ptr(),
                            name.len(),
                            s.shape.as_mut_ptr(),
                            &mut s.scale,
                            &mut s.zp,
                            &mut s.data,
                            &mut s.bytes,
                        )
                    };
                    s.name = c_buf_string(&name);
                    s
                })
                .collect()
        };
        let bind = |tensors: &[Tensor], streams: &[StreamInfo]| -> Result<Vec<Port>> {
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
                    let s = streams
                        .iter()
                        .find(|s| !t.stream.is_empty() && last(&s.name) == last(&t.stream))
                        .ok_or_else(|| {
                            let names: Vec<_> = streams.iter().map(|s| s.name.as_str()).collect();
                            Error::Hef(format!(
                                "{}: no stream \"{}\" for {} (has {names:?})",
                                path.display(),
                                t.stream,
                                t.name
                            ))
                        })?;
                    let elems = s.shape.iter().map(|&v| v as usize).product::<usize>();
                    let wide = match s.bytes.checked_div(elems) {
                        Some(1) => false,
                        Some(2) => true,
                        _ => {
                            return Err(Error::Hef(format!(
                                "{}: stream {} is {} bytes for {elems} values (only uint8 / uint16 streams)",
                                path.display(),
                                s.name,
                                s.bytes
                            )));
                        }
                    };
                    if !(s.scale > 0.0) {
                        return Err(Error::Hef(format!(
                            "{}: stream {} has scale {}",
                            path.display(),
                            s.name,
                            s.scale
                        )));
                    }
                    Ok(Port {
                        name: t.name.clone(),
                        layout: layout(t, s.shape, elems)?,
                        quant: Quant {
                            scale: s.scale,
                            zp: s.zp,
                            wide,
                            data: s.data,
                            len: elems,
                        },
                    })
                })
                .collect()
        };
        net.ins = bind(&spec.inputs, &streams(1))?;
        net.outs = bind(&spec.outputs, &streams(0))?;
        Ok(net)
    }

    /// Quantizes `x` into input `i` (manifest order) from element `at` of
    /// its ONNX layout. A transposed input is written whole.
    pub(crate) fn set(&mut self, i: usize, at: usize, x: &[f32]) -> Result<()> {
        let p = self
            .ins
            .get_mut(i)
            .ok_or_else(|| Error::Runtime(format!("tensor net: no input {i}")))?;
        if at + x.len() > p.quant.len {
            return Err(Error::Runtime(format!(
                "tensor net: {} takes {} values, got {} at {at}",
                p.name,
                p.quant.len,
                x.len()
            )));
        }
        match p.layout {
            Layout::Same => p.quant.write(at, x.iter().copied()),
            Layout::Nchw { c, h, w } => {
                if at != 0 || x.len() != p.quant.len {
                    return Err(Error::Runtime(format!("tensor net: {} is written whole", p.name)));
                }
                // stream (h, w, c) from ONNX (c, h, w)
                let hw = h * w;
                p.quant.write(0, (0..hw * c).map(|k| x[(k % c) * hw + k / c]));
            }
        }
        Ok(())
    }

    pub(crate) fn run(&mut self) -> Result<()> {
        let (mut t, mut err) = ([0f64; 2], ErrBuf::new());
        // SAFETY: valid net; the bound buffers belong to it.
        let status = unsafe { halo_tensor_net_run(self.raw, t.as_mut_ptr(), err.ptr(), err.len()) };
        err.check(status)?;
        self.times.calls += 1;
        for (a, v) in self.times.us.iter_mut().zip(t) {
            *a += v;
        }
        Ok(())
    }

    /// Dequantizes output `i` (manifest order) into `y`, ONNX layout.
    pub(crate) fn get(&self, i: usize, y: &mut [f32]) -> Result<()> {
        let p = self
            .outs
            .get(i)
            .ok_or_else(|| Error::Runtime(format!("tensor net: no output {i}")))?;
        if y.len() != p.quant.len {
            return Err(Error::Runtime(format!(
                "tensor net: {} has {} values, buffer {}",
                p.name,
                p.quant.len,
                y.len()
            )));
        }
        match p.layout {
            Layout::Same => {
                for (k, v) in y.iter_mut().enumerate() {
                    *v = p.quant.read(k);
                }
            }
            Layout::Nchw { c, h, w } => {
                let hw = h * w;
                for k in 0..hw * c {
                    y[(k % c) * hw + k / c] = p.quant.read(k);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantization_follows_numpy() {
        let mut buf = [0u16; 6];
        let mut q = Quant {
            scale: 0.5,
            zp: 10.0,
            wide: true,
            data: buf.as_mut_ptr() as *mut u8,
            len: 6,
        };
        // rint rounds half to even; out-of-range values clip
        q.write(0, [0.25f32, 0.75, -1.25, -100.0, 1e9, 1.0].into_iter());
        assert_eq!(buf, [10, 12, 8, 0, 65535, 12]);
        assert_eq!(q.read(1), 1.0);
        let mut b8 = [0u8; 2];
        let mut q8 = Quant {
            scale: 2.0,
            zp: 128.0,
            wide: false,
            data: b8.as_mut_ptr(),
            len: 2,
        };
        q8.write(1, [300.0f32].into_iter());
        assert_eq!(b8, [0, 255]);
    }

    #[test]
    fn layouts() {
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
            layout(&t(vec![1, 1, 1000, 128]), [1000, 128, 1], 128_000).unwrap(),
            Layout::Same
        );
        assert_eq!(
            layout(&t(vec![1, 125, 768]), [1, 125, 768], 125 * 768).unwrap(),
            Layout::Same
        );
        assert!(layout(&t(vec![1, 4]), [1, 1, 5], 5).is_err());
    }
}
