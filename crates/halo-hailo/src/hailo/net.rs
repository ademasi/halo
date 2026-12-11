//! Classic vision nets over the InferModel API (`cpp/net.cc`). Every
//! [`HailoNet`] is one lane of a configured net.

use std::ffi::{CString, c_char, c_int};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use super::{DevicePtr, ErrBuf, HaloDevice, c_buf_string};
use crate::{Error, Frame, Net, NetOptions, Result, Tensor};

/// Opaque C++ `HaloNet`.
#[repr(C)]
struct HaloNet {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn halo_net_open(
        dev: *mut HaloDevice,
        hef: *const c_char,
        batch_size: u16,
        nms_score_threshold: f32,
        nms_iou_threshold: f32,
        nms_max_boxes_per_class: u32,
        out: *mut *mut HaloNet,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    fn halo_net_open_lane(net: *const HaloNet, out: *mut *mut HaloNet, err: *mut c_char, err_len: usize) -> c_int;
    fn halo_net_close(net: *mut HaloNet);
    fn halo_net_queue_size(net: *const HaloNet) -> usize;
    fn halo_net_input_shape(net: *const HaloNet, h: *mut u32, w: *mut u32, c: *mut u32);
    fn halo_net_output_count(net: *const HaloNet) -> usize;
    fn halo_net_output_info(
        net: *const HaloNet,
        i: usize,
        name: *mut c_char,
        name_len: usize,
        shape: *mut u32,
        is_nms: *mut c_int,
        floats: *mut usize,
    ) -> c_int;
    fn halo_net_infer(
        net: *mut HaloNet,
        rgb: *const u8,
        rgb_len: usize,
        outs: *const *mut f32,
        out_lens: *const usize,
        n_outs: usize,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    fn halo_hef_network_groups(hef: *const c_char, count: *mut u32, err: *mut c_char, err_len: usize) -> c_int;
}

/// Network groups in the HEF at `hef`, read from the file (no device).
pub(super) fn hef_network_groups(hef: &Path) -> Result<u32> {
    if !hef.is_file() {
        return Err(Error::Hef(format!("{} not found", hef.display())));
    }
    let path = CString::new(hef.as_os_str().as_bytes()).map_err(|_| Error::Hef("path contains NUL".into()))?;
    let (mut count, mut err) = (0u32, ErrBuf::new());
    // SAFETY: NUL-terminated path, valid out-pointer and error buffer.
    let status = unsafe { halo_hef_network_groups(path.as_ptr(), &mut count, err.ptr(), err.len()) };
    err.check(status)?;
    Ok(count)
}

#[derive(Clone)]
struct Output {
    name: String,
    shape: Vec<u32>,
    floats: usize,
}

struct HailoNet {
    raw: *mut HaloNet,
    input: (u32, u32, u32),
    outputs: Vec<Output>,
}

// SAFETY: a lane is only ever used by the one model thread that owns this
// value; HailoRT objects are not tied to the thread that created them, and
// the configured model the lanes share may be run from several threads
// (cpp/net.cc).
unsafe impl Send for HailoNet {}

impl Drop for HailoNet {
    fn drop(&mut self) {
        // SAFETY: created by halo_net_open or halo_net_open_lane, closed
        // exactly once.
        unsafe { halo_net_close(self.raw) }
    }
}

pub(super) fn open(dev: &DevicePtr, hef: &Path, o: &NetOptions) -> Result<Box<dyn Net>> {
    if !hef.is_file() {
        return Err(Error::Hef(format!("{} not found", hef.display())));
    }
    let path = CString::new(hef.as_os_str().as_bytes()).map_err(|_| Error::Hef("path contains NUL".into()))?;
    let (mut raw, mut err) = (std::ptr::null_mut(), ErrBuf::new());
    let batch_size = o.batch_size.unwrap_or(0);
    // Negative thresholds and 0 boxes keep the HEF's values.
    let nms = o.nms;
    let (score, iou) = (nms.score_threshold.unwrap_or(-1.0), nms.iou_threshold.unwrap_or(-1.0));
    let max_boxes = nms.max_boxes_per_class.unwrap_or(0);
    // SAFETY: valid device, NUL-terminated path; raw receives an owned pointer.
    let status = unsafe {
        halo_net_open(
            dev.as_ptr(),
            path.as_ptr(),
            batch_size,
            score,
            iou,
            max_boxes,
            &mut raw,
            err.ptr(),
            err.len(),
        )
    };
    err.check(status)?;
    let mut net = HailoNet {
        raw,
        input: (0, 0, 0),
        outputs: Vec::new(),
    };
    let (mut h, mut w, mut c) = (0, 0, 0);
    // SAFETY: valid net and out-pointers.
    unsafe { halo_net_input_shape(raw, &mut h, &mut w, &mut c) };
    net.input = (h, w, c);
    // SAFETY: valid net.
    let count = unsafe { halo_net_output_count(raw) };
    for i in 0..count {
        let mut name = [0 as c_char; 256];
        let (mut shape, mut is_nms, mut floats) = ([0u32; 3], 0, 0);
        // SAFETY: i < count, buffers sized as passed.
        let status = unsafe {
            halo_net_output_info(
                raw,
                i,
                name.as_mut_ptr(),
                name.len(),
                shape.as_mut_ptr(),
                &mut is_nms,
                &mut floats,
            )
        };
        ErrBuf::new().check(status)?;
        net.outputs.push(Output {
            name: c_buf_string(&name),
            shape: tensor_shape(shape, is_nms != 0),
            floats,
        });
    }
    Ok(Box::new(net))
}

/// NMS outputs keep `[classes, max_boxes, 5]`; vectors (NC, reported as
/// 1×1×n) become `[1, n]`; everything else stays `[h, w, c]`.
fn tensor_shape([h, w, c]: [u32; 3], nms: bool) -> Vec<u32> {
    if !nms && h == 1 && w == 1 {
        vec![1, c]
    } else {
        vec![h, w, c]
    }
}

impl Net for HailoNet {
    fn input_shape(&self) -> (u32, u32, u32) {
        self.input
    }

    fn open_lane(&self) -> Result<Box<dyn Net>> {
        let (mut raw, mut err) = (std::ptr::null_mut(), ErrBuf::new());
        // SAFETY: valid net; raw receives an owned pointer.
        let status = unsafe { halo_net_open_lane(self.raw, &mut raw, err.ptr(), err.len()) };
        err.check(status)?;
        Ok(Box::new(HailoNet {
            raw,
            input: self.input,
            outputs: self.outputs.clone(),
        }))
    }

    fn device_queue(&self) -> Option<usize> {
        // SAFETY: valid net.
        let n = unsafe { halo_net_queue_size(self.raw) };
        (n > 0).then_some(n)
    }

    fn infer(&mut self, frame: &Frame) -> Result<Vec<Tensor>> {
        let (h, w, c) = self.input;
        if (frame.height, frame.width) != (h, w) || frame.rgb.len() != (h * w * c) as usize {
            return Err(Error::Runtime(format!(
                "net expects {w}x{h}x{c}, got {}x{} ({} bytes)",
                frame.width,
                frame.height,
                frame.rgb.len()
            )));
        }
        let mut data: Vec<Vec<f32>> = self.outputs.iter().map(|o| vec![0.0; o.floats]).collect();
        let ptrs: Vec<*mut f32> = data.iter_mut().map(|d| d.as_mut_ptr()).collect();
        let lens: Vec<usize> = data.iter().map(Vec::len).collect();
        let mut err = ErrBuf::new();
        // SAFETY: every pointer is valid for the length passed alongside it.
        let status = unsafe {
            halo_net_infer(
                self.raw,
                frame.rgb.as_ptr(),
                frame.rgb.len(),
                ptrs.as_ptr(),
                lens.as_ptr(),
                ptrs.len(),
                err.ptr(),
                err.len(),
            )
        };
        err.check(status)?;
        Ok(self
            .outputs
            .iter()
            .zip(data)
            .map(|(o, data)| Tensor {
                name: o.name.clone(),
                shape: o.shape.clone(),
                data,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes() {
        assert_eq!(tensor_shape([1, 1, 512], false), vec![1, 512]);
        assert_eq!(tensor_shape([80, 80, 2], false), vec![80, 80, 2]);
        assert_eq!(tensor_shape([80, 100, 5], true), vec![80, 100, 5]);
    }

    /// Needs the chip: `HALO_DEVICE=1 cargo test -p halo-hailo --features hailo -- --ignored`.
    #[test]
    #[ignore = "needs the Hailo device (HALO_DEVICE=1)"]
    fn opens_every_vision_hef() {
        if std::env::var_os("HALO_DEVICE").is_none() {
            return;
        }
        let dir = std::env::var("HALO_MODELS")
            .unwrap_or_else(|_| format!("{}/hailo/models", std::env::var("HOME").unwrap_or_default()));
        let dev = crate::open_hailo().unwrap();
        // (model, input shape, output shapes)
        type Case = (&'static str, (u32, u32, u32), &'static [&'static [u32]]);
        // YOLOv8 pose heads per grid: DFL box (64), person score (1, UINT8)
        // and keypoints (51, UINT16 in the HEF; dequantized like the rest).
        const POSE: &[&[u32]] = &[
            &[20, 20, 64],
            &[20, 20, 1],
            &[20, 20, 51],
            &[40, 40, 64],
            &[40, 40, 1],
            &[40, 40, 51],
            &[80, 80, 64],
            &[80, 80, 1],
            &[80, 80, 51],
        ];
        let expect: [Case; 7] = [
            ("yolov8n", (640, 640, 3), &[&[80, 100, 5]]),
            ("yolov11s", (640, 640, 3), &[&[80, 100, 5]]),
            ("yolov8s_pose", (640, 640, 3), POSE),
            ("yolov8m_pose", (640, 640, 3), POSE),
            ("arcface_mobilefacenet", (112, 112, 3), &[&[1, 512]]),
            ("resnet_v1_18", (224, 224, 3), &[&[1, 1000]]),
            (
                "scrfd_10g",
                (640, 640, 3),
                &[
                    &[80, 80, 8],
                    &[80, 80, 2],
                    &[80, 80, 20],
                    &[40, 40, 8],
                    &[40, 40, 2],
                    &[40, 40, 20],
                    &[20, 20, 8],
                    &[20, 20, 2],
                    &[20, 20, 20],
                ],
            ),
        ];
        for (model, input, outputs) in expect {
            let mut net = dev
                .open_net(Path::new(&format!("{dir}/{model}.hef")), &NetOptions::default())
                .unwrap();
            assert_eq!(net.input_shape(), input, "{model}");
            let (h, w, c) = input;
            let frame = Frame {
                width: w,
                height: h,
                rgb: vec![114; (h * w * c) as usize],
            };
            let out = net.infer(&frame).unwrap();
            let mut shapes: Vec<&[u32]> = out.iter().map(|t| t.shape.as_slice()).collect();
            let mut want = outputs.to_vec();
            shapes.sort();
            want.sort();
            assert_eq!(shapes, want, "{model}");
            for t in &out {
                let len = match t.shape[..] {
                    [classes, max_boxes, 5] if model.starts_with("yolo") => classes * (1 + 5 * max_boxes),
                    _ => t.shape.iter().product(),
                };
                assert_eq!(t.data.len(), len as usize, "{model} {}", t.name);
            }
        }
    }
}
