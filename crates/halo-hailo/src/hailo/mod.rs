//! HailoRT backend (feature "hailo"). The C++ side is in `cpp/`; the boundary
//! is the plain C ABI described in `cpp/common.h`.
//!
//! Internal contract: [`HailoDevice`] owns the shared C++ device and
//! dispatches `open_asr` to `genai`, `open_llm/vlm` to `llm` and `open_net`
//! to `net::open`, each taking the [`DevicePtr`]. C++ model objects copy the
//! `shared_ptr<VDevice>` out of `HaloDevice`, so they may outlive it.

mod cohere;
mod genai;
mod llm;
mod net;
mod parakeet;
mod prompt;
mod template;
mod tensor;

use std::ffi::{CStr, c_char, c_int};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::{Asr, Device, DeviceInfo, Error, Llm, Net, NetOptions, Result, Vlm};

pub(crate) const HALO_ERR_UNSUPPORTED: c_int = -2;
pub(crate) const HALO_ERR_ABORTED: c_int = -3;
const HAILO_DEVICE_IN_USE: c_int = 73;
const HAILO_OUT_OF_PHYSICAL_DEVICES: c_int = 74;
/// The on-device server dropped our connection (seen when the 10H wedges);
/// every later call fails until the process exits.
const HAILO_COMMUNICATION_CLOSED: c_int = 62;
static LOST: AtomicBool = AtomicBool::new(false);
/// HAILO_INVALID_HEF, _HEF_FILE_CORRUPTED, _HEF_NOT_SUPPORTED,
/// _HEF_NOT_COMPATIBLE_WITH_DEVICE.
const HAILO_HEF_ERRORS: [c_int; 4] = [26, 91, 92, 93];
/// VDevice group shared with every other Hailo process on the host.
const GROUP_ID: &CStr = c"SHARED";

/// Opaque C++ `HaloDevice`.
#[repr(C)]
pub(crate) struct HaloDevice {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn halo_hailort_version(out: *mut c_char, out_len: usize, err: *mut c_char, err_len: usize) -> c_int;
    fn halo_device_open(group_id: *const c_char, out: *mut *mut HaloDevice, err: *mut c_char, err_len: usize) -> c_int;
    fn halo_device_close(dev: *mut HaloDevice);
    fn halo_device_info(
        dev: *mut HaloDevice,
        arch: *mut c_char,
        arch_len: usize,
        fw: *mut c_char,
        fw_len: usize,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    fn halo_device_temperature(dev: *mut HaloDevice, celsius: *mut f32, err: *mut c_char, err_len: usize) -> c_int;
    fn halo_device_memory(
        dev: *mut HaloDevice,
        used_kib: *mut i64,
        total_kib: *mut i64,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
}

/// Owning handle to the C++ device; closed on drop.
pub(crate) struct DevicePtr(*mut HaloDevice);

// SAFETY: HaloDevice only wraps a shared_ptr<VDevice>, which HailoRT allows
// using from any thread.
unsafe impl Send for DevicePtr {}
unsafe impl Sync for DevicePtr {}

impl DevicePtr {
    pub(crate) fn as_ptr(&self) -> *mut HaloDevice {
        self.0
    }
}

impl Drop for DevicePtr {
    fn drop(&mut self) {
        // SAFETY: created by halo_device_open, closed exactly once.
        unsafe { halo_device_close(self.0) }
    }
}

/// Message buffer handed to every C function.
pub(crate) struct ErrBuf([c_char; 512]);

impl ErrBuf {
    pub(crate) fn new() -> Self {
        Self([0; 512])
    }

    pub(crate) fn ptr(&mut self) -> *mut c_char {
        self.0.as_mut_ptr()
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    /// Turn a C status into a Result, using the message the C side wrote.
    pub(crate) fn check(&self, status: c_int) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        let msg = c_buf_string(&self.0);
        if status == HAILO_COMMUNICATION_CLOSED {
            LOST.store(true, Ordering::Relaxed);
        }
        Err(match status {
            HAILO_OUT_OF_PHYSICAL_DEVICES | HAILO_DEVICE_IN_USE => Error::DeviceBusy,
            s if HAILO_HEF_ERRORS.contains(&s) => Error::Hef(format!("{msg} (status {s})")),
            HALO_ERR_UNSUPPORTED => Error::Unsupported(msg),
            HALO_ERR_ABORTED => Error::Aborted,
            s => Error::Runtime(format!("{msg} (status {s})")),
        })
    }
}

/// A NUL-terminated string out of a fixed C buffer (c_char is i8 on x86,
/// u8 on aarch64, hence the byte view).
pub(crate) fn c_buf_string(buf: &[c_char]) -> String {
    // SAFETY: same length, c_char and u8 have the same size and alignment.
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast(), buf.len()) };
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// libhailort version, e.g. "5.4.0". Does not touch the device.
pub(crate) fn library_version() -> Result<String> {
    let mut out = [0 as c_char; 32];
    let mut err = ErrBuf::new();
    // SAFETY: both buffers are valid for the lengths passed.
    let status = unsafe { halo_hailort_version(out.as_mut_ptr(), out.len(), err.ptr(), err.len()) };
    err.check(status)?;
    Ok(c_buf_string(&out))
}

struct HailoDevice {
    dev: DevicePtr,
    info: DeviceInfo,
}

impl Device for HailoDevice {
    fn info(&self) -> DeviceInfo {
        self.info.clone()
    }

    fn temperature_c(&self) -> Option<f32> {
        let (mut celsius, mut err) = (0f32, ErrBuf::new());
        // SAFETY: valid device and out-pointers.
        let status = unsafe { halo_device_temperature(self.dev.0, &mut celsius, err.ptr(), err.len()) };
        err.check(status).ok().map(|_| celsius)
    }

    /// A HEF is Hailo's GenAI Whisper; a JSON manifest is Cohere Transcribe
    /// (`cohere.json`) or a Parakeet TDT model (`parakeet.json`, `"kind":
    /// "parakeet-tdt"`) as classic nets.
    fn open_asr(&self, hef: &Path) -> Result<Box<dyn Asr>> {
        if cohere::is_manifest(hef) && crate::parakeet::is_parakeet_manifest(hef) {
            return parakeet::open_asr(&self.dev, hef);
        }
        if cohere::is_manifest(hef) {
            return cohere::open_asr(&self.dev, hef);
        }
        genai::open_asr(&self.dev, hef)
    }

    fn open_llm(&self, hef: &Path) -> Result<Box<dyn Llm>> {
        llm::open_llm(&self.dev, hef)
    }

    fn open_vlm(&self, hef: &Path) -> Result<Box<dyn Vlm>> {
        llm::open_vlm(&self.dev, hef)
    }

    fn open_net(&self, hef: &Path, o: &NetOptions) -> Result<Box<dyn Net>> {
        net::open(&self.dev, hef, o)
    }

    /// Peak host RAM while the model loads, which is what the RAM guard
    /// checks. LLM/VLM HEFs (all > 1 GB) are streamed to the 10H in 64 MB
    /// pieces: one halod loading Whisper-Small, Qwen2.5-1.5B and Qwen2-VL-2B
    /// peaked at 432 MB RSS. Smaller HEFs (Whisper, vision) are read whole:
    /// Whisper-Small (387 MB HEF) peaked at 425 MB, so they keep HEF + 100.
    fn host_mb_estimate(&self, hef: &Path) -> u64 {
        const STREAMED_HEF_MB: u64 = 400;
        if let Some(mb) = cohere::is_manifest(hef)
            .then(|| {
                if crate::parakeet::is_parakeet_manifest(hef) {
                    parakeet::host_mb_estimate(hef)
                } else {
                    cohere::host_mb_estimate(hef)
                }
            })
            .flatten()
        {
            return mb;
        }
        let mb = std::fs::metadata(hef).map_or(0, |m| m.len()) / (1024 * 1024);
        if mb > 1024 { STREAMED_HEF_MB } else { mb + 100 }
    }

    fn lost(&self) -> bool {
        LOST.load(Ordering::Relaxed)
    }

    /// 8 GB of LPDDR4X, of which the on-chip runtime leaves ~7.2 GB to
    /// models.
    fn memory_mb(&self) -> Option<u64> {
        Some(8192)
    }

    fn memory_reading_mb(&self) -> Option<(u64, u64)> {
        let (mut used, mut total, mut err) = (0i64, 0i64, ErrBuf::new());
        // SAFETY: valid device and out-pointers.
        let status = unsafe { halo_device_memory(self.dev.0, &mut used, &mut total, err.ptr(), err.len()) };
        err.check(status).ok()?;
        let mb = |kib: i64| u64::try_from(kib).ok().map(|k| k / 1024);
        Some((mb(used)?, mb(total)?))
    }

    /// Every network group of every HEF the model opens (Whisper: encoder
    /// and decoder; Qwen3-VL-2B: prefill, token-by-token and the vision
    /// encoder; a manifest model: one per net).
    fn network_groups(&self, hef: &Path) -> Option<u32> {
        let hefs = crate::manifest_hefs(hef).unwrap_or_else(|| vec![hef.to_path_buf()]);
        hefs.iter().map(|h| net::hef_network_groups(h).ok()).sum()
    }
}

pub(crate) fn open() -> Result<Arc<dyn Device>> {
    let (mut raw, mut err) = (std::ptr::null_mut(), ErrBuf::new());
    // SAFETY: GROUP_ID is NUL-terminated; raw receives an owned pointer on success.
    let status = unsafe { halo_device_open(GROUP_ID.as_ptr(), &mut raw, err.ptr(), err.len()) };
    err.check(status)?;
    let dev = DevicePtr(raw);
    let (mut arch, mut fw) = ([0 as c_char; 64], [0 as c_char; 64]);
    // SAFETY: valid device and buffers.
    let status = unsafe {
        halo_device_info(
            dev.0,
            arch.as_mut_ptr(),
            arch.len(),
            fw.as_mut_ptr(),
            fw.len(),
            err.ptr(),
            err.len(),
        )
    };
    err.check(status)?;
    let info = DeviceInfo {
        arch: c_buf_string(&arch),
        fw_version: c_buf_string(&fw),
    };
    Ok(Arc::new(HailoDevice { dev, info }))
}

#[cfg(test)]
mod tests {
    #[test]
    fn links_libhailort() {
        assert!(super::library_version().unwrap().starts_with("5."));
    }
}
