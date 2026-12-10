//! Speech2Text over the GenAI C++ API (`cpp/genai.cc`), plus the FFI
//! helpers shared with `llm.rs`.

use std::ffi::{CString, c_char, c_int, c_void};
use std::ops::ControlFlow;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use super::{DevicePtr, ErrBuf, HaloDevice};
use crate::chunked;
use crate::{Asr, AsrEvent, AsrOptions, Error, Result, Segment};

#[repr(C)]
struct HaloAsr {
    _private: [u8; 0],
}

type SegmentCb = unsafe extern "C" fn(user: *mut c_void, start: f32, end: f32, text: *const c_char, len: usize);

unsafe extern "C" {
    fn halo_asr_open(
        dev: *mut HaloDevice,
        hef: *const c_char,
        out: *mut *mut HaloAsr,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    fn halo_asr_close(asr: *mut HaloAsr);
    fn halo_asr_default_penalty(asr: *mut HaloAsr) -> f32;
    fn halo_asr_generate(
        asr: *mut HaloAsr,
        pcm: *const f32,
        samples: usize,
        language: *const c_char,
        translate: c_int,
        repetition_penalty: f32,
        cb: SegmentCb,
        user: *mut c_void,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
}

pub(super) fn hef_cstring(hef: &Path) -> Result<CString> {
    if !hef.is_file() {
        return Err(Error::Hef(format!("{}: no such file", hef.display())));
    }
    CString::new(hef.as_os_str().as_bytes()).map_err(|_| Error::Hef(format!("{}: NUL in path", hef.display())))
}

/// Text handed over by the C side, valid for the duration of the callback.
///
/// # Safety
/// `text` must point to `len` readable bytes.
pub(super) unsafe fn c_text(text: *const c_char, len: usize) -> String {
    // SAFETY: guaranteed by the caller.
    let bytes = unsafe { std::slice::from_raw_parts(text.cast::<u8>(), len) };
    String::from_utf8_lossy(bytes).into_owned()
}

pub(super) fn open_asr(dev: &DevicePtr, hef: &Path) -> Result<Box<dyn Asr>> {
    let hef = hef_cstring(hef)?;
    let (mut ptr, mut err) = (std::ptr::null_mut(), ErrBuf::new());
    // SAFETY: valid device, NUL-terminated path, out-pointer and buffer.
    let status = unsafe { halo_asr_open(dev.as_ptr(), hef.as_ptr(), &mut ptr, err.ptr(), err.len()) };
    err.check(status)?;
    Ok(Box::new(HailoAsr(ptr)))
}

/// Owns a C++ Speech2Text; used from one thread at a time.
struct HailoAsr(*mut HaloAsr);

// SAFETY: the C++ object is only touched through `&mut self` (one thread at
// a time); it holds no thread-affine state.
unsafe impl Send for HailoAsr {}

impl Drop for HailoAsr {
    fn drop(&mut self) {
        // SAFETY: created by halo_asr_open, closed exactly once.
        unsafe { halo_asr_close(self.0) }
    }
}

/// Whisper wants a bare ISO-639-1 code ("fr" for "fr-CH"); "" = auto-detect.
fn whisper_language(language: Option<&str>) -> Result<CString> {
    let code = language
        .and_then(|l| l.split(['-', '_']).next())
        .map(|l| l.trim().to_ascii_lowercase())
        .filter(|l| l != "auto")
        .unwrap_or_default();
    CString::new(code).map_err(|_| Error::Unsupported("NUL in language".into()))
}

unsafe extern "C" fn on_segment(user: *mut c_void, start: f32, end: f32, text: *const c_char, len: usize) {
    // SAFETY: `user` is the `Vec<Segment>` passed by `HailoAsr::generate`,
    // `text` is valid for `len` bytes during the call.
    let (out, text) = unsafe { (&mut *user.cast::<Vec<Segment>>(), c_text(text, len)) };
    out.push(Segment { start, end, text });
}

impl HailoAsr {
    /// One generate call; segment times relative to `pcm`.
    fn generate(
        &mut self,
        pcm: &[f32],
        language: &CString,
        translate: bool,
        penalty: Option<f32>,
    ) -> Result<Vec<Segment>> {
        let mut segments: Vec<Segment> = Vec::new();
        let mut err = ErrBuf::new();
        // SAFETY: valid model, audio slice and C string; `segments` outlives
        // the call and is only touched by `on_segment` during it.
        let status = unsafe {
            halo_asr_generate(
                self.0,
                pcm.as_ptr(),
                pcm.len(),
                language.as_ptr(),
                c_int::from(translate),
                penalty.unwrap_or(-1.0),
                on_segment,
                (&raw mut segments).cast(),
                err.ptr(),
                err.len(),
            )
        };
        err.check(status)?;
        Ok(segments)
    }
}

impl Asr for HailoAsr {
    fn transcribe(
        &mut self,
        pcm16k: &[f32],
        o: &AsrOptions,
        sink: &mut dyn FnMut(AsrEvent) -> ControlFlow<()>,
    ) -> Result<Vec<Segment>> {
        let language = whisper_language(o.language.as_deref())?;
        // SAFETY: valid model.
        let default_penalty = unsafe { halo_asr_default_penalty(self.0) };
        chunked::transcribe(
            pcm16k,
            chunked::WHISPER_CHUNK,
            chunked::WHISPER_SILENCE_DB,
            chunked::CutAt::Quietest,
            default_penalty,
            sink,
            |audio, penalty| self.generate(audio, &language, o.translate, penalty),
        )
    }
}
