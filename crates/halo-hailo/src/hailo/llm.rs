//! LLM and VLM over the GenAI C++ API (`cpp/genai.cc`).
//!
//! Every request is stateless: the C++ side clears the context first. The
//! runtime does not check the prompt against the context, so the prompt is
//! counted here first (the model's chat template rendered on the host, then
//! tokenized by the model) and `max_tokens` is clamped to what is left.

use std::any::Any;
use std::ffi::{c_char, c_int, c_void};
use std::ops::ControlFlow;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::path::Path;

use serde_json::Value;

use super::genai::hef_cstring;
use super::template::ChatTemplate;
use super::{DevicePtr, ErrBuf, HaloDevice, prompt};
use crate::{Error, Finish, Frame, GenParams, GenStats, Llm, Result, Vlm};

#[repr(C)]
struct HaloLlm {
    _private: [u8; 0],
}

/// Mirrors `HaloGenParams` in genai.cc.
#[repr(C)]
struct HaloGenParams {
    max_tokens: u32,
    /// < 0: model default; 0: greedy.
    temperature: f32,
    /// <= 0: model default.
    top_p: f32,
    /// 0: model default.
    top_k: u32,
    /// < 0: random.
    seed: i64,
}

/// Mirrors `HaloGenResult` in genai.cc.
#[repr(C)]
#[derive(Default)]
struct HaloGenResult {
    /// Prompt + every token read.
    context_used: u32,
    /// Tokens read, the end-of-turn token included.
    reads: u32,
    /// Tokens passed to the callback.
    emitted: u32,
    /// 0 stop, 1 length, 2 aborted by the callback.
    finish: c_int,
}

type TextCb = unsafe extern "C" fn(user: *mut c_void, text: *const c_char, len: usize) -> c_int;

unsafe extern "C" {
    fn halo_llm_open(
        dev: *mut HaloDevice,
        hef: *const c_char,
        vision: c_int,
        out: *mut *mut HaloLlm,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    fn halo_llm_close(model: *mut HaloLlm);
    fn halo_llm_max_context(model: *mut HaloLlm, out: *mut u32, err: *mut c_char, err_len: usize) -> c_int;
    fn halo_llm_prompt_template(
        model: *mut HaloLlm,
        cb: TextCb,
        user: *mut c_void,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    fn halo_vlm_frame_shape(
        model: *mut HaloLlm,
        h: *mut u32,
        w: *mut u32,
        c: *mut u32,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    fn halo_llm_tokenize(
        model: *mut HaloLlm,
        text: *const c_char,
        len: usize,
        count: *mut u32,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    fn halo_llm_generate(
        model: *mut HaloLlm,
        messages: *const *const c_char,
        message_lens: *const usize,
        n_messages: usize,
        tools: *const *const c_char,
        tool_lens: *const usize,
        n_tools: usize,
        frames: *const *const u8,
        n_frames: usize,
        params: *const HaloGenParams,
        cb: TextCb,
        user: *mut c_void,
        out: *mut HaloGenResult,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
}

pub(super) fn open_llm(dev: &DevicePtr, hef: &Path) -> Result<Box<dyn Llm>> {
    Ok(Box::new(HailoLlm::open(dev, hef, false)?))
}

pub(super) fn open_vlm(dev: &DevicePtr, hef: &Path) -> Result<Box<dyn Vlm>> {
    Ok(Box::new(HailoLlm::open(dev, hef, true)?))
}

/// The caller's sink, the bytes of a character split across two tokens,
/// and a panic caught inside the C callback, re-raised once control is back
/// in Rust.
struct TextSink<'a> {
    f: &'a mut dyn FnMut(&str) -> ControlFlow<()>,
    partial: Vec<u8>,
    panic: Option<Box<dyn Any + Send>>,
}

impl<'a> TextSink<'a> {
    fn new(f: &'a mut dyn FnMut(&str) -> ControlFlow<()>) -> Self {
        Self {
            f,
            partial: Vec::new(),
            panic: None,
        }
    }

    /// Bytes left over at the end, as text.
    fn flush(&mut self) -> ControlFlow<()> {
        if self.partial.is_empty() {
            return ControlFlow::Continue(());
        }
        let text = String::from_utf8_lossy(&std::mem::take(&mut self.partial)).into_owned();
        (self.f)(&text)
    }
}

/// The complete UTF-8 text at the start of `buf`; an incomplete character
/// at its end stays for the next token (byte-level BPE tokens can split
/// one), anything else invalid becomes U+FFFD.
fn take_utf8(buf: &mut Vec<u8>) -> String {
    let valid = match std::str::from_utf8(buf) {
        Ok(_) => buf.len(),
        Err(e) if e.error_len().is_none() => e.valid_up_to(),
        Err(_) => buf.len(),
    };
    let text = String::from_utf8_lossy(&buf[..valid]).into_owned();
    buf.drain(..valid);
    text
}

unsafe extern "C" fn on_text(user: *mut c_void, text: *const c_char, len: usize) -> c_int {
    // SAFETY: `user` is the `TextSink` passed alongside this callback, `text`
    // is valid for `len` bytes during the call.
    let (sink, bytes) = unsafe {
        (
            &mut *user.cast::<TextSink>(),
            std::slice::from_raw_parts(text.cast::<u8>(), len),
        )
    };
    sink.partial.extend_from_slice(bytes);
    let text = take_utf8(&mut sink.partial);
    if text.is_empty() {
        return 0;
    }
    match catch_unwind(AssertUnwindSafe(|| (sink.f)(&text))) {
        Ok(ControlFlow::Continue(())) => 0,
        Ok(ControlFlow::Break(())) => 1,
        Err(panic) => {
            sink.panic = Some(panic);
            1
        }
    }
}

fn c_params(p: &GenParams, max_tokens: u32) -> HaloGenParams {
    HaloGenParams {
        max_tokens,
        temperature: p.temperature.map_or(-1.0, |t| t.max(0.0)),
        top_p: p.top_p.unwrap_or(0.0),
        top_k: p.top_k.unwrap_or(0),
        seed: p.seed.map_or(-1, i64::from),
    }
}

/// Owns a C++ LLM or VLM; used from one thread at a time.
struct HailoLlm {
    ptr: *mut HaloLlm,
    max_context: u32,
    /// (h, w, c) for a VLM, None for a text model.
    frame_shape: Option<(u32, u32, u32)>,
    /// Context tokens an image adds beyond the template's single
    /// `<|image_pad|>`. First the Qwen2-VL rule (14 px patches merged 2×2,
    /// more than Qwen3-VL's 16 px patches need), then what the runtime
    /// counted for the last image prompt.
    image_tokens: u32,
    /// None when the model's template does not compile on the host.
    template: Option<ChatTemplate>,
}

// SAFETY: the C++ object is only touched through `&mut self` (one thread at
// a time); it holds no thread-affine state.
unsafe impl Send for HailoLlm {}

impl Drop for HailoLlm {
    fn drop(&mut self) {
        // SAFETY: created by halo_llm_open, closed exactly once.
        unsafe { halo_llm_close(self.ptr) }
    }
}

impl HailoLlm {
    fn open(dev: &DevicePtr, hef: &Path, vision: bool) -> Result<Self> {
        let hef = hef_cstring(hef)?;
        let (mut ptr, mut err) = (std::ptr::null_mut(), ErrBuf::new());
        // SAFETY: valid device, NUL-terminated path, out-pointer and buffer.
        let status = unsafe {
            halo_llm_open(
                dev.as_ptr(),
                hef.as_ptr(),
                c_int::from(vision),
                &mut ptr,
                err.ptr(),
                err.len(),
            )
        };
        err.check(status)?;
        let mut model = Self {
            ptr,
            max_context: 0,
            frame_shape: None,
            image_tokens: 0,
            template: None,
        };
        // SAFETY: valid model and out-pointer.
        let status = unsafe { halo_llm_max_context(ptr, &mut model.max_context, err.ptr(), err.len()) };
        err.check(status)?;
        if vision {
            let (mut h, mut w, mut c) = (0, 0, 0);
            // SAFETY: valid model and out-pointers.
            let status = unsafe { halo_vlm_frame_shape(ptr, &mut h, &mut w, &mut c, err.ptr(), err.len()) };
            err.check(status)?;
            model.frame_shape = Some((h, w, c));
            model.image_tokens = (h * w / (28 * 28)).saturating_sub(1);
        }
        let mut source = String::new();
        let mut sink = |s: &str| {
            source.push_str(s);
            ControlFlow::Continue(())
        };
        let mut sink = TextSink::new(&mut sink);
        // SAFETY: valid model; `sink` outlives the call.
        let status = unsafe { halo_llm_prompt_template(ptr, on_text, (&raw mut sink).cast(), err.ptr(), err.len()) };
        err.check(status)?;
        let _ = sink.flush();
        model.template = ChatTemplate::new(source).ok();
        Ok(model)
    }

    fn tokenize(&mut self, text: &str) -> Result<u32> {
        let (mut count, mut err) = (0, ErrBuf::new());
        // SAFETY: valid model; `text` is valid for its length.
        let status = unsafe {
            halo_llm_tokenize(
                self.ptr,
                text.as_ptr().cast(),
                text.len(),
                &mut count,
                err.ptr(),
                err.len(),
            )
        };
        err.check(status)?;
        Ok(count)
    }

    /// Prompt length in tokens. Without a usable template, the JSON of the
    /// messages and tools is counted instead, which overestimates.
    fn prompt_tokens(&mut self, messages: &[Value], tools: &[Value], images: usize) -> Result<u32> {
        let rendered = self.template.as_ref().and_then(|t| t.render(messages, tools).ok());
        let text = rendered.unwrap_or_else(|| format!("{}{}", Value::from(messages), Value::from(tools)));
        Ok(self.tokenize(&text)? + images as u32 * self.image_tokens)
    }

    /// One stateless generation. Stop sequences are applied here; the sink
    /// sees only the text before them.
    fn run(
        &mut self,
        messages: &[Value],
        tools: &[Value],
        frames: &[Frame],
        p: &GenParams,
        sink: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<GenStats> {
        let need = self.prompt_tokens(messages, tools, frames.len())?;
        if need >= self.max_context {
            return Err(Error::ContextOverflow {
                need,
                max: self.max_context,
            });
        }
        let budget = p.max_tokens.clamp(1, self.max_context - need);

        let mut stop = prompt::StopFilter::new(&p.stop);
        let (mut stopped, mut aborted) = (false, false);
        let mut forward = |delta: &str| {
            let (text, hit) = stop.push(delta);
            if !text.is_empty() && sink(&text).is_break() {
                aborted = true;
                return ControlFlow::Break(());
            }
            stopped = hit;
            if hit {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        let r = self.generate_raw(messages, tools, frames, c_params(p, budget), &mut forward)?;
        if !stopped && !aborted {
            let rest = stop.finish();
            aborted = !rest.is_empty() && sink(&rest).is_break();
        }
        let finish = match r.finish {
            _ if aborted => Finish::Aborted,
            _ if stopped => Finish::Stop,
            1 => Finish::Length,
            _ => Finish::Stop,
        };
        // Exact when the model finished on its own; an abort flushes tokens
        // into the context that were never read.
        let observed = r.context_used.saturating_sub(r.reads);
        let exact = r.finish != 2 && observed > 0;
        if exact && !frames.is_empty() {
            let text = need.saturating_sub(frames.len() as u32 * self.image_tokens);
            let per_image = observed.saturating_sub(text) / frames.len() as u32;
            if per_image > 0 {
                self.image_tokens = per_image;
            }
        }
        Ok(GenStats {
            prompt_tokens: if exact { observed } else { need },
            completion_tokens: r.emitted,
            finish,
        })
    }

    fn generate_raw(
        &mut self,
        messages: &[Value],
        tools: &[Value],
        frames: &[Frame],
        params: HaloGenParams,
        f: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<HaloGenResult> {
        let messages: Vec<String> = messages.iter().map(Value::to_string).collect();
        let tools: Vec<String> = tools.iter().map(Value::to_string).collect();
        let ptrs = |v: &[String]| v.iter().map(|s| s.as_ptr().cast::<c_char>()).collect::<Vec<_>>();
        let lens = |v: &[String]| v.iter().map(String::len).collect::<Vec<_>>();
        let (message_ptrs, message_lens) = (ptrs(&messages), lens(&messages));
        let (tool_ptrs, tool_lens) = (ptrs(&tools), lens(&tools));
        let frame_ptrs: Vec<*const u8> = frames.iter().map(|f| f.rgb.as_ptr()).collect();
        let mut sink = TextSink::new(f);
        let (mut result, mut err) = (HaloGenResult::default(), ErrBuf::new());
        // SAFETY: every pointer/length pair describes a live Rust buffer
        // (frames were checked against the model's frame size by the caller);
        // `sink` outlives the call and is only touched by `on_text` during it.
        let status = unsafe {
            halo_llm_generate(
                self.ptr,
                message_ptrs.as_ptr(),
                message_lens.as_ptr(),
                messages.len(),
                tool_ptrs.as_ptr(),
                tool_lens.as_ptr(),
                tools.len(),
                frame_ptrs.as_ptr(),
                frames.len(),
                &params,
                on_text,
                (&raw mut sink).cast(),
                &mut result,
                err.ptr(),
                err.len(),
            )
        };
        if let Some(panic) = sink.panic.take() {
            resume_unwind(panic);
        }
        err.check(status)?;
        if result.finish != 2 && sink.flush().is_break() {
            result.finish = 2;
        }
        Ok(result)
    }

    /// Messages and tools as the model takes them, and the image count. The
    /// VLM API has no tools argument, so a VLM gets them rendered into its
    /// system message the way Qwen's chat templates do it.
    fn shape(
        &self,
        messages: &[String],
        tools: &[String],
        frames: Option<usize>,
    ) -> Result<(Vec<Value>, Vec<Value>, usize)> {
        let tools = prompt::tools(tools)?;
        match self.frame_shape {
            Some(_) => {
                let (mut messages, images) = prompt::vision_messages(messages, frames)?;
                prompt::tools_into_system(&mut messages, &tools);
                Ok((messages, Vec::new(), images))
            }
            None => Ok((prompt::text_messages(messages)?, tools, 0)),
        }
    }
}

impl Llm for HailoLlm {
    fn generate(
        &mut self,
        messages: &[String],
        tools: &[String],
        p: &GenParams,
        sink: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<GenStats> {
        let (messages, tools, _) = self.shape(messages, tools, Some(0))?;
        self.run(&messages, &tools, &[], p, sink)
    }

    fn count_tokens(&mut self, messages: &[String], tools: &[String]) -> Result<u32> {
        let (messages, tools, images) = self.shape(messages, tools, None)?;
        self.prompt_tokens(&messages, &tools, images)
    }

    fn max_context(&self) -> u32 {
        self.max_context
    }
}

impl Vlm for HailoLlm {
    fn frame_shape(&self) -> (u32, u32, u32) {
        self.frame_shape.unwrap_or_default()
    }

    fn generate_vision(
        &mut self,
        messages: &[String],
        tools: &[String],
        frames: &[Frame],
        p: &GenParams,
        sink: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<GenStats> {
        let (h, w, c) = self.frame_shape();
        if let Some(f) = frames
            .iter()
            .find(|f| (f.height, f.width) != (h, w) || f.rgb.len() != (h * w * c) as usize)
        {
            return Err(Error::Unsupported(format!(
                "frame is {}x{} ({} bytes), the model takes {w}x{h}x{c}",
                f.width,
                f.height,
                f.rgb.len()
            )));
        }
        let (messages, tools, _) = self.shape(messages, tools, Some(frames.len()))?;
        self.run(&messages, &tools, frames, p, sink)
    }
}

#[cfg(test)]
mod tests {
    use super::take_utf8;

    #[test]
    fn characters_split_across_tokens_are_joined() {
        let euro = "€".as_bytes();
        let mut buf = b"a".to_vec();
        buf.extend_from_slice(&euro[..2]);
        assert_eq!(take_utf8(&mut buf), "a");
        assert_eq!(buf, &euro[..2]);
        buf.extend_from_slice(&euro[2..]);
        assert_eq!(take_utf8(&mut buf), "€");
        assert!(buf.is_empty());
        let mut bad = vec![b'x', 0xff, b'y'];
        assert_eq!(take_utf8(&mut bad), "x\u{fffd}y");
    }
}
