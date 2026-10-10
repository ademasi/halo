//! GenAI on the real Hailo-10H (on the Hailo host only):
//!
//! ```sh
//! HALO_DEVICE=1 cargo test -p halo-hailo --features hailo --test genai_device -- --ignored --nocapture
//! ```
//!
//! HEFs default to `$HOME/hailo/models/` (halod's default `models_dir`) and
//! can be overridden with `HALO_WHISPER_HEF`, `HALO_LLM_HEF` and
//! `HALO_VLM_HEF`. The Whisper tests need speech as raw f32le 16 kHz mono:
//! `HALO_TEST_AUDIO` (at least 30 s) and, for the concurrent test,
//! `HALO_TEST_AUDIO_LONG` (falls back to `HALO_TEST_AUDIO`); they are skipped
//! when unset. `crates/halo-hailo/MODELS.md` names a public-domain speech
//! that fits. Audio may be private, so its text is printed only with
//! `HALO_PRINT_TRANSCRIPT=1`.
#![cfg(feature = "hailo")]

use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use halo_hailo::{AsrEvent, AsrOptions, Device, Error, Finish, Frame, GenParams, Llm};

fn enabled() -> bool {
    std::env::var("HALO_DEVICE").is_ok_and(|v| v == "1")
}

/// One model at a time: the host's RAM may be tight.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn device() -> Arc<dyn Device> {
    static DEV: OnceLock<Arc<dyn Device>> = OnceLock::new();
    DEV.get_or_init(|| halo_hailo::open_hailo().expect("open the Hailo device"))
        .clone()
}

fn path(var: &str, default: &str) -> PathBuf {
    std::env::var_os(var)
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::home_dir().unwrap().join(default))
}

/// The first of `vars` that is set; `None` (and a note) when none is, so the
/// test skips.
fn test_audio(vars: &[&str]) -> Option<PathBuf> {
    let found = vars.iter().find_map(std::env::var_os).map(PathBuf::from);
    if found.is_none() {
        eprintln!("skipped: set {} to raw f32le 16 kHz mono speech", vars.join(" or "));
    }
    found
}

/// Raw f32le 16 kHz mono, at most `secs` seconds of it.
fn read_pcm(file: PathBuf, secs: Option<usize>) -> Vec<f32> {
    let bytes = std::fs::read(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
    let samples = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b));
    match secs {
        Some(s) => samples.take(s * 16_000).collect(),
        None => samples.collect(),
    }
}

fn whisper_hef() -> PathBuf {
    path("HALO_WHISPER_HEF", "hailo/models/Whisper-Small.hef")
}

fn llm_hef() -> PathBuf {
    path("HALO_LLM_HEF", "hailo/models/Qwen3-1.7B-Instruct.hef")
}

fn user(text: &str) -> Vec<String> {
    vec![serde_json::json!({"role": "user", "content": text}).to_string()]
}

fn chat(llm: &mut dyn Llm, prompt: &str, max_tokens: u32) -> (String, halo_hailo::GenStats, f64) {
    let mut reply = String::new();
    let t = Instant::now();
    let p = GenParams {
        max_tokens,
        temperature: Some(0.0),
        ..GenParams::default()
    };
    let stats = llm
        .generate(&user(prompt), &[], &p, &mut |d| {
            reply.push_str(d);
            ControlFlow::Continue(())
        })
        .unwrap();
    (reply, stats, t.elapsed().as_secs_f64())
}

#[test]
#[ignore = "needs the Hailo-10H: HALO_DEVICE=1"]
fn device_info_and_temperature() {
    if !enabled() {
        return;
    }
    let dev = device();
    let info = dev.info();
    eprintln!("device {} fw {}", info.arch, info.fw_version);
    assert_eq!(info.arch, "HAILO10H");
    assert!(info.fw_version.starts_with("5."));
    let t = dev.temperature_c().expect("temperature");
    eprintln!("temperature {t:.1} °C");
    assert!((15.0..120.0).contains(&t));
}

#[test]
#[ignore = "needs the Hailo-10H: HALO_DEVICE=1"]
fn whisper_small_transcribes_an_excerpt() {
    if !enabled() {
        return;
    }
    let Some(audio) = test_audio(&["HALO_TEST_AUDIO"]) else {
        return;
    };
    let _serial = serial();
    const SECS: usize = 30;
    let pcm = read_pcm(audio, Some(SECS));
    assert_eq!(pcm.len(), SECS * 16_000);

    let t = Instant::now();
    let mut asr = device().open_asr(&whisper_hef()).unwrap();
    let load = t.elapsed().as_secs_f64();

    let (mut seen, mut progress) = (0, 0.0f32);
    let t = Instant::now();
    let segments = asr
        .transcribe(&pcm, &AsrOptions::default(), &mut |ev| {
            match ev {
                AsrEvent::Segment(_) => seen += 1,
                AsrEvent::Progress(p) => {
                    assert!(p >= progress);
                    progress = p;
                }
            }
            ControlFlow::Continue(())
        })
        .unwrap();
    let dt = t.elapsed().as_secs_f64();
    eprintln!(
        "whisper-small: load {load:.2} s, {SECS} s audio in {dt:.2} s (rtf {:.2}), {} segments",
        dt / SECS as f64,
        segments.len()
    );
    assert!(!segments.is_empty());
    assert_eq!(seen, segments.len());
    assert_eq!(progress, 1.0);
    for w in segments.windows(2) {
        assert!(w[0].start <= w[1].start);
    }
    for s in &segments {
        assert!(0.0 <= s.start && s.start <= s.end && s.end <= SECS as f32 + 0.01);
        assert!(!s.text.trim().is_empty());
        if std::env::var_os("HALO_PRINT_TRANSCRIPT").is_some() {
            eprintln!("  [{:5.1} {:5.1}] {}", s.start, s.end, s.text);
        }
    }

    // Abort at the first chunk boundary.
    let r = asr.transcribe(&pcm, &AsrOptions::default(), &mut |_| ControlFlow::Break(()));
    assert_eq!(r.unwrap_err(), Error::Aborted);
}

#[test]
#[ignore = "needs the Hailo-10H: HALO_DEVICE=1"]
fn llm_replies_streams_and_aborts() {
    if !enabled() {
        return;
    }
    let _serial = serial();
    let t = Instant::now();
    let mut llm = device().open_llm(&llm_hef()).unwrap();
    eprintln!(
        "llm: load {:.2} s, context {}",
        t.elapsed().as_secs_f64(),
        llm.max_context()
    );
    assert_eq!(llm.max_context(), 2048);

    let (reply, first, dt) = chat(llm.as_mut(), "Say hello in French.", 64);
    eprintln!(
        "llm: {reply:?} {first:?} in {dt:.2} s ({:.1} tok/s overall)",
        first.completion_tokens as f64 / dt
    );
    assert!(!reply.trim().is_empty() && !reply.contains("<|"));
    assert_eq!(first.finish, Finish::Stop);
    assert!(first.prompt_tokens > 5 && first.completion_tokens > 0);

    // Longer reply for a steadier tok/s figure, cut by max_tokens.
    let (_, stats, dt) = chat(llm.as_mut(), "Write a short story about a cat.", 100);
    eprintln!(
        "llm: {stats:?} in {dt:.2} s ({:.1} tok/s)",
        stats.completion_tokens as f64 / dt
    );
    assert_eq!(stats.finish, Finish::Length);

    // The sink aborts after five deltas.
    let mut n = 0;
    let p = GenParams::default();
    let stats = llm
        .generate(&user("Count from 1 to 200, comma separated."), &[], &p, &mut |_| {
            n += 1;
            if n == 5 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
    eprintln!("llm abort: {stats:?}");
    assert_eq!(stats.finish, Finish::Aborted);
    assert_eq!(n, 5);

    // A stop sequence ends the reply without being emitted.
    let p = GenParams {
        stop: vec!["5".into()],
        temperature: Some(0.0),
        ..GenParams::default()
    };
    let mut text = String::new();
    let stats = llm
        .generate(&user("Count from 1 to 10, comma separated."), &[], &p, &mut |d| {
            text.push_str(d);
            ControlFlow::Continue(())
        })
        .unwrap();
    eprintln!("llm stop: {text:?} {stats:?}");
    assert_eq!(stats.finish, Finish::Stop);
    assert!(text.contains('4') && !text.contains('5'));

    // Stateless: the same request again sees the same (cleared) context,
    // and the host-side count matches what the device used.
    let (_, again, _) = chat(llm.as_mut(), "Say hello in French.", 64);
    assert_eq!(again.prompt_tokens, first.prompt_tokens);
    let t = Instant::now();
    let n = llm.count_tokens(&user("Say hello in French."), &[]).unwrap();
    eprintln!("llm count_tokens: {n} in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    assert_eq!(n, first.prompt_tokens);

    let long = "word ".repeat(3000);
    let r = llm.generate(&user(&long), &[], &GenParams::default(), &mut |_| {
        ControlFlow::Continue(())
    });
    eprintln!("llm overflow: {r:?}");
    assert!(matches!(r, Err(Error::ContextOverflow { max: 2048, .. })), "{r:?}");
}

#[test]
#[ignore = "needs the Hailo-10H: HALO_DEVICE=1"]
fn vlm_describes_a_generated_image() {
    if !enabled() {
        return;
    }
    let _serial = serial();
    let t = Instant::now();
    let mut vlm = device()
        .open_vlm(&path("HALO_VLM_HEF", "hailo/models/Qwen3-VL-2B-Instruct.hef"))
        .unwrap();
    let (h, w, c) = vlm.frame_shape();
    eprintln!("vlm: load {:.2} s, frame {w}x{h}x{c}", t.elapsed().as_secs_f64());
    assert_eq!(c, 3);

    // A red disc on a white background.
    let mut rgb = vec![255u8; (h * w * 3) as usize];
    let (cx, cy, r) = (w as f32 / 2.0, h as f32 / 2.0, h.min(w) as f32 / 3.0);
    for y in 0..h {
        for x in 0..w {
            if (x as f32 - cx).hypot(y as f32 - cy) < r {
                let i = ((y * w + x) * 3) as usize;
                rgb[i..i + 3].copy_from_slice(&[220, 20, 20]);
            }
        }
    }
    let frame = Frame {
        width: w,
        height: h,
        rgb,
    };
    let p = GenParams {
        max_tokens: 64,
        temperature: Some(0.0),
        ..GenParams::default()
    };
    let mut reply = String::new();
    let t = Instant::now();
    let question = "What shape and colour is in this image? Answer in one short sentence.";
    let stats = vlm
        .generate_vision(&user(question), &[], &[frame], &p, &mut |d| {
            reply.push_str(d);
            ControlFlow::Continue(())
        })
        .unwrap();
    let dt = t.elapsed().as_secs_f64();
    eprintln!(
        "vlm: {reply:?} {stats:?} in {dt:.2} s ({:.1} tok/s overall)",
        stats.completion_tokens as f64 / dt
    );
    assert!(!reply.trim().is_empty());
    assert!(reply.to_lowercase().contains("red"), "{reply:?}");
    let with_image =
        serde_json::json!({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]});
    assert_eq!(
        vlm.count_tokens(&[with_image.to_string()], &[]).unwrap(),
        stats.prompt_tokens
    );

    // Text-only through the same model.
    let (reply, stats, _) = chat(vlm.as_mut(), "Say hello in French.", 32);
    eprintln!("vlm text: {reply:?} {stats:?}");
    assert!(!reply.trim().is_empty());
    assert_eq!(
        vlm.count_tokens(&user("Say hello in French."), &[]).unwrap(),
        stats.prompt_tokens
    );
}

/// What halod does: every model on its own thread, loading and running at
/// the same time, while the status ticker reads the temperature.
#[test]
#[ignore = "needs the Hailo-10H: HALO_DEVICE=1"]
fn concurrent_models_and_temperature_polling() {
    if !enabled() {
        return;
    }
    let Some(audio) = test_audio(&["HALO_TEST_AUDIO_LONG", "HALO_TEST_AUDIO"]) else {
        return;
    };
    let _serial = serial();
    let dev = device();
    let stop = Arc::new(AtomicBool::new(false));
    let poller = std::thread::spawn({
        let (dev, stop) = (dev.clone(), stop.clone());
        move || {
            let (mut ok, mut failed) = (0, 0);
            while !stop.load(Ordering::Relaxed) {
                match dev.temperature_c() {
                    Some(_) => ok += 1,
                    None => failed += 1,
                }
                std::thread::sleep(Duration::from_millis(250));
            }
            (ok, failed)
        }
    });

    let asr = std::thread::spawn({
        let dev = dev.clone();
        move || {
            let t = Instant::now();
            let mut asr = dev.open_asr(&whisper_hef()).unwrap();
            let load = t.elapsed().as_secs_f64();
            let pcm = read_pcm(audio, None);
            let opts = AsrOptions {
                language: Some("en".into()),
                translate: false,
            };
            let t = Instant::now();
            let segments = asr.transcribe(&pcm, &opts, &mut |_| ControlFlow::Continue(())).unwrap();
            let secs = pcm.len() as f64 / 16_000.0;
            let dt = t.elapsed().as_secs_f64();
            eprintln!(
                "concurrent asr: load {load:.2} s, {secs:.0} s audio in {dt:.1} s (rtf {:.2}), {} segments",
                dt / secs,
                segments.len()
            );
            assert!(!segments.is_empty());
        }
    });
    let llm = std::thread::spawn({
        let dev = dev.clone();
        move || {
            let t = Instant::now();
            let mut llm = dev.open_llm(&llm_hef()).unwrap();
            eprintln!("concurrent llm: load {:.2} s", t.elapsed().as_secs_f64());
            for _ in 0..3 {
                let (_, stats, dt) = chat(llm.as_mut(), "Write a short story about a cat.", 100);
                eprintln!(
                    "concurrent llm: {} tokens in {dt:.1} s ({:.1} tok/s)",
                    stats.completion_tokens,
                    stats.completion_tokens as f64 / dt
                );
                assert_eq!(stats.finish, Finish::Length);
            }
        }
    });
    let (asr, llm) = (asr.join(), llm.join());
    stop.store(true, Ordering::Relaxed);
    let (ok, failed) = poller.join().unwrap();
    eprintln!("temperature reads during the run: {ok} ok, {failed} failed");
    asr.unwrap();
    llm.unwrap();
    assert_eq!(failed, 0);
}

/// Qwen3-VL-2B, halo's only default language model: text without frames,
/// tools rendered into the system prompt (the VLM API takes no tools), and
/// whether the Instruct model ever opens a `<think>` block. Run it on its
/// own (`-- --ignored --exact qwen3_vl_text_tools_and_think`): a process can
/// open one LLM/VLM in its lifetime.
#[test]
#[ignore = "needs the Hailo-10H: HALO_DEVICE=1"]
fn qwen3_vl_text_tools_and_think() {
    if !enabled() {
        return;
    }
    let _serial = serial();
    let t = Instant::now();
    let mut vlm = device()
        .open_vlm(&path("HALO_VLM_HEF", "hailo/models/Qwen3-VL-2B-Instruct.hef"))
        .unwrap();
    let (h, w, c) = vlm.frame_shape();
    eprintln!(
        "qwen3-vl: load {:.2} s, frame {w}x{h}x{c}, context {}",
        t.elapsed().as_secs_f64(),
        vlm.max_context()
    );

    let (reply, stats, dt) = chat(vlm.as_mut(), "Bonjour, présente-toi en une phrase.", 64);
    eprintln!("text: {reply:?} {stats:?} {dt:.2} s");
    assert!(!reply.trim().is_empty());

    let tools = [serde_json::json!({"type": "function", "function": {
        "name": "get_weather", "description": "Current weather in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}})
    .to_string()];
    let p = GenParams {
        max_tokens: 96,
        temperature: Some(0.0),
        ..GenParams::default()
    };
    let mut reply = String::new();
    let stats = vlm
        .generate(&user("What is the weather in Bern right now?"), &tools, &p, &mut |d| {
            reply.push_str(d);
            ControlFlow::Continue(())
        })
        .unwrap();
    eprintln!("tools: {reply:?} {stats:?}");

    for prompt in [
        "Think step by step, then answer: what is 17 * 23?",
        "<think>\nLet me reason first.\n</think>\nWhat is the capital of Japan? Show your reasoning.",
    ] {
        let (reply, stats, dt) = chat(vlm.as_mut(), prompt, 160);
        eprintln!(
            "think probe: contains <think>: {} · {stats:?} {dt:.2} s\n{reply}",
            reply.contains("<think>")
        );
    }
}
