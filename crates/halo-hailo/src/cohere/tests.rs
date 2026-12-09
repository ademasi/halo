use std::path::PathBuf;

use super::*;

/// A tiny model directory: 2 windows (1 s and 3 s), vocabulary of 8.
fn tiny_model() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "halo-cohere-test-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let (vocab, hidden, head_dim, max_pos) = (8usize, 4usize, 2usize, 64usize);
    let window = |secs: usize, tokens: usize| {
        let frames = secs * 100;
        serde_json::json!({
            "frames": frames, "enc_len": enc_len(frames), "tokens": tokens,
            "encoder": {"hef": format!("enc{secs}.hef"), "inputs": [], "outputs": []},
            "decoder": {"hef": format!("dec{secs}.hef"), "inputs": [], "outputs": []},
        })
    };
    let manifest = serde_json::json!({
        "model": "tiny", "windows": [window(3, 12), window(1, 8)],
        "vocab": vocab, "hidden": hidden, "enc_dim": 3, "layers": 1, "kv_heads": 1, "head_dim": head_dim,
        "eos": 3, "mask_neg": -50.0,
        "prompts": {"fr": [5, 6], "auto": [5, 7]},
        "embed": "embed.f16", "rope": "rope.f32", "mel_filters": "mel.f32", "tokenizer": "tokenizer.json",
    });
    std::fs::write(dir.join("cohere.json"), manifest.to_string()).unwrap();
    // Embedding of id i: all ones (f16 0x3c00) times nothing in particular.
    let embed: Vec<u8> = (0..vocab * hidden).flat_map(|_| 0x3c00u16.to_le_bytes()).collect();
    std::fs::write(dir.join("embed.f16"), embed).unwrap();
    let rope: Vec<u8> = (0..2 * max_pos * head_dim)
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
    std::fs::write(dir.join("rope.f32"), rope).unwrap();
    let mel: Vec<u8> = (0..257 * 128).flat_map(|_| 0.01f32.to_le_bytes()).collect();
    std::fs::write(dir.join("mel.f32"), mel).unwrap();
    let tok = serde_json::json!({
        "added_tokens": [{"id": 0, "content": "<unk>", "special": true}, {"id": 3, "content": "<eos>", "special": true},
                         {"id": 5, "content": "<|sot|>", "special": true}, {"id": 6, "content": "<|fr|>", "special": true},
                         {"id": 7, "content": "<|auto|>", "special": true}],
        "model": {"vocab": {"<unk>": 0, "▁oui": 1, "▁non": 2, "<eos>": 3, "!": 4, "<|sot|>": 5, "<|fr|>": 6, "<|auto|>": 7}},
    });
    std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
    dir
}

/// Records what the model is fed; says "oui non !" then EOS on every chunk.
#[derive(Default)]
struct FakeNets {
    encodes: Vec<(usize, usize, usize, usize)>, // window, valid m1, valid m3, finite key_bias
    steps: usize,
    pos: usize,
}

impl CohereNets for FakeNets {
    fn encode(&mut self, w: usize, i: &EncoderIn, enc: &mut [f32]) -> Result<()> {
        let ones = |m: &[f32]| m.iter().filter(|&&v| v == 1.0).count();
        assert_eq!(i.m3.len(), i.key_bias.len());
        let open = i.key_bias.iter().filter(|&&v| v == 0.0).count();
        self.encodes.push((w, ones(i.m1), ones(i.m3), open));
        enc.fill(1.0);
        self.pos = 0;
        Ok(())
    }

    fn step(&mut self, _w: usize, i: &StepIn, out: &mut StepOut) -> Result<()> {
        assert!(i.enc.iter().all(|&v| v == 1.0));
        self.steps += 1;
        self.pos += 1;
        out.logits.fill(0.0);
        // Prompt of 2: the 2nd step emits the first token.
        let script = [1, 2, 4, 3];
        out.logits[script[(self.pos.max(2) - 2).min(3)]] = 1.0;
        Ok(())
    }
}

fn speech(secs: f32) -> Vec<f32> {
    (0..(secs * 16_000.0) as usize)
        .map(|i| 0.3 * (i as f32 * 0.05).sin())
        .collect()
}

#[test]
fn windows_masks_prompts_and_segments() {
    let dir = tiny_model();
    let m = Manifest::load(&dir.join("cohere.json")).unwrap();
    assert_eq!(m.windows[0].frames, 100, "windows sorted shortest first");
    let mut asr = CohereAsr::new(m, FakeNets::default()).unwrap();

    // 0.8 s: the 1 s window; 80 frames -> 40, 20, 10 valid of 50, 25, 13.
    let fr = AsrOptions {
        language: Some("fr".into()),
        translate: false,
    };
    let segs = asr
        .transcribe(&speech(0.8), &fr, &mut |_| ControlFlow::Continue(()))
        .unwrap();
    assert_eq!(segs.len(), 1);
    assert_eq!(segs[0].text, "oui non!");
    assert!((segs[0].end - 0.8).abs() < 1e-3);
    assert_eq!(asr.nets.encodes, vec![(0, 40, 10, 10)]);

    // 2.5 s: the 3 s window, auto language.
    let auto = AsrOptions::default();
    asr.transcribe(&speech(2.5), &auto, &mut |_| ControlFlow::Continue(()))
        .unwrap();
    assert_eq!(asr.nets.encodes[1].0, 1);
    assert_eq!(asr.nets.encodes[1].2, enc_len(250));

    // 7 s: chunks of at most 3 s (the longest window), one segment each.
    asr.nets.encodes.clear();
    let segs = asr
        .transcribe(&speech(7.0), &fr, &mut |_| ControlFlow::Continue(()))
        .unwrap();
    assert!(segs.len() >= 3 && asr.nets.encodes.len() == segs.len());
    assert!(segs.iter().all(|s| s.end - s.start <= 3.0 + 1e-3));
    assert!(segs.windows(2).all(|w| (w[0].end - w[1].start).abs() < 1e-3));
    assert!((segs.last().unwrap().end - 7.0).abs() < 1e-3);

    for bad in [
        AsrOptions {
            language: Some("xx".into()),
            translate: false,
        },
        AsrOptions {
            language: None,
            translate: true,
        },
    ] {
        let r = asr.transcribe(&speech(0.5), &bad, &mut |_| ControlFlow::Continue(()));
        assert!(matches!(r, Err(Error::Unsupported(_))), "{r:?}");
    }
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn encoder_lengths() {
    assert_eq!(enc_len(3500), 438);
    assert_eq!(enc_len(1000), 125);
    assert_eq!(enc_len(0), 0);
    assert_eq!(enc_len(1), 1);
}

/// Golden vectors from cohere-hailo (`scripts/10_halod_bundle.py`): the
/// numpy frontend's features and the reference transcripts of the test
/// clips. Runs when COHERE_BUNDLE points at a bundle directory.
#[test]
fn bundle_golden_vectors() {
    let Some(dir) = std::env::var_os("COHERE_BUNDLE").map(PathBuf::from) else {
        eprintln!("COHERE_BUNDLE not set: skipped");
        return;
    };
    let m = Manifest::load(&dir.join("cohere.json")).unwrap();
    let mel = Mel::new(&f32s(&std::fs::read(m.path(&m.mel_filters)).unwrap())).unwrap();
    let vocab = vocab::Vocab::from_tokenizer_json(&std::fs::read_to_string(m.path(&m.tokenizer)).unwrap()).unwrap();
    let golden: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("test/golden.json")).unwrap()).unwrap();
    let (mut worst, mut compared, mut values) = (0.0f32, 0, 0usize);
    for c in golden["clips"].as_array().unwrap() {
        let id = c["id"].as_str().unwrap();
        let ids: Vec<u32> = c["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(vocab.decode(&ids), c["text"].as_str().unwrap(), "{id}");
        let Some(frames) = c["frames"].as_u64() else { continue };
        let pcm = f32s(&std::fs::read(dir.join(format!("test/{id}.pcm.f32"))).unwrap());
        let want = f32s(&std::fs::read(dir.join(format!("test/{id}.feats.f32"))).unwrap());
        let mut got = vec![0.0; want.len()];
        let valid = mel.features(&pcm, frames as usize, &mut got);
        assert_eq!(valid as u64, c["valid"].as_u64().unwrap(), "{id}");
        let diff = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        worst = worst.max(diff);
        compared += 1;
        values += got.iter().filter(|v| **v != 0.0).count();
        assert!(diff < 2e-3, "{id}: max |diff| {diff}");
    }
    assert!(compared > 0, "no feature vectors in the bundle");
    eprintln!("features: {compared} clips, {values} non-zero values, worst max |diff| {worst}");
}
