use std::path::PathBuf;

use super::*;

const F: usize = 100; // 1 s window
const C: usize = 3;
const ENC_HEADS: usize = 2;
const HEADS: usize = 2; // decoder: 1 layer x 2 heads
const L: usize = 12; // cache slots
const W: usize = 4; // cache row width
const E: usize = 4; // hidden
const D: usize = 2; // head dim
const V: usize = 8; // vocabulary
const EOS: u32 = 3;

fn write_f32(path: PathBuf, v: impl IntoIterator<Item = f32>) {
    let b: Vec<u8> = v.into_iter().flat_map(f32::to_le_bytes).collect();
    std::fs::write(path, b).unwrap();
}

fn t(name: &str, shape: &[usize]) -> serde_json::Value {
    serde_json::json!({"name": name, "stream": format!("n/{name}"), "shape": shape})
}

/// A tiny model directory: a 1 s window, 2 encoder blocks, a 1-layer
/// decoder, vocabulary of 8, a 1-token prefix.
fn tiny_model() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "halo-cohere-test-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let s = enc_len(F);
    let block = |last: bool| {
        let outs = if last {
            vec![t("enc_in", &[1, s, C]), t("ms", &[1, s, HEADS])]
        } else {
            vec![t("y", &[1, s, C])]
        };
        serde_json::json!({"hef": "b.hef", "outputs": outs,
            "inputs": [t("x", &[1, s, C]), t("frame_mask", &[1, s, 1]), t("key_mask", &[1, s, ENC_HEADS * s])]})
    };
    let manifest = serde_json::json!({
        "model": "tiny", "eos": EOS,
        "prompts": {"fr": [5, 6], "auto": [5, 7]},
        "front": {"hef": "front.hef",
            "inputs": [t("feats_t", &[1, 1, F, 128]), t("m1", &[1, 1, 50, 1]), t("m2", &[1, 1, 25, 1])],
            "outputs": [t("sub", &[1, s, C])]},
        "blocks": [block(false), block(true)],
        "decoder": {"hef": "dec.hef",
            "inputs": [t("tok", &[1, 1, E]), t("tok_n", &[1, 1, E]), t("cos", &[1, 1, HEADS * D]),
                       t("sin", &[1, 1, HEADS * D]), t("past_k0", &[1, L, W]), t("past_v0", &[1, L, W]),
                       t("bias", &[1, 1, HEADS * (L + 1)]), t("enc", &[1, s, C]), t("inv_r", &[1, 1, HEADS * s]),
                       t("enc_keep", &[1, 1, HEADS * s])],
            "outputs": [t("logits", &[1, 1, V]), t("new_k", &[1, 1, W]), t("new_v", &[1, 1, W])]},
        "tail": {"khead": [1.0, 2.0], "fix": 60.0},
        "prefix": {"ids": [5], "k": "prefix_k.f32", "v": "prefix_v.f32"},
        "stream_scale": "stream_scale.f32", "enc_scale": "enc_scale.f32", "ck": "ck.f32",
        "embed": "embed.f32", "embed_rms": "embed_rms.f32", "rope": "rope.f32",
        "mel_filters": "mel.f32", "tokenizer": "tokenizer.json",
    });
    std::fs::write(dir.join("cohere.json"), manifest.to_string()).unwrap();
    write_f32(dir.join("prefix_k.f32"), [7.0; W]);
    write_f32(dir.join("prefix_v.f32"), [-7.0; W]);
    write_f32(dir.join("stream_scale.f32"), [2.0; C]);
    write_f32(dir.join("enc_scale.f32"), [1.0; C]);
    write_f32(dir.join("ck.f32"), (0..HEADS * C).map(|i| (i % 2) as f32));
    write_f32(dir.join("embed.f32"), (0..V * E).map(|i| (i / E) as f32 + 1.0));
    write_f32(dir.join("embed_rms.f32"), (0..V).map(|i| i as f32 + 1.0));
    // cos row p = (p, p), sin row p = (-p, -p); 64 positions
    write_f32(
        dir.join("rope.f32"),
        (0..2 * 64 * D).map(|i| {
            let p = (i % (64 * D) / D) as f32;
            if i < 64 * D { p } else { -p }
        }),
    );
    write_f32(dir.join("mel.f32"), [0.01; 257 * 128]);
    let tok = serde_json::json!({
        "added_tokens": [{"id": 0, "content": "<unk>", "special": true}, {"id": 3, "content": "<eos>", "special": true},
                         {"id": 5, "content": "<|sot|>", "special": true}, {"id": 6, "content": "<|fr|>", "special": true},
                         {"id": 7, "content": "<|auto|>", "special": true}],
        "model": {"vocab": {"<unk>": 0, "▁oui": 1, "▁non": 2, "<eos>": 3, "!": 4, "<|sot|>": 5, "<|fr|>": 6, "<|auto|>": 7}},
    });
    std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
    dir
}

/// Plays the nets: holds every input, checks what the host feeds, says
/// "oui non !" then EOS on every window.
struct FakeNets {
    ins: Vec<Vec<Vec<f32>>>,
    outs: Vec<Vec<Vec<f32>>>,
    /// Per window: valid m1 frames, valid encoder frames.
    windows: Vec<(usize, usize)>,
    steps: usize,
}

impl FakeNets {
    fn new(m: &Manifest) -> Self {
        let lens = |v: &[Tensor]| v.iter().map(|t| vec![0.0; t.len()]).collect::<Vec<_>>();
        Self {
            ins: m.nets().iter().map(|n| lens(&n.inputs)).collect(),
            outs: m.nets().iter().map(|n| lens(&n.outputs)).collect(),
            windows: Vec::new(),
            steps: 0,
        }
    }
}

fn ones(v: &[f32]) -> usize {
    v.iter().filter(|&&x| x == 1.0).count()
}

impl Nets for FakeNets {
    fn set(&mut self, net: usize, input: usize, at: usize, x: &[f32]) -> Result<()> {
        self.ins[net][input][at..at + x.len()].copy_from_slice(x);
        Ok(())
    }

    fn run(&mut self, net: usize) -> Result<()> {
        let s = enc_len(F);
        let i = &self.ins[net];
        match net {
            0 => {
                // sub = 1.0 everywhere (x2 stream scale on the host)
                self.outs[0][0].fill(1.0);
                self.windows.push((ones(&i[1]), 0));
            }
            1 | 2 => {
                assert!(i[0].iter().all(|&v| v == 2.0 * net as f32), "block input");
                let v3 = ones(&i[1]);
                assert_eq!(ones(&i[2]), v3 * ENC_HEADS * s, "key_mask rows = tile(m3, heads)");
                self.windows.last_mut().unwrap().1 = v3;
                if net == 1 {
                    self.outs[1][0].fill(4.0);
                } else {
                    self.outs[2][0].fill(0.5); // enc_in
                    self.outs[2][1].fill(4.0); // ms -> inv_r = khead / 2
                }
            }
            3 => {
                // tok, tok_n, cos, sin, past_k0, past_v0, bias, enc, inv_r, enc_keep
                let bias = &i[6][..L + 1];
                assert_eq!(bias[L], 1.0);
                let pos = ones(bias) - 1;
                assert!(bias[..pos].iter().all(|&b| b == 1.0) && bias[pos..L].iter().all(|&b| b == 0.0));
                assert_eq!(&i[6][..L + 1], &i[6][L + 1..], "same mask per head");
                let tok = i[0][0] - 1.0; // embedding row id + 1
                assert_eq!(i[1][0], i[0][0] / (tok + 1.0), "tok_n = tok / rms");
                assert_eq!(&i[2][..], &[pos as f32; HEADS * D], "cos row of pos");
                assert_eq!(i[4][..W], [7.0; W], "prefix K");
                assert_eq!(i[5][..W], [-7.0; W], "prefix V");
                for p in 1..L {
                    let want = if p < pos { p as f32 } else { 0.0 };
                    assert!(
                        i[4][p * W..(p + 1) * W].iter().all(|&v| v == want),
                        "cache row {p} at pos {pos}"
                    );
                }
                let v3 = self.windows.last().unwrap().1;
                assert_eq!(ones(&i[9]), HEADS * v3, "enc_keep");
                assert!(i[7].iter().all(|&v| v == 0.5), "enc = enc_in");
                assert!(
                    (i[8][0] - 0.5).abs() < 1e-6 && (i[8][s] - 1.0).abs() < 1e-6,
                    "inv_r per head"
                );
                assert!(i[8][v3..s].iter().all(|&v| v == 0.0), "inv_r padding");
                // prompt [5, x]: the step at pos 1 gives the first new token
                let say = [1, 2, 4, EOS];
                let next = say[(pos - 1).min(3)];
                self.outs[3][0].fill(0.0);
                self.outs[3][0][next as usize] = 1.0;
                self.outs[3][1].fill(pos as f32);
                self.outs[3][2].fill(pos as f32);
                self.steps += 1;
            }
            _ => panic!("net {net}"),
        }
        Ok(())
    }

    fn get(&mut self, net: usize, output: usize, y: &mut [f32]) -> Result<()> {
        y.copy_from_slice(&self.outs[net][output]);
        Ok(())
    }
}

fn speech(secs: f32) -> Vec<f32> {
    (0..(secs * 16_000.0) as usize)
        .map(|i| 0.3 * (i as f32 * 0.05).sin())
        .collect()
}

#[test]
fn pipeline_masks_prompts_and_segments() {
    let dir = tiny_model();
    let m = Manifest::load(&dir.join("cohere.json")).unwrap();
    let nets = FakeNets::new(&m);
    let mut asr = CohereAsr::new(m, nets).unwrap();
    assert_eq!(asr.window_len(), 16_000);

    // 0.8 s: 80 frames -> 40, 20, 10 valid of 50, 25, 13.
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
    assert_eq!(asr.nets.windows, vec![(40, 10)]);
    assert_eq!(asr.nets.steps, 4, "from the prefix: 1 prompt step + 3 tokens, EOS last");

    // 2.5 s: windows of at most 1 s, one segment each; the cache rows of
    // the previous window are zeroed (the fake checks).
    asr.nets.windows.clear();
    let segs = asr
        .transcribe(&speech(2.5), &AsrOptions::default(), &mut |_| ControlFlow::Continue(()))
        .unwrap();
    assert!(segs.len() >= 3 && asr.nets.windows.len() == segs.len());
    assert!(segs.iter().all(|s| s.end - s.start <= 1.0 + 1e-3));
    assert!((segs.last().unwrap().end - 2.5).abs() < 1e-3);

    // A quiet recording (speech at -57 dBFS, below Whisper's gate) is still
    // transcribed; digital silence is not.
    let quiet: Vec<f32> = speech(0.8).iter().map(|v| v * 0.0067).collect();
    let segs = asr.transcribe(&quiet, &fr, &mut |_| ControlFlow::Continue(())).unwrap();
    assert_eq!(segs.len(), 1);
    let segs = asr
        .transcribe(&[0.0; 12_800], &fr, &mut |_| ControlFlow::Continue(()))
        .unwrap();
    assert!(segs.is_empty());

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
    assert_eq!(enc_len(1000), 125);
    assert_eq!(enc_len(0), 0);
    assert_eq!(enc_len(1), 1);
}

fn f32_file(dir: &Path, v: &serde_json::Value) -> Vec<f32> {
    f32s(&std::fs::read(dir.join(v.as_str().unwrap())).unwrap())
}

/// Golden vectors of the Python reference: its numpy log-mel on some clips
/// and its `tail_inv_r` (with the fix) on some chip outputs. Runs when
/// COHERE_GOLDEN points at a directory with a `golden.json`.
#[test]
fn golden_vectors() {
    let Some(dir) = std::env::var_os("COHERE_GOLDEN").map(PathBuf::from) else {
        eprintln!("COHERE_GOLDEN not set: skipped");
        return;
    };
    let g: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("golden.json")).unwrap()).unwrap();
    let mel = Mel::new(&f32_file(&dir, &g["mel_filters"])).unwrap();
    for c in g["mel"].as_array().unwrap() {
        let wav = f32_file(&dir, &c["wav"]);
        let want = f32_file(&dir, &c["feats"]);
        let frames = c["frames"].as_u64().unwrap() as usize;
        let mut got = vec![0.0; frames * N_MELS];
        let valid = mel.features(&wav, frames, &mut got);
        assert_eq!(valid as u64, c["valid"].as_u64().unwrap());
        let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        eprintln!(
            "mel {}: {differ} of {} values differ, max |diff| {worst:e}",
            c["id"],
            got.len()
        );
        assert!(worst < 1e-5, "{}", c["id"]);
    }
    let khead: Vec<f32> = g["khead"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let (enc_scale, ck) = (f32_file(&dir, &g["enc_scale"]), f32_file(&dir, &g["ck"]));
    for c in g["inv_r"].as_array().unwrap() {
        let (ms, enc_in, want) = (
            f32_file(&dir, &c["ms"]),
            f32_file(&dir, &c["enc_in"]),
            f32_file(&dir, &c["out"]),
        );
        let valid = c["valid"].as_u64().unwrap() as usize;
        let got = tail::inv_r(
            &ms,
            valid,
            &khead,
            &enc_in,
            &enc_scale,
            &ck,
            c["fix"].as_f64().unwrap() as f32,
        );
        let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| ((a - b) / b.abs().max(1e-6)).abs())
            .fold(0.0, f32::max);
        eprintln!(
            "inv_r {}: {differ} of {} values differ, max rel diff {worst:e}",
            c["id"],
            got.len()
        );
        assert!(worst < 1e-5, "{}", c["id"]);
    }
}
