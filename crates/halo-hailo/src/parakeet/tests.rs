use std::path::PathBuf;

use super::*;
use crate::cohere::enc_len;

const F: usize = 200; // 2 s window
const C: usize = 3;
const HEADS: usize = 2;
const P: usize = 4;
const W: usize = 4; // decoder slice
const V: usize = 9; // 8 tokens + blank
const DURS: [usize; 5] = [0, 1, 2, 3, 4];

fn write_f32(path: PathBuf, v: impl IntoIterator<Item = f32>) {
    let b: Vec<u8> = v.into_iter().flat_map(f32::to_le_bytes).collect();
    std::fs::write(path, b).unwrap();
}

fn t(name: &str, shape: &[usize]) -> serde_json::Value {
    serde_json::json!({"name": name, "stream": format!("n/{name}"), "shape": shape})
}

/// A tiny model directory: a 2 s window, 2 blocks, a 4-wide joint, 8
/// tokens.
fn tiny_model() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "halo-parakeet-test-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let s = enc_len(F);
    let block = |last: bool| {
        let y = if last { t("enc", &[1, s, P]) } else { t("y", &[1, s, C]) };
        serde_json::json!({"hef": "b.hef", "outputs": [y],
            "inputs": [t("x", &[1, s, C]), t("frame_mask", &[1, s, 1]), t("key_mask", &[1, s, HEADS * s])]})
    };
    let st = |n: &str| t(n, &[1, 1, P]);
    let manifest = serde_json::json!({
        "model": "tiny", "kind": "parakeet-tdt",
        "front": {"hef": "front.hef",
            "inputs": [t("feats_t", &[1, 1, F, 128]), t("m1", &[1, 1, 100, 1]), t("m2", &[1, 1, 50, 1])],
            "outputs": [t("x", &[1, s, C])]},
        "cleaner": {"hef": "cl.hef", "inputs": [t("x", &[1, s, C]), t("cleaner_mask", &[1, s, C])],
            "outputs": [t("y", &[1, s, C])]},
        "blocks": [block(false), block(true)],
        "decoder": {"hef": "dec.hef",
            "inputs": [st("emb"), st("h0"), st("c0"), st("h1"), st("c1"), t("enc", &[1, W, P])],
            "outputs": [st("h0o"), st("c0o"), st("h1o"), st("c1o"), t("ltok", &[1, W, V]), t("ldur", &[1, W, 5])]},
        "embed": "embed.f32", "mel_filters": "mel.f32", "tokenizer": "tokenizer.json",
        "durations": DURS, "max_symbols": 3,
    });
    std::fs::write(dir.join("parakeet.json"), manifest.to_string()).unwrap();
    // Embedding row k: k + 1 in every column.
    write_f32(dir.join("embed.f32"), (0..V * P).map(|i| (i / P + 1) as f32));
    write_f32(
        dir.join("mel.f32"),
        (0..257 * 128).map(|i| if i % 129 == 0 { 1.0 } else { 0.0 }),
    );
    let vocab: serde_json::Map<String, serde_json::Value> = ["<unk>", "▁a", "b", "▁c", "d", "▁e", "f", "▁g"]
        .iter()
        .enumerate()
        .map(|(i, p)| (p.to_string(), serde_json::json!(i)))
        .collect();
    let tok = serde_json::json!({"model": {"type": "BPE", "vocab": vocab},
        "added_tokens": [{"id": 0, "content": "<unk>", "special": true}]});
    std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
    dir
}

/// The scripted joint: token and duration class for absolute frame `t`
/// after `k` emitted tokens (a hash, blank about half the time).
fn script(t: usize, k: usize) -> (usize, usize) {
    let h = (t * 2654435761 + k * 40503 + 17) % 1000003;
    let tok = if h.is_multiple_of(2) { V - 1 } else { (h / 2) % (V - 1) };
    (tok, (h / 16) % 5)
}

/// Fake nets: front, cleaner and blocks pass x through (the last block maps
/// frame i to enc [i + 1, 0, 0, 0]); the decoder step counts emissions in
/// h0[0] and answers [`script`] for each frame of its slice.
#[derive(Default)]
struct Fake {
    ins: Vec<Vec<Vec<f32>>>,
    outs: Vec<Vec<Vec<f32>>>,
    runs: Vec<usize>,
    s: usize,
    nb: usize,
}

impl Fake {
    fn new(m: &Manifest) -> Self {
        let nets = m.nets();
        Self {
            ins: nets
                .iter()
                .map(|n| n.inputs.iter().map(|t| vec![0.0; t.len()]).collect())
                .collect(),
            outs: nets
                .iter()
                .map(|n| n.outputs.iter().map(|t| vec![0.0; t.len()]).collect())
                .collect(),
            runs: vec![0; nets.len()],
            s: enc_len(F),
            nb: m.blocks.len(),
        }
    }
}

impl Nets for Fake {
    fn set(&mut self, net: usize, input: usize, at: usize, x: &[f32]) -> Result<()> {
        self.ins[net][input][at..at + x.len()].copy_from_slice(x);
        Ok(())
    }

    fn run(&mut self, net: usize) -> Result<()> {
        self.runs[net] += 1;
        let dec = 2 + self.nb;
        if net == dec {
            let i = &self.ins[net];
            let k = i[1][0] as usize; // h0[0]: tokens emitted before
            let emb = i[0][0] as usize; // last token + 1 (0 at the start)
            assert_eq!(emb == 0, k == 0, "the embedding follows the state");
            let o = &mut self.outs[net];
            for q in 0..4 {
                o[q].fill(i[q + 1][0]);
            }
            o[0][0] = (k + 1) as f32;
            o[4].fill(-1.0);
            o[5].fill(-1.0);
            for r in 0..W {
                let t = i[5][r * P] as usize;
                // Padding past the window: anything goes, the walk never reads it.
                let (tok, d) = if t == 0 { (0, 0) } else { script(t - 1, k) };
                o[4][r * V + tok] = 1.0;
                o[5][r * 5 + d] = 1.0;
            }
        } else if net == dec - 1 {
            let s = self.s;
            for f in 0..s {
                self.outs[net][0][f * P..(f + 1) * P].copy_from_slice(&[(f + 1) as f32, 0.0, 0.0, 0.0]);
            }
        } else {
            let x = self.ins[net][0].clone();
            let y = &mut self.outs[net][0];
            let k = y.len().min(x.len());
            y[..k].copy_from_slice(&x[..k]);
        }
        Ok(())
    }

    fn get(&mut self, net: usize, output: usize, y: &mut [f32]) -> Result<()> {
        y.copy_from_slice(&self.outs[net][output]);
        Ok(())
    }
}

/// NeMo's greedy TDT over the whole window with the scripted joint.
fn reference(nv: usize, max_symbols: usize) -> (Vec<u32>, Vec<usize>) {
    let (mut t, mut sym, mut ids, mut frames) = (0, 0, Vec::new(), Vec::new());
    while t < nv {
        let (tok, d) = script(t, ids.len());
        let dur = DURS[d];
        if tok == V - 1 {
            t += dur.max(1);
            sym = 0;
            continue;
        }
        ids.push(tok as u32);
        frames.push(t);
        if dur == 0 {
            sym += 1;
            if sym >= max_symbols {
                t += 1;
                sym = 0;
            }
        } else {
            t += dur;
            sym = 0;
        }
    }
    (ids, frames)
}

fn tone(samples: usize) -> Vec<f32> {
    (0..samples).map(|i| 0.3 * (i as f32 * 0.05).sin()).collect()
}

#[test]
fn sliced_walk_matches_whole_window() {
    let dir = tiny_model();
    let m = Manifest::load(&dir.join("parakeet.json")).unwrap();
    let fake = Fake::new(&m);
    let mut asr = ParakeetAsr::new(m, fake).unwrap();
    let s = enc_len(F);
    for nv in [1, 2, 5, 9, s - 1, s] {
        let enc: Vec<f32> = (0..s).flat_map(|f| [(f + 1) as f32, 0.0, 0.0, 0.0]).collect();
        let w = asr.walker.decode(&mut asr.nets, &enc, nv).unwrap();
        assert_eq!((w.ids.clone(), w.frames.clone()), reference(nv, 3), "nv {nv}");
        assert!(
            w.calls >= w.ids.len().max(1),
            "nv {nv}: {} calls for {} tokens",
            w.calls,
            w.ids.len()
        );
        if let Some(&last) = w.frames.last() {
            assert!(w.end > last && w.end <= nv, "nv {nv}: end {} after {last}", w.end);
        }
    }
}

#[test]
fn window_writes_masks_and_decodes() {
    let dir = tiny_model();
    let m = Manifest::load(&dir.join("parakeet.json")).unwrap();
    let mut asr = ParakeetAsr::new(m, Fake::new(&Manifest::load(&dir.join("parakeet.json")).unwrap())).unwrap();
    let s = enc_len(F);
    assert_eq!(asr.window_len(), F * HOP);
    // 1.3 s: 130 mel frames, 17 encoder frames.
    let (w, _) = asr.window(&tone(20800)).unwrap();
    let nv = enc_len(130);
    assert_eq!(nv, 17);
    assert_eq!((w.ids, w.frames), reference(nv, 3));
    let n = &asr.nets;
    assert_eq!(n.ins[0][1].iter().sum::<f32>(), 65.0); // m1
    assert_eq!(n.ins[0][2].iter().sum::<f32>(), 33.0); // m2
    let cm = &n.ins[1][1];
    assert!(cm[..nv * C].iter().all(|&v| v == 1.0) && cm[nv * C..].iter().all(|&v| v == 0.0));
    for b in 2..4 {
        let fm = &n.ins[b][1];
        assert_eq!(fm.iter().sum::<f32>(), nv as f32);
        let km = &n.ins[b][2];
        for r in [0, s - 1] {
            let row = &km[r * HEADS * s..(r + 1) * HEADS * s];
            for h in 0..HEADS {
                assert!(row[h * s..h * s + nv].iter().all(|&v| v == 1.0));
                assert!(row[h * s + nv..(h + 1) * s].iter().all(|&v| v == 0.0));
            }
        }
    }
    // Same length again: the masks are not rewritten (still right), a
    // shorter one rewrites them.
    asr.window(&tone(20800)).unwrap();
    asr.window(&tone(8000)).unwrap();
    assert_eq!(asr.nets.ins[2][1].iter().sum::<f32>(), enc_len(50) as f32);
    assert!(asr.window(&tone(F * HOP + HOP)).is_err());
}

#[test]
fn transcribe_reports_segments() {
    let dir = tiny_model();
    let m = Manifest::load(&dir.join("parakeet.json")).unwrap();
    let mut asr = ParakeetAsr::new(m, Fake::new(&Manifest::load(&dir.join("parakeet.json")).unwrap())).unwrap();
    let pcm = tone(5 * SAMPLE_RATE);
    let mut seen = 0;
    let segs = asr
        .transcribe(&pcm, &AsrOptions::default(), &mut |e| {
            if let AsrEvent::Segment(_) = e {
                seen += 1;
            }
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(segs.len(), seen);
    assert!(segs.len() >= 3, "5 s in 2 s windows: {segs:?}");
    for w in segs.windows(2) {
        assert!(w[0].end <= w[1].start + 1e-6 && w[0].start <= w[0].end);
    }
    assert!(segs.last().unwrap().end <= 5.0);
    let o = AsrOptions {
        translate: true,
        ..Default::default()
    };
    assert!(matches!(
        asr.transcribe(&pcm, &o, &mut |_| ControlFlow::Continue(())),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn manifest_kind_is_checked() {
    let dir = tiny_model();
    let p = dir.join("parakeet.json");
    assert!(is_parakeet_manifest(&p));
    let text = std::fs::read_to_string(&p).unwrap().replace("parakeet-tdt", "cohere");
    let q = dir.join("other.json");
    std::fs::write(&q, text).unwrap();
    assert!(!is_parakeet_manifest(&q));
    assert!(Manifest::load(&q).is_err());
}
