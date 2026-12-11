# Cohere Transcribe 2.0 Nano in halod

Cohere Transcribe 2.0 Nano (CohereLabs, Apache 2.0, 450M parameters: a 24-block FastConformer encoder and
a 4-layer decoder) is not a Hailo GenAI model. It runs as classic HEFs, every layer on the Hailo-10H: 13
encoder nets and one decoder step net, all configured once at load and resident on one VDevice. The host
computes the log-mel features, chains the nets, keeps the decoder's KV cache, picks the tokens and decodes
the text. French and English are the languages it was validated on; the model also knows ar de el es it ja
ko nl pl pt vi zh, and `auto` (no language given) lets it detect the language. `translate` is refused.

## Pipeline (one 10 s window)

| step | where | what |
|---|---|---|
| log-mel | host (`cohere/mel.rs`) | preemphasis, 512-point STFT, 128 slaney mel bands, log, per-band mean/std over the window. numpy's arithmetic (f64): the features match the Python reference to the last float32 bit. |
| front end | chip | subsampling (x8): feats_t [1, 1, 1000, 128] + frame masks -> [1, 125, 768]; the host multiplies by `stream_scale` per channel |
| encoder blocks | chip | 12 nets (6 chains of 3 blocks, then single blocks), each net's output the next one's input, with the frame mask and the per-head key mask |
| tail | chip | the last net is block 23 plus the final RMS norm, the decoder's encoder input `enc_in` = states / `enc_scale`, and the cross keys' mean square per (layer, head, frame), `ms` |
| inv_r | host (`cohere/tail.rs`) | `inv_r = khead / sqrt(ms + eps)`; frames where some value exceeds `fix` (60) are recomputed from `enc_in` on the host (about 3 frames per window, see below) |
| decoder | chip, once per token | step net with the KV cache in its input buffers; starts at position 4 (below); greedy, up to 96 cache slots |
| text | host (`cohere/vocab.rs`) | SentencePiece pieces with byte fallback, special tokens skipped |

Every net keeps the HEF's own uint8/uint16 buffers. The host quantizes inputs and dequantizes outputs itself
with each stream's scale and zero point, in numpy's arithmetic (`clip(rint(x / scale + zp))` in float32), so
the chip sees exactly the bytes the Python reference runner gives it, and inputs that do not change (masks,
a window's encoder states, cache rows already written) are not written again (`hailo/tensor.rs`).

**Attention sink.** The first 4 prompt tokens (`▁ <|startofcontext|> <|startoftranscript|> <|pnc|>`) carry
a huge activation that every later token attends to. The quantised decoder cannot reproduce it, but those
tokens' K/V hardly depend on the audio: the host writes constant K/V (the mean over 64 windows) into cache
slots 0-3 once, and the chip starts at position 4. Without this the quantised decoder loops.

**The inv_r fix.** In about 4 % of frames a few encoder channels are huge; there some heads' cross keys are
tiny and the chip's 16-bit `ms` output keeps only a few levels of them. Those frames' mean squares are
recomputed on the host from `enc_in` (normalise, project with the cross-key weights, mean square per head).
The arithmetic follows numpy's float32 order (pairwise sums, its aarch64 einsum accumulation), so `inv_r`
is bit-identical to the reference's.

**Long audio.** `chunked.rs` cuts audio longer than 10 s at the quietest 200 ms in the second half of each
window (the same cut points as the Python evaluation), skips silent chunks, and re-runs a chunk whose text
loops with a repetition penalty of 1.2. Each chunk is one 10 s window and one segment spanning it (the
model's timestamp head is not ported).

## Model directory

`cohere.json` plus its files (`tools/cohere_model_dir.py` writes it from a cohere-hailo end-to-end bundle):

```
cohere.json        manifest (below)
nets/*.hef         front end, encoder block nets, tail net, decoder step net
stream_scale.f32   [768]          front end output -> first block input
enc_scale.f32      [768]          enc_in = normalised encoder states / enc_scale
ck.f32             [4*8*128][768] the decoder's cross-key weights (for the inv_r fix)
embed.bf16         [16384][1024]  token embeddings (embed_dtype: f32, f16 or bf16)
embed_rms.f32      [16384]        rms of each embedding row (tok_n = tok / rms)
rope.f32           cos [1024][128], then sin
mel.f32            [257][128]     mel filter bank
prefix_k.f32, prefix_v.f32  [4][4][512]  K/V of the 4 constant prompt tokens
tokenizer.json     the model's tokenizer (decoding only)
```

All tables are raw little-endian. The manifest names these files and lists every net (`front`, `blocks` in
order, the last one being the tail, `decoder`) with its inputs and outputs: ONNX name, HEF stream name and
ONNX shape, from the DFC build's stream map. It also holds the prompt ids per language (`prompts`), `eos`,
`tail.khead` (32 per-head key scales) and `tail.fix`, and `prefix.ids`. Dimensions come from the tensor
shapes.

## Configuration

```json
{"id": "cohere-transcribe-2-nano", "kind": "asr", "hef": "cohere-transcribe-2-nano/cohere.json"}
```

`open_asr` sees the `.json` and opens this backend instead of the GenAI Whisper one. Its nets are classic
ones, so halod closes them in-process after `genai_idle_recycle_s` idle, without a restart; that gives the
host RAM back, but its 14 network groups (one per HEF, of the device's 26) stay taken until halod restarts. The HEFs are compiled with
`share_config` (zero-copy): their weights stay in pinned host memory, so the model takes about its HEF size
in host RAM (`host_mb`, default: the model directory's size + 100 MB) and almost no device memory (the
device's reading does not move when it loads). With `HALO_COHERE_DEBUG` set, halod prints each window's
timings and token ids to stderr.

## Measured (Hailo-10H on a Raspberry Pi CM5, HailoRT 5.5)

See the bottom of this file, filled in from the validation run.

## Code

- `crates/halo-hailo/src/cohere/`: manifest and pipeline (`mod.rs`, `CohereAsr<N: Nets>` implements `Asr`),
  `mel.rs`, `tail.rs`, `decode.rs`, `vocab.rs`. Backend-independent; `tests.rs` runs the pipeline on fake nets,
  and checks the log-mel and `inv_r` against the Python reference's outputs with
  `COHERE_GOLDEN=<dir> cargo test -p halo-hailo` (a `golden.json` listing raw float32 files).
- `crates/halo-hailo/cpp/tensor.cc`, `src/hailo/tensor.rs`: multi-input, multi-output nets through the
  InferModel API with the HEF's quantised buffers bound once.
- `crates/halo-hailo/src/hailo/cohere.rs`: `Nets` on the chip, `open_asr` dispatch, host RAM estimate.
- `tools/cohere_model_dir.py`: the model directory from a cohere-hailo bundle.
