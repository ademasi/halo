# Cohere Transcribe 2.0 Nano in halod (proposal, branch `cohere-asr`)

Status: host side written and tested on the laptop; the device side compiles against the HailoRT 5.5.0
headers but has never run, because the HEFs do not exist yet (the Hailo-10H Dataflow Compiler is
needed to build them). Nothing here is deployed.

## What runs where

Cohere Transcribe 2.0 Nano (CohereLabs, Apache 2.0, 450M parameters: a 24-block FastConformer encoder
and a 4-layer decoder) is not a Hailo GenAI model. cohere-hailo exports it as classic nets and compiles
each to a HEF with the DFC:

| | chip | host (CM5) |
|---|---|---|
| per chunk | encoder (one fixed window: 10 s or 35 s) | log-mel features (`cohere/mel.rs`), padding masks |
| per token | decoder step: 4 layers, self-attention over the cache, cross-attention over the encoder output, LM head | embedding lookup (f16 table), KV-cache bookkeeping, argmax, repetition penalty |
| per chunk | | token ids to text (`cohere/vocab.rs`) |

The decoder is the "step" design (a2 in cohere-hailo): the self-attention KV cache lives on the host
and is sent with each step; the chip recomputes the cross-attention K/V from the encoder output at
every step. That sends about 1.4 MB per step at 8 bits (35 s window, 256-token cache), against 4.5 MB
for sending precomputed cross K/V (a1). The cache-less window decoder (b) sends 0.6 MB but costs
19 GMAC per token instead of 2.8. Which design is fastest on the chip has not been measured yet;
`CohereNets::step` is the only place that changes if another one wins.

## Model directory

`cohere.json` plus its files, written by cohere-hailo `scripts/10_halod_bundle.py`
(`out/halod/cohere-transcribe-nano/`):

```
cohere.json        manifest: windows, dimensions, prompt ids per language, mask value
encoder_w10s.hef   encoder, 10 s window (1000 mel frames -> 125)
dec_step_w10s_L96.hef
encoder_w35s.hef   encoder, 35 s window (3500 mel frames -> 438)
dec_step_w35s_L256.hef
embed.f16          token embeddings [16384][1024]
rope.f32           decoder RoPE cos [1024][128] then sin
mel.f32            mel filter bank [257][128]
tokenizer.json     the model's tokenizer (decoding only)
test/              golden vectors for `cargo test` (optional)
```

Each window entry lists its HEFs' inputs and outputs by ONNX name and shape with the HEF stream that
carries each one (from the DFC build's `info.json`); `hailo/tensor.rs` converts between the ONNX
layouts and the stream layouts.

A chunk goes to the shortest window that holds it, so a 3 s voice command runs the 10 s encoder
(3.5 times cheaper than the 35 s one) and long audio is cut at pauses into chunks of up to 35 s
(`chunked.rs`, Whisper's chunker made generic). Each chunk becomes one segment spanning the chunk:
no word timestamps (the model's timestamp head is not ported).

## Configuration

```json
{"id": "cohere-transcribe-nano", "kind": "asr", "hef": "cohere-transcribe-nano/cohere.json"}
```

`open_asr` sees the `.json` and opens the Cohere backend instead of the GenAI Whisper one. Languages:
ar de el en es fr it ja ko nl pl pt vi zh, or none for automatic detection; `translate` is refused
(`Unsupported`).

## Code

- `crates/halo-hailo/src/chunked.rs`: was `hailo/whisper.rs`; the chunk length is now a parameter, and
  the module is built without the `hailo` feature so the Cohere logic can be tested anywhere.
- `crates/halo-hailo/src/cohere/`: manifest, `CohereAsr<N: CohereNets>` (implements `Asr`), mel
  frontend, greedy step decoding, vocabulary. Backend-independent; tests run with the fake nets in
  `cohere/tests.rs`, and against the golden vectors with `COHERE_BUNDLE=<dir> cargo test -p halo-hailo`.
- `crates/halo-hailo/cpp/tensor.cc` and `src/hailo/tensor.rs`: multi-input, multi-output nets with
  float32 user buffers through the InferModel API (the vision shim takes one RGB input).
- `crates/halo-hailo/src/hailo/cohere.rs`: `CohereNets` on the chip, `open_asr` dispatch, host RAM
  estimate from the manifest's files.

## Before it can ship

1. HEFs: DFC parse, quantize (16-bit where cohere-hailo's fake-quant study and the DFC's own
   analysis say so) and compile; then on the chip, check transcripts against fp32 per language.
2. Measure the three decoder designs on the chip (ms per step, PCIe) and keep the fastest.
3. Run `cargo test --features hailo` on the Hailo host; add a device test like `tests/genai_device.rs`.
4. Chip memory: two encoders (345M parameters each, the same weights compiled twice) and two
   decoders (78M) loaded together, about 0.85 GB at 8 bits; drop the 10 s window if loading time or
   memory matters more than short-clip latency.
