# Parakeet TDT (Fluid Speech Pro) in halod

Fluid Speech Pro (FluidVoice-Labs, CC-BY-4.0) is a fine-tune of NVIDIA's parakeet-tdt-0.6b-v3: a 24-block
FastConformer encoder (d 1024, 8x subsampling, 128 mel bands) with a FrameCleaner after the subsampling, and a
TDT decoder (2-layer LSTM 640, joint network with a token head of 8193 and a duration head of 5). It runs as
classic HEFs, every net on the Hailo-10H, all configured once at load. The model detects the language itself
(25 European languages; validated on English and French): the `language` parameter is ignored, `translate` is
refused.

## Pipeline (one 10 s window)

| step | where | what |
|---|---|---|
| log-mel | host (`cohere/mel.rs`) | the same front end as Cohere (preemphasis, 512-point STFT, 128 slaney bands from the model's filter bank, log, per-band mean/std over the window) |
| front end | chip | subsampling: feats_t [1, 1, 1000, 128] + frame masks m1, m2 -> [1, 125, 1024] |
| cleaner | chip | the FrameCleaner, masked to the valid frames |
| encoder | chip | 6 nets of 4 blocks each, each net's output the next one's input, with the frame mask and the per-head key mask; the last one ends in the joint's encoder projection, `enc` [1, 125, 640] |
| decoder | chip, once per emitted token | one TDT step over a 16-frame slice of `enc`: LSTM state in / out, token and duration logits for the 16 frames; the host takes the argmax at the current frame (`parakeet/mod.rs`, `Walker`) and moves the slice when the frame leaves it |
| text | host | SentencePiece pieces from `tokenizer.json` |

Inputs that do not change within a window (masks, `enc`) are written once. Greedy TDT as NeMo: a blank with
duration 0 advances one frame, at most `max_symbols` tokens per frame.

**Long audio.** As Cohere (`chunked.rs`): windows of at most 10 s cut at the latest pause within 6 dB of the
quietest 200 ms in the second half of the window, chunks below -75 dBFS skipped. One segment per window, from the
first token's frame to the frame after the last one (80 ms frames).

## Model directory

```
parakeet.json    manifest: kind "parakeet-tdt", nets (front, cleaner, blocks in order, decoder) with their
                 inputs / outputs (ONNX name, HEF stream name, shape), durations, max_symbols, file names
nets/*.hef       front.hef, cleaner.hef, enc00..enc05.hef, decoder.hef
embed.f32        [8193][640]  decoder token embeddings (the step net takes the embedding row)
mel.f32          [257][128]   mel filter bank
tokenizer.json   the model's tokenizer (decoding only)
```

`open_asr` sees a `.json` manifest whose `kind` is `parakeet-tdt` and opens this backend (any other manifest is
Cohere's). The DFC build and `scripts/20_model_dir.py` that writes the directory live in the model's own
conversion repository. A ready directory is published at
<https://huggingface.co/ademasi/fluid-speech-pro-hailo10h>: its encoder is 3 nets of 8 blocks
(`enc00..enc02`), so it takes 6 network groups; halod reads the nets from the manifest either way.

## Configuration

```json
{"id": "fluid-speech-pro", "kind": "asr", "hef": "fluid-speech-pro/parakeet.json", "device_mb": 1615}
```

The device holds at most 26 network groups (HailoRT's context-switch table, shared by every process): this
model uses 9, Cohere 14, Qwen3-VL-2B 3; halod counts them in the HEFs, and a load that would go over gets a
restart that makes room, or a refusal. Unloading the model does not give them back before the restart. With this
model and Cohere pinned, the device's reading with only those two loaded varied from 2.7 to 3.8 GB between
restarts (2026-12-11), so Qwen3-VL-2B (~4 GB once it has answered) fits beside them only some of the time;
halod refuses it with 503 when the reading leaves less than its `device_mb`. `device_mb` is what the device budget reserves for the load (default: the nets' HEF sizes
× 1.1 + 30, ~1270 MB here, short of the 1615 measured). With `HALO_PARAKEET_DEBUG` set, halod prints each window's timings and token ids to stderr.

## Measured (Hailo-10H on a Raspberry Pi CM5, HailoRT 5.5, 400 clips)

- WER en 9.62 / fr 6.23 % (FLEURS en 7.10, fr 6.47, SLURP 18.11, Speech-MASSIVE fr 5.36); fp32 with the same
  chunking: 9.69 / 5.80.
- Tokens identical to the Python reference runner on the same nets: 492 / 492 windows.
- Per 3 s command: 749 ms median (encoder 599, decoder 138, mel 7); per 10 s window ~1.0 s (decoder ~350).
- Device memory +1.6 GB, host RAM ~+180 MB, load 8-10 s.

## Code

- `crates/halo-hailo/src/parakeet/`: manifest, `ParakeetAsr<N: Nets>` (implements `Asr`), the sliced TDT walk;
  `tests.rs` runs it on fake nets (the sliced walk equals a whole-window greedy TDT, mask layout, segments).
- `crates/halo-hailo/src/hailo/parakeet.rs`: `Nets` on the chip, `open_asr`, host RAM estimate.
