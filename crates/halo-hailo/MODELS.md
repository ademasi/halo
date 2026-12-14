# GenAI models for the Hailo-10H (HailoRT 5.5.0; files and sizes first measured on 5.4.0)

From `hailo-ai/hailo_model_zoo_genai` `docs/MODELS.rst`. Every file is at
`https://dev-public.hailo.ai/v5.5.0/blob/<file>`. Use GET; HEAD returns 404.
A ranged GET (`Range: bytes=0-0`) returns the total size in `Content-Range`.
Sizes below come from that header, checked in 2026-10; downloaded files
matched them byte for byte.

All LLM and VLM models are A8W4 (Qwen3-VL is A16W4) with a 2048-token context.

The seed catalog (`halod/src/config.rs`) has `qwen3-vl-2b` as the one default language
model, `qwen3-1.7b` as an option and the three Whisper models; the other rows are for
reference and can be added to the config's `models`.

| id | kind | file | bytes | in the seed catalog |
|---|---|---|---:|---|
| whisper-tiny | asr | `Whisper-Tiny.hef` | 75 307 346 | yes |
| whisper-base | asr | `Whisper-Base.hef` | 130 206 034 | yes |
| whisper-small | asr | `Whisper-Small.hef` | 405 920 082 | yes |
| qwen3-vl-2b | vlm | `Qwen3-VL-2B-Instruct.hef` | 3 185 773 502 | yes |
| qwen3-1.7b | llm | `Qwen3-1.7B-Instruct.hef` | 2 880 748 478 | yes |
| llama3.2-1b | llm | `Llama3.2-1B-Instruct.hef` | 1 402 376 894 | |
| qwen2.5-1.5b | llm | `Qwen2.5-1.5B-Instruct.hef` | 2 464 582 493 | |
| qwen2.5-coder-1.5b | llm | `Qwen2.5-Coder-1.5B-Instruct.hef` | 1 673 567 535 | |
| qwen2-1.5b | llm | `Qwen2-1.5B-Instruct.hef` | 1 702 481 199 | |
| qwen2-1.5b-function-calling | llm | `Qwen2-1.5B-Instruct-Function-Calling-v1.hef` | 3 401 357 978 | |
| deepseek-r1-1.5b | llm | `DeepSeek-R1-Distill-Qwen-1.5B.hef` | 2 287 685 327 | |
| qwen2-vl-2b | vlm | `Qwen2-VL-2B-Instruct.hef` | 3 255 444 179 | |

## Measured on a CM5 + Hailo-10H (2026-10, Gen2 x1 link, halo genai backend)

| model | load | first token | decode | host RSS |
|---|---:|---:|---:|---:|
| Qwen3-VL-2B-Instruct | 13.2–13.3 s | 0.66 s (short prompt) | 4.6–4.7 tok/s | halod 44 MB with it loaded |
| Qwen2.5-1.5B-Instruct | 9.0–9.6 s | 0.37 s (34-token prompt) | 7.0–7.2 tok/s | ~160 MB |
| Qwen2-VL-2B-Instruct | 12.9–13.3 s | 0.70 s (one 336×336 image) | 6.3 tok/s | ~170 MB |
| Whisper-Small | 3.0–3.4 s | | 0.39–0.47 × real time | ~240 MB |

Qwen3-VL-2B (A16W4): frames are 512 wide × 288 high, uint8 RGB; an image costs 144
context tokens (16 px patches merged 2×2: 16 × 9), measured from the runtime's context count.
Text-only generation with zero frames works. Its defaults sample (temperature 0.7, top_p 0.8,
top_k 20). The Instruct model never opened a `<think>` block, even when asked to think step by
step. Its chat template is Hugging Face's (tools in the system prompt, `tool` role,
`tool_calls`), but the VLM API has no tools argument, so the backend writes the tool block into
the system message itself; the model then answers with `<tool_call>` JSON, often sloppy.

Prefill runs at roughly 250 tokens/s: a 2200-token prompt took 8.3 s to the
first token. Weights live in the 10H's own memory, so host RSS stays small
even for the 3 GB HEFs.

The RSS column is the steady state. Loading peaks higher: LLM/VLM HEFs are
streamed to the chip in 64 MB pieces (one halod loading Whisper-Small,
Qwen2.5-1.5B and Qwen2-VL-2B peaked at 432 MB), while Whisper HEFs are read
whole (Whisper-Small peaked at 425 MB). `HailoDevice::host_mb_estimate`
returns these peaks: 400 MB for HEFs over 1 GB, HEF size + 100 MB otherwise.

## Runtime facts the backend relies on

- **LLM defaults:** Qwen2.5 samples at temperature 0.7, top_p 0.8, top_k 20,
  frequency penalty 1.1, with max 1024 tokens. Qwen2-VL is greedy: temperature
  0.01, top_k 1, `do_sample` off.
- **End-of-turn tokens:** `<|im_end|>` and `<|endoftext|>` come back from
  `read()` as text. The shim drops them.
- **Recovery sequence:** after an abort or when max_tokens is reached, the
  runtime injects `<|im_end|>` (the default recovery sequence). That token is
  also read as text and fills the context. halo sets the sequence to "" because
  every request starts from a cleared context.
- **No context check:** the runtime does not check the prompt against the
  context. A 2200-token prompt is accepted and produces garbage. halo renders
  the model's own chat template on the host (minijinja), tokenizes it with the
  model, refuses prompts that don't fit, and clamps max_tokens to what is left.
- **Image cost:** a Qwen2-VL frame is 336×336×3 uint8 NHWC and costs 144
  context tokens: 14-px patches merged 2×2. Qwen3-VL's 512×288 frame also
  costs 144 (16 px patches). The backend starts from the 14 px rule and then
  uses what the runtime counted for the last image prompt.
- **One GenAI model after another fails in one process:** an LLM/VLM opened
  after another was closed fails (HAILO_COMMUNICATION_CLOSED while streaming
  the HEF, or HAILO_SHUTDOWN_EVENT_SIGNALED), and closing one returns almost
  none of its device memory. halod therefore never closes them while it runs
  and restarts instead (see `halod/src/manager/recycle.rs`).
- **Templates:** the Qwen2.5 template only takes string content, so text parts
  are joined. The Qwen2-VL template takes `{"type":"image"}` parts, one per
  frame.
- **Device API:** a shared VDevice (group `SHARED`) answers `identify`
  (HAILO10H, fw 5.4.0) and `get_chip_temperature`.

## Test audio

The Whisper device tests take any speech as raw f32le, 16 kHz mono
(`HALO_TEST_AUDIO`, at least 30 s). George W. Bush's Columbia address is a US
government work in the public domain and fits; its 20–50 s span makes a good
30 s excerpt:

```sh
url=https://upload.wikimedia.org/wikipedia/commons/1/1f/George_W_Bush_Columbia_FINAL.ogg
ffmpeg -i "$url" -ss 20 -t 30 -ac 1 -ar 16000 -f f32le speech_en_30s.f32
ffmpeg -i "$url" -ac 1 -ar 16000 -f f32le speech_en_full.f32    # 3:18, for HALO_TEST_AUDIO_LONG
```
