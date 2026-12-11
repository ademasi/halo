# halo design

halo is two programs. `halod` runs on the machine that holds a Hailo-10H, owns the chip, loads
models on demand and answers OpenAI-, Anthropic- and flm-transcribe-compatible HTTP APIs plus a
few vision routes of its own, and, when configured, Home Assistant's Wyoming speech-to-text
protocol. `halo` is a console client that can run anywhere on the network: a live dashboard and
one-shot commands. They talk HTTP; nothing else is shared.

This document covers how halod is built and why, and what the Hailo-10H does that shaped it.
[README.md](../README.md) covers installation and usage; [MODELS.md](../crates/halo-hailo/MODELS.md)
lists the GenAI HEFs with their sizes.

Out of scope: TTS, text embeddings, video input to the VLM, the Ollama `/api/chat` API, more
than one accelerator per server.

## 1. Workspace

```
crates/halo-proto    serde types shared by server and client, no I/O
crates/halo-hailo    backend traits, a deterministic fake backend (default) and the HailoRT
                     backend (feature "hailo": a C++ shim in cpp/ over the HailoRT C++ API)
crates/halo-vision   pure-Rust pre/post-processing: letterbox, resize, NMS parsing, SCRFD
                     and YOLOv8 pose decoding, face alignment, top-k, COCO and ImageNet labels
crates/halod         the server (tokio + axum)
crates/halo          the client (tokio + reqwest + ratatui + crossterm)
deploy/halod.service systemd user unit
tests/contract       the official anthropic/openai SDKs, the wyoming library and flm-transcribe
                     against halod --fake
tests/bench          vision throughput and latency under concurrent clients, against a halod
```

Everything builds and every test passes without the `hailo` feature, on any Linux machine, using
the fake backend. Only the Hailo host builds with `--features hailo`.

## 2. Backend contract (`halo-hailo`)

HailoRT objects are blocking and not `Sync`. The model manager gives every loaded model its own
OS thread (a vision net one per lane) and only touches it from there, so the model traits are
`Send` but not `Sync`. These traits are all `halod` sees of the hardware:

```rust
pub trait Device: Send + Sync {            // one per process, shared by every model thread
    fn info(&self) -> DeviceInfo;          // arch ("HAILO10H"), firmware version
    fn temperature_c(&self) -> Option<f32>;
    fn open_asr(&self, hef: &Path) -> Result<Box<dyn Asr>>;
    fn open_llm(&self, hef: &Path) -> Result<Box<dyn Llm>>;
    fn open_vlm(&self, hef: &Path) -> Result<Box<dyn Vlm>>;
    fn open_net(&self, hef: &Path, o: &NetOptions) -> Result<Box<dyn Net>>;  // classic vision, InferModel API
    fn host_mb_estimate(&self, hef: &Path) -> u64;            // RAM peak of a load
    fn lost(&self) -> bool;                // the runtime lost the device for good
    fn memory_mb(&self) -> Option<u64>;    // the accelerator's own memory
}

pub trait Asr: Send {   // 16 kHz mono f32 of any length; segments and progress go to the sink
    fn transcribe(&mut self, pcm16k: &[f32], o: &AsrOptions,
                  sink: &mut dyn FnMut(AsrEvent) -> ControlFlow<()>) -> Result<Vec<Segment>>;
}

pub trait Llm: Send {   // stateless: the context is cleared before every request
    fn generate(&mut self, messages: &[String], tools: &[String], p: &GenParams,
                sink: &mut dyn FnMut(&str) -> ControlFlow<()>) -> Result<GenStats>;
    fn count_tokens(&mut self, messages: &[String], tools: &[String]) -> Result<u32>;
    fn max_context(&self) -> u32;
}

pub trait Vlm: Llm {
    fn frame_shape(&self) -> (u32, u32, u32);   // (h, w, c); callers resize frames to it
    fn generate_vision(&mut self, messages: &[String], tools: &[String], frames: &[Frame],
                       p: &GenParams, sink: &mut dyn FnMut(&str) -> ControlFlow<()>)
                       -> Result<GenStats>;
}

pub trait Net: Send {                       // a vision net, or one lane of it
    fn input_shape(&self) -> (u32, u32, u32);
    fn infer(&mut self, frame: &Frame) -> Result<Vec<Tensor>>;   // dequantized outputs
    fn open_lane(&self) -> Result<Box<dyn Net>>;   // the same loaded net, buffers of its own
    fn device_queue(&self) -> Option<usize>;       // frames the device queues for the net
}
```

Messages are OpenAI-style JSON objects, one string per message. `ControlFlow::Break` from a sink
aborts the generation (or the transcription, at the next chunk boundary).

**HailoRT backend.** One process-wide `VDevice`, created with group id `"SHARED"` and the
scheduler on. The C++ shim (`cpp/genai.cc`, `cpp/net.cc`) exposes a small `extern "C"` API,
turns exceptions into status codes and does nothing clever; chunking, retries, stop sequences,
prompt rendering and token counting live in Rust:

- The model's own Jinja chat template is rendered on the host (minijinja) and tokenized with the
  model, so a prompt that does not fit is refused before it reaches the chip and `max_tokens`
  is clamped to what is left.
- Qwen3-VL's VLM API takes no tools, so the backend writes the tool block into the system
  message the way the model's template does. The model answers with `<tool_call>` JSON, parsed
  by `halod`.
- Image parts become `{"type":"image"}` placeholders, placed before the text of their message
  as in Hailo's VLM example. Frames are scaled to cover the model's frame size and
  center-cropped, not stretched.
- Whisper audio is cut into chunks of at most 6 s (§6).
- Vision nets get every output as FLOAT32, so HailoRT dequantizes the HEF's UINT8 and UINT16
  outputs alike (YOLOv8 pose keypoints are UINT16); NMS outputs come as
  `HAILO_NMS_BY_CLASS`.
- A detect HEF's NMS op (YOLOv8-Post-Process: decode the raw heads, then NMS) runs on the
  10H's own CPU: `configure()` sends the stream settings to `hailort_server`, which builds the
  pipeline there. `NetOptions::nms` sets its score threshold, IoU threshold and boxes per
  class (the `nms_*` keys); unset, the HEF's apply. The classes filter mask is not sent over
  hRPC in 5.4.0, so it is not offered.
- A vision net is one configured InferModel shared by its lanes; each lane has its own DMA
  buffers and bindings and is used by one thread. A lane waits for room in the net's queue and
  submits (`wait_for_async_ready`, `run_async`) under a mutex of the net, then waits for its
  frame without it, so lanes on several threads keep several frames in the chip (§6). Not
  through `ConfiguredInferModel::run`, which keeps the model's own mutex until its frame is
  done. `NetOptions::batch_size` goes to `InferModel::set_batch_size`.

**Fake backend.** Deterministic and fast. ASR returns `"fake segment N"` for every 10 s window
that is not silent; the LLM streams the last message's words reversed (or a `<tool_call>` to the
first tool when tools are given); the VLM has 512×288 frames and answers `"fake image WxH"`; nets
return fixed tensors in the real output layouts and open any number of lanes.
`HALO_FAKE_DELAY_MS` slows every step down.
`halod --fake` serves it, which is what the contract tests and the client tests run against.

## 3. Model manager

The catalog comes from the server config (`$XDG_CONFIG_HOME/halod/config.json`; README lists
every key). Kinds: `asr`, `llm`, `vlm`, `detect`, `pose`, `face`, `embed`, `classify`. The seed
catalog has Whisper Small/Base/Tiny, Qwen3-VL-2B (the default for every chat and image request),
Qwen3-1.7B (by name only), YOLOv8n, YOLOv11s, YOLOv8s-pose, YOLOv8m-pose, SCRFD-10G and ArcFace
MobileFaceNet. The model zoo has no smaller pose net for the 10H. Relative
`hef` paths resolve against `models_dir`, which is also where `pull` downloads.

Model states: `absent` (no file), `downloading`, `unloaded`, `loading`, `ready`, `busy`,
`unloading`, `error`.

- **Load on first use.** Nothing loads at start (unless `pinned`). A request for an unloaded
  model loads it and waits; the client shows a `loading model` row meanwhile. One load runs at
  a time so the RAM guard sees the previous load's cost.
- **Queues.** One FIFO queue per loaded model, at most 32 waiting (then 503). An ASR, LLM or
  VLM takes one request at a time, on one thread. A vision net has `concurrency` lanes (4 by
  default), each a thread with its own device buffers that takes the next request from the
  queue and runs it end to end (letterbox, inference, decoding): while the chip works on one
  lane's frame the others prepare theirs or decode their outputs, and their frames wait in the
  device's queue rather than behind the host. A model is `busy` while any of its lanes runs.
  Requests to different models run concurrently; the Hailo scheduler shares the chip.
- **Aliases.** Any `gpt-*`, `claude-*` or unknown chat model name maps to `default_chat`, or to
  `default_vlm` when the request carries images. `whisper-1` and `whisper-v3` map to
  Whisper-Small.
- **RAM guard.** Before a load, if `MemAvailable − host_mb < min_free_mb`, idle vision nets and
  manifest ASR models are unloaded (least recently used first), then the load is refused with
  503. `host_mb` is the load's peak, not its steady state (§6).
- **Device budget.** HailoRT 5.5 configures at most 26 network groups ("core ops") on a device,
  for every process together (`CONTROL_PROTOCOL__MAX_CONTEXT_SWITCH_APPLICATIONS`); one more
  fails at configure with `HAILO_INVALID_OPERATION`. halod counts each model's network groups in
  its HEFs at start (`Hef::create`, which reads the header, not the weights: 0.1 s for a 3 GB
  LLM), or takes the catalog's `network_groups`: Whisper 2, Qwen3-VL-2B 3, Qwen3-1.7B 2, a
  vision net 1, Cohere Transcribe 14, a Parakeet model 9. Closing a model gives neither its
  network groups nor most of its device memory back: the VDevice keeps every core op it
  configured until it is released (`VDeviceBase::configure` holds them in `m_vdevice_core_ops`,
  and the device's count only grows), and halod holds one VDevice for its whole life. A model
  loaded again with the same HEF and settings reuses its core ops, for free; any other one
  needs new ones (measured: with 25 configured, a YOLO closed in-process left no room for
  another, while it loaded again itself). So a model counts from its first load until the
  restart. Before a load (under the load gate) a model not configured yet must fit beside the
  configured ones within `device_network_groups − network_group_reserve`, and its `device_mb`
  within the device memory a fresh reading shows free, less `device_mem_reserve_mb`. If not,
  and it fits beside the pinned models, and every non-pinned model on the device is idle (no
  request running or queued, none in the last 5 s), halod restarts (§4) and the request gets
  503; otherwise the load is refused with a message naming what holds the device: 503 while
  models in use hold it, 409 when it cannot fit beside the pinned models. A pinned model refused
  that way is left in the `error` state, and halod warns at start when the pinned models cannot
  all fit. `/halo/status` reports `network_groups_used` / `_max` (configured since the start)
  and `mem_free_mb`, and each model's `network_groups` and `device_mb`.
- **Vision nets** unload in-process after `vision_idle_unload_s`, manifest ASR models after
  `genai_idle_recycle_s`, which gives their host RAM back (not their network groups). GenAI
  models never do; see the next section.
- **Device health.** The temperature is read every second off the async threads, and the
  device's memory every tenth time, over the device connection halod holds. After three failed
  reads the device is flagged in the status and loads get 503 until it answers again. When the
  runtime reports the device lost, halod exits with status 1 and systemd starts a new one.
- **Records.** Every request gets a record (model, peer, state, progress, tokens, tok/s, audio
  seconds, real-time factor, error). The last 200 are kept in memory for the dashboard.

## 4. Process recycling

On the 10H, an LLM or VLM opened after another GenAI model was closed **in the same process**
fails, and closing a GenAI model returns almost none of its device memory (§6). So halod never
closes an ASR, LLM or VLM while it runs. To free the chip it restarts:

1. A recycle is requested by `POST /halo/models/{id}/unload` of a loaded GenAI model (answered
   202 with `"restarting": true`), by every loaded GenAI model being idle for
   `genai_idle_recycle_s` (600 s) with nothing running or queued, by a load that only fits on
   the device without the idle GenAI models (§3, device budget), by a failed GenAI load, or by
   a model thread that panicked.
2. From then on new requests get 503 with `Retry-After: 5`; running requests finish.
3. Once nothing runs, halod closes every model and exits with status 75 (`EX_TEMPFAIL`).
4. systemd (`SuccessExitStatus=75`, `RestartForceExitStatus=75`, `Restart=on-failure`) starts a
   fresh halod with nothing loaded. From `halo unload` to a halod answering again took 3.5 s.

The official SDKs retry a 503 after `Retry-After`, so clients mostly see a pause. `halo unload`
waits for the new process and reports how long the restart took.

A `pinned` GenAI model is loaded by every fresh halod, so it is never idle and halod skips the
idle restart altogether: GenAI models loaded on request meanwhile stay loaded too. Unloading a
pinned model restarts halod, which loads it again. After a failed GenAI load the fresh halod
would load a pinned model at once, and on a chip that keeps refusing that means a 3 GB HEF over
the link every ~20 s. So halod counts GenAI loads that failed in a row in
`$XDG_RUNTIME_DIR/halod.failed-loads` and holds the first pinned GenAI load back by 5 s ×
2^(n−1), at most 5 min; a GenAI load that works resets the count.

Start-up is patient: one halod per user (`$XDG_RUNTIME_DIR/halod.lock`), and if the device does
not open (it can refuse for minutes after a halod that wedged it exits), halod retries for about
5 minutes with backoff (5 s doubling to 60 s). Meanwhile a stand-in server answers every request
with 503 and the reason, and `/health` with `"npu_available": false`. Then it exits and systemd
tries again (`StartLimitIntervalSec=0`).

## 5. HTTP API

Auth: `Authorization: Bearer <token>` or `x-api-key: <token>` on every route but `/health`.
OpenAI routes return OpenAI error JSON, Anthropic routes Anthropic error JSON. A prompt that does
not fit the 2048-token context is a 400 whose message gives both numbers. Every 503 carries
`Retry-After: 5`; other 4xx carry `x-should-retry: false` so the SDKs do not retry a 409.

**OpenAI.** `POST /v1/chat/completions` (text and `image_url` parts with `data:` URIs, `stream`,
`stream_options.include_usage`, `max_tokens`/`max_completion_tokens`, `temperature`, `top_p`,
`seed`, `stop`, `tools` → `tool_calls`, `reasoning_effort` → `reasoning_content`).
`GET /v1/models` and `/v1/models/{id}` add `kind`, `state` and `context_length`.
`POST /v1/audio/transcriptions` and `/v1/audio/translations`: multipart `file`, `model`,
`language`, `response_format` (json, text, verbose_json, srt, vtt), `stream`. With `stream=true`
the answer is SSE, one event per segment as it is decoded (with OpenAI's `type`/`delta` fields),
then `data: [DONE]`; keep-alive comments flow while the request waits. Audio is decoded in
process: WAV, FLAC, MP3 and Ogg Vorbis, resampled to 16 kHz mono. Anything else (Opus, AAC) is
refused with 415; clients re-send FLAC or WAV.

**Anthropic.** `POST /v1/messages`: `system` (string or text blocks), `text`, base64 `image`,
`tool_use` and `tool_result` blocks, `max_tokens`, `temperature`, `top_p`, `top_k`,
`stop_sequences`, `tools`, `stream` with the full event sequence, `thinking`.
`POST /v1/messages/count_tokens` counts the tools too.

**Thinking.** A reply that opens with `<think>…</think>` has that block removed. It comes back
only when asked for: Anthropic `thinking` → a `thinking` content block, OpenAI
`reasoning_effort` (anything but `"none"`) → `reasoning_content`. Qwen3-VL-2B-Instruct never
opened a `<think>` block in testing, even when asked to reason step by step.

**Tool calls.** Calls are parsed from `<tool_call>…</tool_call>` and repaired against the
declared tools before they reach the client: the 2B model writes `" arguments"`, `"City"` for
`city`, `get Weather` for `get_weather`, single quotes.

**flm-transcribe.** `GET /health` → `{"status":"ok"}` (with `"npu_available": false` while the
device does not open). A probe without `stream` gets a JSON object, never `null`. A 415 makes
flm-transcribe re-send the file as 16 kHz mono FLAC. `GET /api/ps` lists the loaded language
models in Ollama's shape, the default chat model first.

**Vision** (halo's own). JSON `{"model"?, "image": base64 or data: URI, "threshold"?, "top_k"?}`
or multipart `image`. Inputs are letterboxed to the net; results are in original image pixels.

- `POST /halo/vision/detect` → `{"model","width","height","ms","detections":[{"label",
  "class_id","score","box":[x1,y1,x2,y2]}]}` (COCO labels; HailoRT decodes and runs NMS on the
  10H). `threshold` (default 0.25) filters the boxes. The model's NMS score threshold
  (`nms_score_threshold`, by default the HEF's 0.2) has already dropped everything under it, so
  a lower `threshold` gets that floor.
- `POST /halo/vision/pose` → `{"model","width","height","ms","poses":[{"score","box",
  "keypoints":[[x,y,score]×17]}]}` (COCO keypoints, nose to right ankle). The YOLOv8 pose HEFs
  have no on-chip NMS: halod decodes their nine heads on the host as Hailo's model zoo does
  (DFL boxes, keypoints as `(2·raw − 0.5)·stride` from the cell centre, visibility through a
  sigmoid), then applies NMS at IoU 0.7. Default threshold 0.5.
- `POST /halo/vision/faces` → `{"faces":[{"score","box","landmarks":[[x,y]×5]}]}` (SCRFD).
- `POST /halo/vision/embed` → `{"embedding":[512 floats, L2-normalized]}`. A full image is
  reduced to its largest face, aligned to 112×112.
- `POST /halo/vision/classify` → `{"top":[{"label","class_id","score"}]}` (ImageNet labels; no
  classifier ships in the seed catalog).

`"images": [...]` instead of `image` (multipart: repeated `images` parts) sends up to 16 images
and gets `{"results": [...]}`, what each image alone would have got, in order. Each image is a
request of its own to the model, one more decoding or queued at a time than the net has lanes,
so the lanes take several at once. An image that finds the queue full waits for room (up to
30 s) instead of failing the request and throwing away the others' results. One failing image
fails the request, naming it (`images[3]: …`). `ms` is the time a frame spent in `infer`, the
device queue included.

**Control.** `GET /halo/status` is a snapshot: device (arch, firmware, temperature, host RAM,
Hailo memory as read and as estimated, error), models with state and timings, queues, active and
recent requests, `pid`, `started_at`, `rss_mb` and `restarting`. `GET /halo/events` is SSE:
`status` every second, `model` on state changes, `request` on progress, `log` lines. The client
renders from these only. `POST /halo/models/{id}/load|unload|pull` and `POST
/halo/requests/{id}/abort` act.

**Wyoming** (`halod/src/wyoming/`, off unless the config has a `wyoming` section). A TCP
listener of its own, loopback by default: the protocol has no authentication. Events are a JSON
header line, `data_length` bytes of JSON merged over its `data`, then `payload_length` bytes;
halod writes them as the Python library does (`data` after the header). Each connection is a
task; requests on it are sequential, connections are not (at most 64). PCM is converted to
16 kHz mono f32 chunk by chunk as it arrives (16 kHz mono straight into the buffer, anything else
through the upload decoder's downmix and FFT resampler), so `audio-stop` finds the buffer ready
and submits it as one `Job::Asr`, the same job an upload makes: queue, device budget, request
record, errors. While the job runs the connection only watches for the client hanging up, which
drops the job handle and aborts it; the answer's events go out in one write per decoded window
(`transcript-start` + `transcript-chunk`) and one at the end (`transcript` + `transcript-stop`).
`audio-start` loads the model in the background when it is unloaded, so a cold model loads while
the user speaks.

## 6. Hailo-10H findings

Measured on a Raspberry Pi CM5 (8 GB RAM) with a Hailo-10H on a PCIe Gen2 x1 link,
HailoRT 5.4.0, in 2026-10. They are why halod looks the way it does.

**The runtime runs on the accelerator.** The 10H runs its own Linux (Yocto, kernel 5.15) with
`hailort_server` on it. On a discrete 10H, libhailort's `VDevice` is an hRPC client of that
server (`VDeviceHrpcClient`), and so is every `Device` a tool such as `hailortcli monitor`
opens. The model scheduler and the models' buffers live on the chip; the host streams HEFs and
frames. Each GenAI object opens its own session on a fixed port (LLM 12145, VLM 12147,
Speech2Text 12149), served by one thread on the device. The device log (`hailortcli logs
runtime`, a ring of about ten minutes) prints every generated token at info level.

**One GenAI process per chip.** Two processes using GenAI (Speech2Text, LLM, VLM) at the same
time can freeze the chip, even with the same VDevice group id. Classic vision nets can share the
chip across processes when every process uses the same group id; the default group is exclusive
and a second process then fails with `HAILO_OUT_OF_PHYSICAL_DEVICES` (74). Stop halod before
running anything else that uses GenAI on the chip, test binaries included.

**No second LLM/VLM in a process.** Inside one process, an LLM or VLM opened after another one
was closed fails (`HAILO_COMMUNICATION_CLOSED` while its HEF streams in, or
`HAILO_SHUTDOWN_EVENT_SIGNALED`), even when it is the same model minutes later, and the chip can
stay degraded until the process exits. Closing a GenAI model also gives back almost none of its
device memory (Qwen2.5-1.5B: 70 of 2500 MB). The first GenAI load of a fresh process always
worked. Hence the recycle in §4.

**One LLM/VLM per chip.** `LLM::create` and `VLM::create` first take the device's only KV cache
(`KvCacheFlag` in `hailort_server`, a lock held until the model closes), so a second one fails
with "KV-Cache is already in use by another model", from any process. Speech2Text takes no KV
cache: Whisper coexists with one LLM or VLM. halod answers 409 for a second LLM/VLM instead of
swapping.

**One generation at a time per model.** The API allows one active generator per LLM/VLM, and
the server serializes generations on a mutex. There is no batching and no second context to
decode in parallel; `save_context()`/`load_context()` swap a conversation's KV cache between
generations, not during one. Requests for one model therefore queue.

**Different models share the chip.** Measured through halod with Qwen3-VL-2B, Whisper-Small and
YOLOv8n loaded in one process (80-token answers, a 60 s English clip, 2–3 images per second):

| running together | chat | Whisper-Small | YOLOv8n per image |
|---|---:|---:|---:|
| each alone | 4.66 tok/s | 0.25–0.30 × real time | 33 ms |
| chat + detect | 4.57 tok/s | | 185 ms |
| chat + transcription | 3.88 tok/s | 0.50 × real time | |
| all three | 3.82 tok/s | 0.51 × real time | 274 ms |

A detection that waits for the scheduler costs about one decode step. An image prompt and
detections overlap the same way. Two chats for the one model run back to back: the second's
first token came 0.4 s after the first answer ended.

**No soft reset.** Soft reset is not implemented on the 10H, so a degraded chip cannot be reset
from userspace. Exiting the process is the recovery halod relies on; right after a wedged chip
the device may refuse to open for a while (once, several minutes), hence the patient start-up.

**Speech2Text.**

- The language is detected once per generate call, from the first 10 s window, and is not
  returned. A long buffer in one call is decoded entirely in that language.
- At most 32 tokens are decoded per 10 s window (the decoder is compiled for 64 positions and
  sampled at half). Fast speech silently loses the end of the window. halod therefore cuts the
  audio into chunks of at most 6 s at the quietest 200 ms, one generate call each: 6 s chunks
  gave ~9 % more words than 30 s chunks for ~3 % more time. Silent chunks are skipped.
- There is no temperature fallback and no no-speech check, so a chunk can loop ("par par par
  …"). A looping chunk is re-run with repetition penalty 1.2. Using 1.2 everywhere mangles
  apostrophes (the penalty window is 8 tokens), so it is only applied on the re-run.
- With the language forced to French, Whisper-Small still sometimes renders a phrase in
  English, more often with long chunks.

**LLM/VLM runtime.**

- All Hailo GenAI LLMs and VLMs have a 2048-token context and are ~2B parameters or less. All
  are A8W4 except Qwen3-VL (A16W4).
- The runtime does not check the prompt against the context: a 2200-token prompt is accepted and
  produces garbage. halod counts first and refuses.
- End-of-turn tokens (`<|im_end|>`, `<|endoftext|>`) come back from `read()` as text; the shim
  drops them. After an abort or `max_tokens`, the runtime injects a recovery sequence
  (`<|im_end|>`) into the context; halod sets it to empty since every request starts from a
  cleared context.
- After `abort()`, `generation_status()` still reports `GENERATING`.
- Qwen3-VL-2B frames are 512 wide × 288 high, uint8 RGB; an image costs 144 context tokens
  (16 px patches merged 2×2). Text-only generation with zero frames works, so one model serves
  both. Its defaults sample (temperature 0.7, top_p 0.8, top_k 20).
- Prefill runs at roughly 250 tokens/s: a 2200-token prompt took 8.3 s to the first token.

**Speeds and load times.**

| model | load | first token | decode | halod RSS |
|---|---:|---:|---:|---:|
| Qwen3-VL-2B-Instruct | 13.2–13.3 s | 0.66 s (short prompt) | 4.6–4.7 tok/s | 44 MB with it loaded |
| Qwen3-1.7B-Instruct | 10–15 s | | | |
| Qwen2.5-1.5B-Instruct | 9.0–9.6 s | 0.37 s (34-token prompt) | 7.0–7.2 tok/s | ~160 MB |
| Qwen2-VL-2B-Instruct | 12.9–13.3 s | 0.70 s (one 336×336 image) | 6.3 tok/s | ~170 MB |
| Whisper-Small | 3.0–3.4 s | | 0.39–0.47 × real time | ~240 MB |
| Whisper-Base, Whisper-Tiny | 1–2 s | | | |
| YOLO, SCRFD, ArcFace | < 0.5 s | | | |
| YOLOv8s-pose, YOLOv8m-pose | 0.7–0.8 s | | | |

Whisper real-time factors on 5 minutes of French speech with 6 s chunks: Tiny 0.16, Base 0.14,
Small 0.42. On a 1 h recording Whisper-Small ran at 0.46 × real time with the chip at 78–81 °C.
For French, Small is readable, Base drops content and Tiny is garbled.

Vision nets, frames per second with `hailortcli run2` on the same Gen2 x1 link: ArcFace
MobileFaceNet ~2990, ResNet-v1-18 ~1700, SCRFD-10G ~253, YOLOv8n ~228, YOLOv8s-pose ~149,
YOLOv11s ~141. Several nets share the chip round-robin: two nets together run at ~70 % of their
solo speed each, with a higher total. Through halod, one pose request (an 810×1080 photo) spends
34–37 ms on the device with YOLOv8s-pose and 38–41 ms with YOLOv8m-pose.

**One frame at a time leaves the chip idle.** Until 2026-10-24 halod ran a vision net's requests
one at a time on one thread, through the blocking `ConfiguredInferModel::run`. Through halod
with YOLOv11s and a 640×360 JPEG, client on the LAN: 27 ms per request with one client, 21.9 ms
of it in `run`, 35.6 frames/s; 43.9 and 44.3 frames/s with 6 and 12 clients, which is 1/22 ms.
Meanwhile `hailortcli monitor` showed the NNC ~17 % busy, and halod used ~7 ms of host CPU per
frame (base64, JPEG decoding, letterbox, HTTP), well under one core. `run2`, which keeps the
net's queue full, does ~139 frames/s with the same HEF and a real frame. Lanes calling `run`
from several threads did not help (without HTTP: 44.5 frames/s with 2 lanes, 44.9 with 4):
in HailoRT 5.4.0 `ConfiguredInferModelBase::run` takes the model's `m_run_mutex` in a
`unique_lock` that lives until it returns, so it waits for its frame holding the mutex and the
lanes take turns. A lane that submits with `wait_for_async_ready` + `run_async` under halod's
own mutex and waits for the job without it (§2) gives 79.5 frames/s with 2 lanes and 126.5 with
4. Through halod: 134 frames/s with 6 clients and 122 with 12, from 46; one client still gets
27 ms per request.

The YOLO HEFs are multi-context (`hailortcli parse-hef`: YOLOv11s and YOLOv8m-pose 4 contexts,
YOLOv8n 3; SCRFD-10G is single-context). With the default batch size HailoRT runs a
multi-context net at batch 1, every frame through every context. With `set_batch_size(n)` the
scheduler batches the frames waiting, up to n, per context (dynamic batches: fewer when fewer
wait); that is the `batch_size` key. With frames queued, batches pay: `run2` does 188 frames/s
with YOLOv11s at batch 2, 213 at 4 and 214 at 8 (139 at 1). Through halod at 12 clients,
`batch_size` 4 gives 130 frames/s with 4 lanes and 177–181 with `concurrency` 8, which keeps
more frames waiting; one client then spends ~1 ms more per frame in `infer`.

**Where a detection's 21 ms go.** `hailortcli run2 --measure-latency --measure-overall-latency`
sends one frame at a time and reports the NN core's time and the whole round trip (random
input):

| net | input | output | NN core | round trip |
|---|---|---|---:|---:|
| ArcFace MobileFaceNet | 112×112×3 | 512 B | 1.07 ms | 2.0–2.2 ms |
| SCRFD-10G | 640×640×3 | 9 raw heads, no post-process | 7.4–7.6 ms | 18.7–19.0 ms |
| YOLOv8s-pose | 640×640×3 | 9 raw heads, no post-process | 6.4 ms | 21.6–21.9 ms |
| YOLOv8n | 640×640×3 | NMS op, 160 KB | 2.45 ms | 16.5–16.7 ms |
| YOLOv11s | 640×640×3 | NMS op, 160 KB | 6.86 ms | 20.9–21.4 ms |

Every 640×640 net spends 11–15.5 ms outside the NN core, a 112×112 one 1 ms: moving the 1.2 MB
frame in (PCIe Gen2 x1, then `hailort_server`, whose dispatcher reads a request's input before
it runs it) dominates, and it pipelines with other frames. The YOLO NMS op adds at most ~3 ms
(YOLOs against SCRFD) on the 10H's CPU, and almost none of it depends on the image: random,
gray and real frames all take 20.9–21.4 ms with YOLOv11s. Through halod (one lane, median time
in `infer`, YOLOv11s):

| NMS setting | `bus.jpg` | blank frame |
|---|---:|---:|
| the HEF's: score 0.2, 100 boxes per class | 21.6 ms | 21.4 ms |
| score 0.3, 0.4 or 0.5 | 21.5–21.7 ms | 21.2–21.4 ms |
| 20 or 10 boxes per class | 21.2 ms | 20.8–20.9 ms |
| score 0.95, 1 box per class | 21.0 ms | 20.9 ms |

The blank frame is uniform gray, with nothing to find. The score threshold changes nothing
measurable; fewer boxes per class shrink the output (160 KB to 16–32 KB) and save ~0.4 ms,
which did not show in frames/s over HTTP. In HailoRT's source the per-class cap applies after
NMS and only sizes the output, the classes filter mask also only filters the output, and
`HAILO_NMS_BY_SCORE` does the same work in another layout. A HEF compiled without the NMS op
would send its raw heads instead, 1.2 MB of UINT8 per frame (4.8 MB as FLOAT32), as much as the
input, to save at most those ~3 ms: YOLOv8s-pose, which has no NMS op, takes as long per frame
as YOLOv11s.

**Memory.** Weights live in the 10H's own 8 GB, so the host side stays small: halod idles at ~20
MB and at ~45–65 MB with models loaded. Loading peaks higher. LLM/VLM HEFs are streamed to the
chip in 64 MB pieces (one process loading Whisper-Small, Qwen2.5-1.5B and Qwen2-VL-2B peaked at
432 MB); Whisper and vision HEFs are read whole (Whisper-Small peaked at 425 MB). The default
`host_mb` is therefore 400 MB for HEFs over 1 GB and the HEF size + 100 MB otherwise. Device
memory per model, from `hailortcli monitor`, is about the HEF size × 1.1 + 30 MB (Whisper-Small
439 MB, Qwen2.5-1.5B 2496 MB, Qwen2-VL-2B 3326 MB); that is the `mem_used_est_mb` the status
reports next to the device's reading. The monitor and halod's reading report the device's own
Linux (total − available, 7221 MB total): about 1.5 GB in use with nothing loaded, then
Qwen3-VL-2B +3460 MB, Whisper-Small +435 MB and YOLOv8n +152 MB (129 MB of it come back when the
net unloads), 5.6 GB with all three. A halod exiting gives the GenAI memory back (5.5 → 1.65
GB).

**Thermals.** With no heatsink, three vision nets at full load took the chip from 63 °C to
~87 °C in five minutes with no throttling: throughput stayed flat. A resident model that does
nothing costs no measurable heat: idle with Qwen3-VL-2B loaded the chip cooled to ~60 °C as it
did with nothing loaded (NNC 0 %), and halod went from 18 to 44 MB RSS.

**Practicalities.**

- With HailoRT 5.x the device node is `/dev/h1x-0`, created `root:root 0600` unless a udev rule
  says otherwise; a rule making it `root:video 0660` plus membership in `video` is enough.
- A systemd user manager started before the user joined `video` does not have the group, and
  halod then fails with `EACCES`. Installing the binary setgid video (`install -m 2750 -g
  video`) fixes that without restarting the user manager (with `NoNewPrivileges=no` for the
  unit, since the setgid bit is ignored under `NoNewPrivileges=yes`).
- `hailortcli run` does not support the 10H; use `hailortcli run2`.
- Every `Device` a process opens is a session on the chip. `hailortcli monitor` has no one-shot
  mode, and stopping it with SIGTERM (as `timeout` does by default) leaves its session's memory
  on the device: about 3 MB per run, measured while kernel CMA allocations on the device were
  failing, which they did with Qwen3-VL-2B loaded and for a while after. Polled every 30 s that
  is ~6 MB a minute, and it stayed taken after halod exited too. SIGINT ends the monitor cleanly
  and costs nothing (`timeout -s INT 5
  hailortcli monitor`); `fw-control identify` costs nothing either. halod reads memory and
  temperature over the device connection it holds, so its status adds no sessions.
- `hailortcli measure-power` fails on the 10H (`HAILO_OPEN_FILE_FAILURE`).
- The GenAI HEFs at `https://dev-public.hailo.ai/v5.4.0/blob/<file>` answer GET only; HEAD
  returns 404. A ranged GET (`Range: bytes=0-0`) gives the size in `Content-Range`.

## 7. Client

`halo` without arguments opens the dashboard: a header (server, host RAM, halod RSS, estimated
Hailo memory, temperature, active and queued requests), the model list, one progress row per
live request, the newest log lines, a status line and key hints. It renders only from
`/halo/events` and reconnects every 0.5 s while halod restarts. `Enter` opens the details of a
model or request, which are built from memory and never cost a request.

The config's `server` may list several URLs of one halod (LAN, then VPN). At start the client
probes `/health` on them, staggered by 100 ms so a fast first URL costs no request on the others,
and takes the first in priority order that answers, waiting at most 300 ms for a preferred one
before a later answer wins (`servers.rs`). The choice lives in an `Arc` shared by every clone of
the `Client`, so when a connection is refused, one re-probe moves the dashboard's event stream,
its actions and the polls together. A request that could not connect is rebuilt for the new URL
from its path and sent again; a streamed upload cannot be, so only the requests after it move.

One-shot commands: `chat`, `see`, `transcribe`, `detect`, `pose`, `models`, `pull`, `load`,
`unload`.
`transcribe` converts each input locally with ffmpeg to 16 kHz mono WAV, uploads it, streams the
segments, writes `<stem>.txt` and `<stem>.srt` next to the input and never overwrites without
`--force`. An interrupted file keeps its partial transcript under
`$XDG_STATE_HOME/halo/partial/`, and the next run resumes where it stopped.

The look follows the rules summarized in the README: the terminal's own palette, one meaning
per color, no borders or emoji, progress rows packed left, a synchronized update per frame, and
render tests at 60×20, 80×24 and 120×40.

## 8. Tests

- `cargo test --workspace`: unit tests, HTTP tests through axum, client tests against a mock
  server and end to end against `halod --fake`, dashboard render tests.
- `tests/contract/run.sh`: the official `anthropic` and `openai` Python SDKs, the `wyoming`
  library driven the way Home Assistant's integration drives it (`WYOMING_VERSION` pins it), and
  flm-transcribe when `FLM_TRANSCRIBE_DIR` is set, against `halod --fake` on a random port.
- `tests/contract/real_chip.py`: the SDKs against a real halod, checking shapes and printing
  timings.
- Device tests behind `HALO_DEVICE=1` and `#[ignore]`: GenAI (`halo-hailo/tests/genai_device.rs`)
  and vision (`halo-vision/tests/device.rs`). Run one GenAI test per process, with halod
  stopped.
