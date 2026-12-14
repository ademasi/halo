# halo

An inference server for the Hailo-10H M.2 AI accelerator, and a console client for it.

- **`halod`** (Rust) runs on the machine that holds the Hailo-10H. It owns the chip, loads models
  on demand and speaks the OpenAI and Anthropic APIs (chat, tools, images, transcription), the
  transcription protocol of [flm-transcribe](#api), the [Wyoming](#home-assistant-wyoming)
  speech-to-text protocol of Home Assistant's Assist, and a few vision routes of its own (object
  detection, body pose, faces, face embeddings, classification).
- **`halo`** runs anywhere on the network: a live dashboard (models, running requests, logs) and
  one-shot commands (`chat`, `see`, `transcribe`, `detect`, `pose`, model control).

Most models are Hailo's precompiled HEFs: Qwen3-VL-2B answers every chat and image request, Whisper
transcribes, and YOLO (objects and body pose), SCRFD and ArcFace serve the vision routes. Two more
speech-to-text models run as classic nets compiled for the 10H, every layer on the chip:
Parakeet TDT ([Fluid Speech Pro](https://huggingface.co/ademasi/fluid-speech-pro-hailo10h), 25
European languages, model directory published on Hugging Face) and Cohere Transcribe 2.0 Nano
(you compile it yourself). Existing OpenAI or Anthropic clients work by pointing their base URL at
halod.

Design, internals and what we learned about the Hailo-10H: [docs/design.md](docs/design.md).
GenAI model files and sizes: [crates/halo-hailo/MODELS.md](crates/halo-hailo/MODELS.md).
The two compiled ASR backends: [docs/parakeet-tdt.md](docs/parakeet-tdt.md),
[docs/cohere-transcribe.md](docs/cohere-transcribe.md).

## Requirements

Server (the Hailo host):

- Linux with a Hailo-10H and its PCIe driver (`hailo1x_pci`) and firmware, version 5.5.0.
- HailoRT 5.5.0 userspace: `libhailort` and its headers **including the GenAI C++ API**
  (`hailo/genai/llm/llm.hpp`, `vlm/vlm.hpp`, `speech2text/speech2text.hpp`).
- Read/write access to the device node (`/dev/h1x-0`), see [Install](#install).
- A C++17 compiler.
- A few hundred MB of free host RAM: model weights live on the 10H's own memory.

Both programs: Rust 1.97 or newer (edition 2024; `rust-version` in `Cargo.toml`).

Client: ffmpeg, for `halo transcribe` (it converts inputs to 16 kHz mono WAV before upload).

halo has been run on a Raspberry Pi CM5 (aarch64, 8 GB) with the Hailo-10H on a PCIe Gen2 x1
link. Nothing in it is specific to the Pi.

## Build

```sh
# On the Hailo host: the server with the real backend.
cargo build --release -p halod --features hailo
# HailoRT outside /usr? HAILORT_INCLUDE=<dir with hailo/> HAILORT_LIB=<dir with libhailort.so>

# Anywhere: the client.
cargo build --release -p halo        # or: cargo install --path crates/halo
```

Without `--features hailo`, halod builds everywhere but only runs with `--fake` (a deterministic
stand-in for the chip, used by the tests).

## Install

Server, as a systemd user unit on the Hailo host:

```sh
install -D -m 2750 -g video target/release/halod ~/.local/bin/halod      # setgid video
install -D -m 644 deploy/halod.service ~/.config/systemd/user/halod.service
install -D -m 600 config.example.json ~/.config/halod/config.json        # set token, models_dir
loginctl enable-linger "$USER"                                           # run without a login
systemctl --user daemon-reload && systemctl --user enable --now halod
journalctl --user -u halod -f
```

Device access: the node must be readable and writable by your user, e.g. with a udev rule
`KERNEL=="h1x-*", GROUP="video", MODE="0660"` and `usermod -aG video "$USER"`. A systemd user
manager that was already running when you joined `video` does not have the group, and halod
then fails with `EACCES`. Either restart it (reboot, or restart `user@<uid>.service` as root),
or rely on the setgid install above; the kernel ignores the setgid bit under the unit's
`NoNewPrivileges=yes`, so that route also needs a drop-in:

```sh
systemctl --user edit halod      # [Service]
                                 # NoNewPrivileges=no
```

The unit restarts halod when it exits with 75 (how halod frees the chip, see [Limits](#limits))
or fails, never gives up, and caps its memory (`MemoryMax=2560M`, adjust to the host).

Client:

```sh
cargo install --path crates/halo
mkdir -p ~/.config/halo
printf '{"server": "http://<hailo-host>:8840", "token": "<token>"}\n' > ~/.config/halo/config.json
chmod 600 ~/.config/halo/config.json
```

## Configuration

### Server: `$XDG_CONFIG_HOME/halod/config.json`

`--config <file>` or `HALOD_CONFIG` selects another file. Unknown keys are ignored; missing keys
take the defaults below. `config.example.json` is the full default catalog.

| key | default | meaning |
|---|---|---|
| `listen` | `"0.0.0.0:8840"` | address to listen on (`--listen` overrides) |
| `token` | `""` | API token; required unless `--fake` |
| `models_dir` | `"$HOME/hailo/models"` | base for relative `hef` paths, and where `pull` downloads |
| `min_free_mb` | `600` | RAM guard: a load may not leave less host RAM than this |
| `vision_idle_unload_s` | `120` | idle time before a vision net unloads; `0` = never |
| `genai_idle_recycle_s` | `600` | idle time of every loaded GenAI model (Whisper, LLM, VLM) before halod restarts to free the chip, and of a manifest ASR model (Cohere, Parakeet) before it unloads; `0` = never |
| `device_network_groups` | `26` | network groups the device configures at most, for every process together (HailoRT 5.5) |
| `network_group_reserve` | `0` | network groups left to other processes on the device |
| `device_mem_mb` | `0` | device memory; `0` = the device's own reading (7221 MB on the Hailo-10H) |
| `device_mem_reserve_mb` | `256` | device memory a load must leave free (loaded models grow a little once they run) |
| `default_chat` | `"qwen3-vl-2b"` | model for chat requests naming an unknown model (`gpt-*`, `claude-*`, …) |
| `default_vlm` | `"qwen3-vl-2b"` | same, for requests carrying images |
| `default_asr` | `"whisper-small"` | model for transcriptions naming an unknown model |
| `default_system_prompt` | `"You are a helpful assistant. Answer in the language of the user's question; if unsure, answer in English. Be concise."` | system message added to chat requests that have none (without it Qwen3-VL-2B often answers image questions in Chinese); `""` = none |
| `models` | the seed catalog | list of model entries, below |
| `wyoming` | none: off | Wyoming speech-to-text listener, see [Home Assistant (Wyoming)](#home-assistant-wyoming) |

A model entry:

| key | default | meaning |
|---|---|---|
| `id` | required | name used in requests and by the client |
| `kind` | required | `asr`, `llm`, `vlm`, `detect`, `pose`, `face`, `embed` or `classify` |
| `hef` | required | path: absolute, `~/`-relative or relative to `models_dir` |
| `url` | none | where `pull` downloads the HEF from |
| `pinned` | `false` | load at start and never unload for idleness or room; a pinned ASR/LLM/VLM also keeps halod from its idle restart, so every GenAI model loaded meanwhile stays too (until a load needs their room) |
| `host_mb` | 400 for llm/vlm, else HEF size + 100 | host RAM the load peaks at, for the RAM guard |
| `device_mb` | HEF size × 1.1 + 30 (a manifest: its nets' HEFs) | Hailo memory the model takes: what the device budget reserves for its load, and the dashboard's estimate. Set it for models the estimate misses (Qwen3-VL-2B ~4000, Parakeet 1615) |
| `network_groups` | counted in the HEFs | network groups the model takes on the device (Whisper 2, Qwen3-VL-2B 3, Qwen3-1.7B 2, vision nets 1, a manifest model one per net) |
| `concurrency` | `4` | vision nets: requests the net works on at once (each with its own device buffers, so the chip pipelines their frames); `1` = one at a time. GenAI models always take one at a time |
| `batch_size` | HailoRT's (1 for multi-context nets) | vision nets: frames the scheduler runs through each context of a multi-context net before switching (it batches what is queued, up to this); wants `concurrency` at least as high |
| `nms_score_threshold` | the HEF's (0.2 for the YOLOs) | detect nets: candidates scoring under this are dropped before NMS, so it is a floor under a request's `threshold`: a request asking for less gets boxes from this score up |
| `nms_iou_threshold` | the HEF's (0.7) | detect nets: NMS drops a box that overlaps a better one of its class by this much |
| `nms_max_boxes_per_class` | the HEF's (100) | detect nets: boxes NMS keeps per class, best first |
| `aliases` | `[]` | other names that select this model |

Ids and aliases must be unique, case-insensitively.

The `nms_*` keys change what a detector returns, not its speed: HailoRT runs the YOLO NMS on the
Hailo-10H's own CPU, and no setting saved more than ~0.6 ms of a 21 ms frame. For throughput
under load, `"batch_size": 4, "concurrency": 8` took YOLOv11s from ~120 to ~180 frames/s at 12
clients, for ~1 ms more per frame with one client ([docs/design.md](docs/design.md) §6).

Server environment: `RUST_LOG` (default `info` in the unit), `HALO_FAKE_DELAY_MS` (slows the
fake backend down, for testing). halod refuses to start a second instance for the same user
(`$XDG_RUNTIME_DIR/halod.lock`).

### Client: `$XDG_CONFIG_HOME/halo/config.json`

`{"server": "http://<hailo-host>:8840", "token": "…"}`, mode 600 (the client warns otherwise).
Precedence: `--server` / `--token` flags, then `HALO_SERVER` / `HALO_TOKEN`, then the file, then
the default server `http://localhost:8840`. A server without a scheme gets `http://`.

`server` can also list several URLs of the same halod in priority order, e.g. for a laptop that
reaches it over the LAN at home and over a VPN elsewhere:

```json
{"server": ["http://<hailo-host>:8840", "http://<vpn-name>:8840"], "token": "…"}
```

The client then probes `GET /health` (no token needed) and uses the first URL, in that order,
that answers 200. Each URL is probed 100 ms after the previous one, or at once when that one
failed, so a LAN that answers costs one round trip and nothing over the VPN. A URL that has not
answered after 300 ms loses to a later one that has; when none has by then, the first to answer
wins, and a probe gives up after 2 s. When no URL answers, the first is used, so errors name it
(and the others tried). The URL in use is the one on the `● halo → …` line and in the dashboard
header.

The choice holds for the process. When a connection to the URL in use fails, the client probes
again and moves to one that answers: the request is retried there, and the dashboard's event
stream and every later request follow. It does not move back to a preferred URL while the one in
use keeps answering; the next command does. A transcription upload is not replayed: that file
fails (its partial is kept, see below) and the next one goes to the new URL. `--server` and
`HALO_SERVER` take a single URL, used without probing.

`HALO_ACCENT` sets the accent color (a color name, palette index or `#rrggbb`); `NO_COLOR`
turns colors off in one-shot output. Partial transcripts live in `$XDG_STATE_HOME/halo/partial/`.

## Models

| id | kind | serves | first load |
|---|---|---|---:|
| `qwen3-vl-2b` | vlm | every chat and image request (`gpt-*`, `claude-*`, any unknown name) | ~13 s |
| `whisper-small` | asr | transcriptions (`whisper-1`, `whisper-v3`) | ~3 s |
| `whisper-base`, `whisper-tiny` | asr | by name | 1–2 s |
| `qwen3-1.7b` | llm | by name only | 10–15 s |
| `yolov11s` (default), `yolov8n` | detect | `/halo/vision/detect` | < 0.5 s |
| `yolov8m_pose` (default), `yolov8s_pose` | pose | `/halo/vision/pose` | < 1 s |
| `scrfd_10g` | face | `/halo/vision/faces`, `/halo/vision/embed` (to find the face) | < 0.5 s |
| `arcface_mobilefacenet` | embed | `/halo/vision/embed` | < 0.5 s |
| `fluid-speech-pro` | asr (manifest) | transcriptions by name, Wyoming | see [docs](docs/parakeet-tdt.md) |
| `cohere-transcribe-2-nano` | asr (manifest) | transcriptions by name, Wyoming | see [docs](docs/cohere-transcribe.md) |

Every entry has a download URL. `halo pull <id>` (or `p` in the dashboard) downloads a missing
HEF into `models_dir` on the server. To fetch them by hand instead:

- GenAI models: `https://dev-public.hailo.ai/v5.5.0/blob/<file>`, e.g. `Whisper-Small.hef`,
  `Qwen3-VL-2B-Instruct.hef` (GET only; HEAD returns 404).
- Vision nets: `https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.5.0/hailo10h/<id>.hef`.

The two manifest models are not in `config.example.json` and `halo pull` does not fetch them:

- Fluid Speech Pro: clone the ready model directory (git-lfs) into `models_dir`, then add
  `{"id": "fluid-speech-pro", "kind": "asr", "hef": "fluid-speech-pro/parakeet.json"}` to `models`:
  `git clone https://huggingface.co/ademasi/fluid-speech-pro-hailo10h <models_dir>/fluid-speech-pro`.
- Cohere Transcribe 2.0 Nano: no compiled HEFs are published; `tools/cohere_model_dir.py` builds the
  directory from your own compile, see [docs/cohere-transcribe.md](docs/cohere-transcribe.md).

Nothing is loaded when halod starts. Each model loads on its first request, which waits for the
load. A classifier (e.g. `resnet_v1_18`, from the model zoo URL above) can be added to `models`
with `"kind": "classify"`.

## Console client

```sh
halo                                    # dashboard
halo chat "Write a haiku about rain."   # streams the reply; --model, --image, --max-tokens; - reads stdin
halo see photo.jpg "What is this?"      # image + question to the VLM; --model, --max-tokens
halo transcribe meeting.ogg --lang fr   # ffmpeg → 16 kHz WAV → Whisper; writes meeting.txt + meeting.srt
halo detect photo.jpg --model yolov11s  # label, score and box per object; --threshold
halo detect photo.jpg -s                # also writes photo.detect.jpg: boxes, tags, stats strip
halo pose photo.jpg -s                  # score, box and visible keypoints per person; photo.pose.jpg
halo models                             # catalog with each model's state
halo pull qwen3-1.7b                    # download a HEF that is not on disk
halo load yolov8n
halo unload qwen3-vl-2b                 # frees the chip: halod restarts with nothing loaded
```

Global flags: `--server` (one URL, replaces the config file's), `--token`, `--json`
(machine-readable output), `-q`/`--quiet` (only results and failures). `transcribe` takes
several files, never overwrites `.txt`/`.srt` without `--force`, and an interrupted file resumes
where it stopped. `--model` defaults to the server's `default_asr` / `default_chat`
(`default_vlm` with `--image`).

`detect --save` (`-s`) writes a copy of the image with each box drawn in its class color, a
`label score` tag on it, and a strip below the picture with the model, the detection count, the
size and the inference time. It goes next to the input as `<stem>.detect.jpg` (`.png` unless the
input is a JPEG); `-o PATH` picks another path, the format following its extension (jpg, png,
webp). The boxes use the pixels as stored, like halod: EXIF orientation is not applied.

`pose` takes the same flags. Its table gives each person's score, box and how many of the 17
keypoints are visible (score 0.5 or more); `--json` has every keypoint. `pose --save` writes
`<stem>.pose.jpg`: per person, in a color of its own, the box, a `person score` tag, the skeleton
and a dot on each visible keypoint, with the same stats strip.

Shell completion covers commands, flags and files; the fish script also asks halod for model ids
when completing `load`/`unload`/`pull` and `--model` (filtered by kind):

```sh
halo completions fish > ~/.config/fish/completions/halo.fish
halo completions bash > ~/.local/share/bash-completion/completions/halo   # or zsh, elvish, powershell
```

Dashboard keys:

| key | action |
|---|---|
| `↑`/`↓`, `j`/`k`, `PgUp`/`PgDn`, `g`/`G` | move |
| `Tab` | switch between the model list and the activity rows |
| `Enter`, `→` | details of the selected model or request |
| `Esc`, `←`, `h` | back |
| `l` / `u` / `p` | load / unload / pull the selected model |
| `x` | abort the selected live request |
| `r` | refresh |
| `q`, `Ctrl-C` | quit |

## API

Base URL `http://<hailo-host>:8840`. Every route but `/health` wants `Authorization: Bearer
<token>` or `x-api-key: <token>`.

| route | compatible with | notes |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI SDK | stream, `stream_options.include_usage`, tools (`tool_calls`), `image_url` parts, `stop`, `seed`, `reasoning_effort` → `reasoning_content` |
| `GET /v1/models`, `GET /v1/models/{id}` | OpenAI SDK | adds `kind`, `state`, `context_length` |
| `POST /v1/audio/transcriptions`, `/v1/audio/translations` | OpenAI SDK, flm-transcribe | json, text, verbose_json, srt, vtt; `stream=true` → SSE segments + `[DONE]` |
| `POST /v1/messages` | Anthropic SDK | stream, tools (`tool_use`/`tool_result`), base64 `image` blocks, `stop_sequences`, `thinking` → `thinking` blocks |
| `POST /v1/messages/count_tokens` | Anthropic SDK | counts the tools too |
| `GET /api/ps` | Ollama's shape, as flm-transcribe reads it | loaded language models, the default chat model first |
| `GET /health` | flm-transcribe | `{"status":"ok"}`; `"npu_available": false` while the device does not open |
| `POST /halo/vision/{detect,pose,faces,embed,classify}` | halo | JSON `{"image": base64 or data: URI, "model"?, "threshold"?, "top_k"?}` or multipart `image`; `"images": [...]` (multipart: `images` parts, up to 16) → `{"results": [...]}`, one response per image, in order |
| `GET /halo/status`, `GET /halo/events` (SSE) | halo | what the dashboard shows |
| `POST /halo/models/{id}/{load,unload,pull}`, `POST /halo/requests/{id}/abort` | halo | unloading a GenAI model → 202 and a restart |

flm-transcribe is a meeting transcription client; halod implements the server side it expects
(streamed segments, `/health`, `/api/ps`, the 415 → FLAC retry).

Known differences from the real APIs:

- Images must be inline (`data:` URIs for OpenAI, `base64` sources for Anthropic); image URLs are
  not fetched. `n > 1` is refused.
- Audio: WAV, FLAC, MP3 and Ogg Vorbis are decoded. Opus and AAC are refused with 415, so
  clients re-send FLAC or WAV (the `halo` client converts with ffmpeg first).
- Tool calls come from a 2B model writing `<tool_call>` JSON. halod repairs the usual slips
  (`" arguments"`, `"City"` for `city`, `get Weather`, single quotes) against the declared tools,
  but complex schemas are beyond the model.
- `thinking` / `reasoning_effort` are accepted; Qwen3-VL-2B-Instruct does not think, so there is
  usually nothing to return. Anthropic `thinking` blocks carry an empty `signature`.
- Status codes: 400 for a prompt over the context (both numbers in the message), 409 for a
  second language model while one is loaded or for a model that cannot fit on the device beside
  the pinned ones, 503 with `Retry-After: 5` while halod restarts, a queue is full, memory is
  short or the device is full of models in use (the SDKs wait and retry), other 4xx with
  `x-should-retry: false`.

## Home Assistant (Wyoming)

halod can be the speech-to-text engine of Home Assistant's Assist, or of any other client of the
[Wyoming protocol](https://github.com/OHF-Voice/wyoming). It is off until the server config has a
`wyoming` section:

```json
"wyoming": {"listen": "127.0.0.1:10300", "model": "<asr model id>"}
```

| key | default | meaning |
|---|---|---|
| `listen` | `"127.0.0.1:10300"` | address of the Wyoming listener (TCP) |
| `model` | `""`: `default_asr` | ASR model for requests that name no catalog ASR model; Home Assistant never names one |

**Wyoming has no authentication**: anyone who reaches `listen` can transcribe. Keep it on
loopback, which a Home Assistant on the same host reaches (also in Docker with host networking),
or on a network you trust; halod warns at start when it listens anywhere else.

In Home Assistant: *Settings → Devices & services → Add integration → Wyoming Protocol*, host
`127.0.0.1`, port `10300`. That adds a speech-to-text entity named `halod`. Pick it as the
*Speech-to-text* engine of an Assist pipeline (*Settings → Voice assistants*), in a language the
model speaks. Home Assistant only offers the languages of the models halod lists.

What halod implements:

- `describe` → `info`: one ASR program, `halod`, listing the catalog's ASR models, the default
  first, with their languages: Whisper's 99, the 25 European languages of Parakeet TDT, the prompt
  languages of a Cohere Transcribe manifest. A model whose files are missing is listed as not
  installed.
- `transcribe` (optional: `name`, a catalog ASR model id or alias, anything else gets the default;
  `language`, where `fr-CH` means `fr` and none lets the model detect it), then `audio-start`,
  `audio-chunk`s and `audio-stop`. Any sample rate, 8 to 32-bit samples, any channel count
  (averaged to mono); 16 kHz 16-bit mono, what Home Assistant sends, goes to the model without
  resampling. The audio is converted as it arrives and transcribed whole at `audio-stop`, at
  most 600 s per request (longer recordings: `POST /v1/audio/transcriptions`).
- The answer: `transcript-start`, a `transcript-chunk` with the transcript so far per decoded
  window of audio (a command is one), `transcript` (`text`, `language` when one was asked for),
  `transcript-stop`. Home Assistant reads up to `transcript`.
- A refusal or failure (device busy, halod restarting, a model that is not an ASR model, bad
  audio) is one `error` event with `text` and a `code`, the HTTP API's error type
  (`overloaded_error` where HTTP answers 503).
- `ping` → `pong`. Clients may connect at once and make several requests per connection; a client
  that hangs up during its transcription aborts it.

A request goes through the same queue, device budget and dashboard records as an HTTP
transcription; its peer is `wyoming <ip:port>`. When the model is not on the device, it starts
loading at `audio-start`; pin it (`"pinned": true`) so that commands never wait for a load.
`GET /halo/status` (`wyoming`: address, model, connections), `halo models` and the dashboard's
status line show the listener.

Measured on a CM5 + Hailo-10H with Parakeet TDT (Fluid Speech Pro) pinned, 20 English and French
voice commands of 1–5 s: the transcript arrives 0.67–0.89 s after `audio-stop` (median 0.72 s with
audio streamed in real time), which is the model's own time, and is the same text as an upload of
the same audio to `/v1/audio/transcriptions`. Home Assistant's own client code gets the same
transcripts. Requests to one model run one at a time: eight clients at once were answered in
turn, 6.2 s for the last.

## Limits

- **2048-token context** per request, prompt and answer together, and **~2B-parameter models**:
  that is what Hailo compiles for the 10H. Qwen3-VL-2B decodes at ~4.6 tok/s; an image costs
  144 tokens (frames are 512×288).
- **One language model at a time.** Qwen3-VL-2B answers text and images. A request for another
  LLM while it is loaded gets 409; unload first.
- **One request at a time per GenAI model**; the rest queue (at most 32, then 503). A vision net
  works on `concurrency` requests at once (4) and queues the rest the same way.
- **First-request load times:** Qwen3-VL ~13 s, Whisper-Small ~3 s, vision nets < 0.5 s (pose
  nets 0.7–0.8 s).
- **Restart instead of unload.** On the 10H, an LLM/VLM opened after another one was closed in
  the same process fails, and closing a GenAI model frees almost none of its device memory. So
  halod never unloads Whisper, LLM or VLM models while it runs. It restarts to free the chip:
  on `halo unload <genai model>`, after `genai_idle_recycle_s` with every GenAI model idle,
  when a load only fits without them, after a failed GenAI load, or after a crashed model
  thread. Running requests finish, new ones get 503 meanwhile, then halod exits with 75 and
  systemd starts a fresh one with nothing loaded but the pinned models (`halo unload` to
  answering again: ~3.5 s). Vision nets and manifest ASR models (Cohere, Parakeet) load and
  unload in-process, which gives their host RAM back but not their network groups (below).
- **26 network groups per device.** HailoRT configures at most 26 network groups ("core ops")
  on the device, for every process together: Cohere Transcribe takes 14, Parakeet 6 to 9 (by its number of encoder nets),
  Qwen3-VL-2B 3, Whisper and Qwen3-1.7B 2, a vision net 1. A model keeps them, and most of its
  device memory, from its first load until halod restarts, unloaded or not (HailoRT keeps every
  core op it configured; loading the same model again reuses them). Before a load halod checks
  a new model's network groups and `device_mb` against what is left. If it does not fit and
  every non-pinned model is idle, halod restarts (503, the retry finds the room); otherwise
  the request is refused with a message naming what holds the device (503, or 409 when the
  model cannot fit beside the pinned models). Pinned models and models used in the last 5 s
  are never taken down. `/halo/status`, `halo models` and the dashboard show the network
  groups and device memory in use.
- **Nothing else may use the Hailo's GenAI while halod runs**, not even with the same VDevice
  group: two GenAI processes can freeze the chip. Stop halod (`systemctl --user stop halod`)
  before running other GenAI programs or the device tests.
- If the device does not open at start (e.g. right after a wedged chip), halod retries for
  ~5 min and answers 503 with the reason meanwhile, instead of crash-looping.
- Host RAM: halod idles at ~20 MB and takes ~45–65 MB with models loaded; a load peaks at
  ~0.4 GB, which the RAM guard reserves.
- The dashboard's Hailo memory figure is the device's own reading (`Hailo 5.1/7 GB`: models
  plus the runtime on the chip, read every ~10 s), or an estimate from the loaded models' HEF
  sizes (`Hailo ~3.4/8 GB`) when the device cannot be read.

## Development

```sh
cargo test --workspace            # everything, on the fake backend; no Hailo needed
cargo fmt --check && cargo clippy --workspace --all-targets
cargo run -p halod -- --fake --listen 127.0.0.1:8840     # a server to point the client at
```

Contract tests run real clients against `halod --fake` on a random port; they need
[uv](https://docs.astral.sh/uv/):

```sh
tests/contract/run.sh                         # anthropic, openai and wyoming libraries, flm-transcribe
tests/contract/run.sh anthropic openai        # some suites only
WYOMING_VERSION=1.10.2 tests/contract/run.sh wyoming   # the wyoming library Home Assistant pins
FLM_TRANSCRIBE_DIR=<flm-transcribe checkout> tests/contract/run.sh flm   # needs ffmpeg; skipped otherwise
```

Against a real halod, with timings (checks shapes, not words):

```sh
HALO_URL=http://<hailo-host>:8840 HALO_TOKEN=… uv run --no-project --with anthropic --with openai \
    python tests/contract/real_chip.py [image.jpg]
```

Vision throughput against a running halod, at several concurrency levels (frames/s, latency
percentiles, halod's own `ms`; standard library only):

```sh
HALO_URL=http://<hailo-host>:8840 HALO_TOKEN=… python3 tests/bench/vision_bench.py \
    --image frame.jpg --model yolov11s --clients 1,6,12 --seconds 10 [--batch 4]
```

Device tests run on the Hailo host with halod stopped, and are `#[ignore]`d unless asked for.
A process can open one LLM/VLM in its lifetime, so run GenAI tests one at a time:

```sh
HALO_DEVICE=1 cargo test -p halo-hailo --features hailo --test genai_device -- --ignored --exact <test>
HALO_DEVICE=1 cargo test --release -p halo-vision --features hailo --test device -- --ignored --nocapture
```

HEFs default to `$HOME/hailo/models` (`HALO_MODELS` for the vision tests; `HALO_WHISPER_HEF`,
`HALO_LLM_HEF`, `HALO_VLM_HEF` for GenAI). The Whisper tests need speech as raw f32le 16 kHz
mono in `HALO_TEST_AUDIO` (at least 30 s; `HALO_TEST_AUDIO_LONG` for the concurrent test) and
are skipped without it; MODELS.md points at a public-domain recording that fits.
`HALO_PRINT_TRANSCRIPT=1` prints the recognized text.

## TUI design rules

The client follows a small set of rules for terminal tools:

- **Colors** come from the terminal's own palette, one meaning each: accent (palette slot 16,
  `HALO_ACCENT`) for the tool itself and live activity, blue for in-progress text, green for
  done, red for errors, yellow when a different action is needed, bright white for secondary
  text, dark gray for empty bar tracks.
- **No borders, no emoji.** Structure comes from spacing and a few glyphs: `● ❯ ▶ ✓ ✗ · …`.
  Bars are `━` on a `╺` track.
- **Progress rows** are `mark label | bar | stats`, packed left, labels aligned. A bar only fills
  with real progress; without a total it stays an empty track and the stats say what is
  happening (`?% · loading model · --:--`).
- **Narrow terminals** drop the least important parts first (the header loses the running
  request, then the counts, then the temperature); nothing is ever wider than the terminal.
- **Key hints** are always on screen, in the last rows; a toast replaces the first hint row for
  5 s and nothing above it moves.
- **Every frame** is drawn in one synchronized update; the dashboard never flickers.
- **One-shot commands** end with a `✓` or `✗` line (an error is a single `✗` line), with
  `--json` for machines and `-q` for scripts.
- Render tests check every view at 60×20, 80×24 and 120×40.

## License

MIT, see [LICENSE](LICENSE). Model files keep their own licenses (Hailo's HEFs, and CC-BY-4.0 for
Fluid Speech Pro on Hugging Face).
