"""Smoke test of the official anthropic and openai SDKs against a real halod
(Qwen3-VL-2B on the Hailo-10H), with timings. Not part of run.sh: the
answers are the model's own, so it checks shapes, not words.

    HALO_URL=http://<hailo-host>:8840 HALO_TOKEN=… uv run --no-project --with anthropic \\
        --with openai python tests/contract/real_chip.py [image.jpg]
"""

import base64
import json
import os
import sys
import time
import urllib.request

import anthropic
import openai

from common import TOKEN, URL, check, done

IMAGE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(__file__), "../../crates/halo-vision/tests/data/bus.jpg"
)
ant = anthropic.Anthropic(base_url=URL, api_key=TOKEN, max_retries=3, timeout=300)
oai = openai.OpenAI(base_url=f"{URL}/v1", api_key=TOKEN, max_retries=3, timeout=300)
TOOLS = [
    {
        "name": "get_weather",
        "description": "Current weather in a city",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    }
]


def rss() -> str:
    req = urllib.request.Request(f"{URL}/halo/status", headers={"Authorization": f"Bearer {TOKEN}"})
    s = json.load(urllib.request.urlopen(req, timeout=10))
    loaded = [m["id"] for m in s["models"] if m["state"] in ("ready", "busy")]
    return f"halod {s['rss_mb']} MB · Hailo ~{s['device']['mem_used_est_mb']} MB · loaded {loaded}"


def timed(what: str, out_tokens, t0: float) -> None:
    dt = time.monotonic() - t0
    print(f"    {what}: {dt:.2f} s, {out_tokens} tok, {out_tokens / dt:.1f} tok/s overall · {rss()}")


def user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


t0 = time.monotonic()
m = ant.messages.create(model="claude-sonnet-4-5", max_tokens=80, messages=user("Say hello in one short sentence."))
check(m.content[0].type == "text" and m.content[0].text.strip(), "anthropic: create", m.content)
check(m.model == "qwen3-vl-2b" and m.stop_reason in ("end_turn", "max_tokens"), "anthropic: model and stop", m)
timed("create", m.usage.output_tokens, t0)

t0 = time.monotonic()
first = None
with ant.messages.stream(model="claude-x", max_tokens=80, messages=user("Count from one to five.")) as s:
    for _ in s.text_stream:
        first = first or time.monotonic() - t0
    final = s.get_final_message()
check(final.content[0].text.strip() != "", "anthropic: stream", final.content)
print(f"    first token after {first:.2f} s")
timed("stream", final.usage.output_tokens, t0)

t0 = time.monotonic()
call_msg = ant.messages.create(
    model="claude-x", max_tokens=120, tools=TOOLS, messages=user("What is the weather in Bern right now? Use the tool.")
)
calls = [b for b in call_msg.content if b.type == "tool_use"]
check(call_msg.stop_reason == "tool_use" and calls and calls[0].name == "get_weather", "anthropic: tool_use", call_msg.content)
print(f"    tool input {calls[0].input}")
timed("tool call", call_msg.usage.output_tokens, t0)
t0 = time.monotonic()
answer = ant.messages.create(
    model="claude-x",
    max_tokens=120,
    tools=TOOLS,
    messages=[
        *user("What is the weather in Bern right now? Use the tool."),
        {"role": "assistant", "content": call_msg.content},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": calls[0].id, "content": "Sunny, 21 °C."}]},
    ],
)
text = "".join(b.text for b in answer.content if b.type == "text")
check(answer.stop_reason == "end_turn" and text.strip(), "anthropic: answer after tool_result", answer.content)
print(f"    answer mentions 21: {'21' in text}")
timed("tool round trip", answer.usage.output_tokens, t0)

with open(IMAGE, "rb") as f:
    data = base64.b64encode(f.read()).decode()
t0 = time.monotonic()
img = ant.messages.create(
    model="claude-x",
    max_tokens=100,
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What's on this image? Answer in one sentence."},
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
            ],
        }
    ],
)
# bus.jpg is the Wikimedia "Henan Provincial Museum and Sias school bus":
# a yellow bus with Chinese lettering in front of the museum.
answer = img.content[0].text
english = sum(c.isascii() for c in answer) / max(1, len(answer)) > 0.9
check("bus" in answer.lower() and english, "anthropic: image block (question first) → English, mentions the bus", answer)
print(f"    prompt {img.usage.input_tokens} tokens (with the image)")
timed("image", img.usage.output_tokens, t0)

t0 = time.monotonic()
th = ant.messages.create(
    model="claude-x",
    max_tokens=2048,
    thinking={"type": "enabled", "budget_tokens": 1024},
    messages=user("What is 17 * 23? Answer with the number."),
)
kinds = [b.type for b in th.content]
check(kinds in (["text"], ["thinking", "text"]), "anthropic: thinking param accepted", kinds)
print(f"    blocks {kinds}")
timed("thinking", th.usage.output_tokens, t0)

t0 = time.monotonic()
n, first = 0, None
for c in oai.chat.completions.create(
    model="gpt-4o", messages=user("Name three Swiss cities."), stream=True, stream_options={"include_usage": True}
):
    if c.choices and c.choices[0].delta.content:
        first = first or time.monotonic() - t0
    if c.usage:
        n = c.usage.completion_tokens
check(n > 0, "openai: chat stream", n)
print(f"    first token after {first:.2f} s")
timed("openai stream", n, t0)

done("real chip")
