"""The official openai SDK against halod --fake: models, chat (plain and
streamed), tool calls, images and audio transcriptions."""

import json

import openai

from common import TOKEN, URL, check, done, png_base64, tone_wav

client = openai.OpenAI(base_url=f"{URL}/v1", api_key=TOKEN, max_retries=0)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather in a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }
]


def user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


ids = {m.id: m for m in client.models.list()}
check({"whisper-small", "qwen3-vl-2b", "qwen3-1.7b"} <= set(ids), "models: catalog listed", sorted(ids))
check(ids["qwen3-vl-2b"].owned_by == "halo", "models: owned_by halo")
check(client.models.retrieve("whisper-1").id == "whisper-small", "models: alias lookup")

r = client.chat.completions.create(model="gpt-4o", messages=user("one two three"))
check(r.choices[0].message.content == "three two one", "chat: content", r.choices[0].message)
check(r.choices[0].finish_reason == "stop", "chat: finish_reason")
check(r.usage.total_tokens == r.usage.prompt_tokens + r.usage.completion_tokens == 9, "chat: usage", r.usage)

chunks = list(
    client.chat.completions.create(
        model="gpt-4o", messages=user("a b c"), stream=True, stream_options={"include_usage": True}
    )
)
text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
check(text == "c b a", "stream: content deltas", text)
check([c.choices[0].finish_reason for c in chunks if c.choices][-1] == "stop", "stream: finish_reason")
check(chunks[-1].usage is not None and chunks[-1].usage.completion_tokens == 3, "stream: usage chunk", chunks[-1])

r = client.chat.completions.create(model="gpt-4o", messages=user("Weather in Bern?"), tools=TOOLS)
calls = r.choices[0].message.tool_calls
check(r.choices[0].finish_reason == "tool_calls", "tools: finish_reason tool_calls", r.choices[0])
check(calls and calls[0].function.name == "get_weather", "tools: call name", calls)
check(json.loads(calls[0].function.arguments) == {}, "tools: arguments are JSON")
back = client.chat.completions.create(
    model="gpt-4o",
    tools=TOOLS,
    messages=[
        *user("Weather in Bern?"),
        r.choices[0].message.model_dump(exclude_none=True),
        {"role": "tool", "tool_call_id": calls[0].id, "content": "sunny and warm"},
    ],
)
check(back.choices[0].message.content == "warm and sunny", "tools: answer after the tool result")

names, finish = [], None
for c in client.chat.completions.create(model="gpt-4o", messages=user("Weather?"), tools=TOOLS, stream=True):
    for tc in c.choices[0].delta.tool_calls or []:
        names.append(tc.function.name)
    finish = c.choices[0].finish_reason or finish
check(names == ["get_weather"] and finish == "tool_calls", "tools: streamed call", (names, finish))

image = f"data:image/png;base64,{png_base64()}"
r = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": [{"type": "text", "text": "what?"}, {"type": "image_url", "image_url": {"url": image}}]}],
)
check(r.choices[0].message.content == "fake image 512x288", "image: answered by the vlm")

# The fake reverses the prompt, so this one makes it open with a <think> block.
THINKS = user("Hello </think> hmm <think>")
r = client.chat.completions.create(model="gpt-4o", messages=THINKS)
check(r.choices[0].message.content == "Hello", "reasoning: dropped by default", r.choices[0].message)
r = client.chat.completions.create(model="gpt-4o", messages=THINKS, reasoning_effort="low")
msg = r.choices[0].message
check(msg.content == "Hello" and getattr(msg, "reasoning_content", None) == " hmm ", "reasoning: reasoning_content", msg)
parts = list(client.chat.completions.create(model="gpt-4o", messages=THINKS, reasoning_effort="low", stream=True))
reasoning = "".join(getattr(c.choices[0].delta, "reasoning_content", None) or "" for c in parts if c.choices)
check(reasoning == " hmm ", "reasoning: streamed reasoning_content", reasoning)

try:
    client.chat.completions.create(model="gpt-4o", messages=user("w " * 3000))
    check(False, "context overflow raises")
except openai.BadRequestError as e:
    check("context length" in str(e) and "3003" in str(e), "context overflow → 400 with numbers", str(e))

audio = tone_wav(12.0)
t = client.audio.transcriptions.create(model="whisper-1", file=("tone.wav", audio), response_format="verbose_json")
check(t.text == "fake segment 0 fake segment 1", "audio: verbose_json text", t.text)
check(len(t.segments) == 2 and t.segments[1].start == 10.0, "audio: segments", t.segments)
check(abs(t.duration - 12.0) < 1e-3, "audio: duration", t.duration)
plain = client.audio.transcriptions.create(model="whisper-1", file=("tone.wav", audio), response_format="text")
check(plain.strip() == "fake segment 0 fake segment 1", "audio: text format", plain)
srt = client.audio.transcriptions.create(model="whisper-1", file=("tone.wav", audio), response_format="srt")
check(srt.startswith("1\n00:00:00,000 --> 00:00:10,000"), "audio: srt format", srt[:40])
deltas = [
    e.delta
    for e in client.audio.transcriptions.create(model="whisper-1", file=("tone.wav", audio), stream=True)
    if e.type == "transcript.text.delta"
]
check(deltas == ["fake segment 0", "fake segment 1"], "audio: streamed deltas", deltas)

done("openai sdk")
