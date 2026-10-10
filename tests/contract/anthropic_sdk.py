"""The official anthropic SDK against halod --fake: create, stream, tool use
round trip, image block, count_tokens and error mapping.

The fake LLM answers with the last message's words reversed, or with a call
to the first tool when tools are given and the last message is the user's."""

import anthropic

from common import TOKEN, URL, check, done, png_base64

client = anthropic.Anthropic(base_url=URL, api_key=TOKEN, max_retries=0)
MODEL = "claude-halo"  # any claude-* name maps to the default chat model
TOOLS = [
    {
        "name": "get_weather",
        "description": "Current weather in a city",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
    }
]


def user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


msg = client.messages.create(
    model=MODEL, max_tokens=64, system="Be brief.", messages=user("one two three")
)
check(msg.id.startswith("msg_"), "create: message id")
check(msg.content[0].type == "text", "create: text block")
check(msg.content[0].text == "three two one", "create: text", msg.content[0].text)
check(msg.stop_reason == "end_turn", "create: stop_reason end_turn", msg.stop_reason)
check(msg.usage.input_tokens == 11 and msg.usage.output_tokens == 3, "create: usage (system prompt counted)", msg.usage)

with client.messages.stream(model=MODEL, max_tokens=64, messages=user("a b c")) as stream:
    text = "".join(stream.text_stream)
    final = stream.get_final_message()
check(text == "c b a", "stream: text deltas", text)
check(final.content[0].text == "c b a", "stream: final message")
check(final.stop_reason == "end_turn", "stream: stop_reason", final.stop_reason)
check(final.usage.output_tokens == 3, "stream: output tokens", final.usage)
check(final.usage.input_tokens == 6, "stream: input tokens from message_delta", final.usage)

raw = client.messages.create(model=MODEL, max_tokens=64, messages=user("x y"), stream=True)
kinds = [event.type for event in raw]
check(
    kinds[:2] == ["message_start", "content_block_start"]
    and kinds[-3:] == ["content_block_stop", "message_delta", "message_stop"],
    "stream: raw event order",
    kinds,
)

first = client.messages.create(model=MODEL, max_tokens=64, tools=TOOLS, messages=user("Weather in Bern?"))
call = first.content[0]
check(first.stop_reason == "tool_use", "tools: stop_reason tool_use", first.stop_reason)
check(call.type == "tool_use" and call.name == "get_weather", "tools: tool_use block", call)
check(call.id.startswith("toolu_") and call.input == {}, "tools: id and input", call)
second = client.messages.create(
    model=MODEL,
    max_tokens=64,
    tools=TOOLS,
    messages=[
        *user("Weather in Bern?"),
        {"role": "assistant", "content": first.content},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call.id, "content": "sunny and warm"}]},
    ],
)
check(second.content[0].text == "warm and sunny", "tools: answer after tool_result", second.content)
check(second.stop_reason == "end_turn", "tools: round trip ends the turn")

with client.messages.stream(model=MODEL, max_tokens=64, tools=TOOLS, messages=user("Weather?")) as stream:
    final = stream.get_final_message()
check(final.content[0].type == "tool_use" and final.content[0].input == {}, "tools: streamed tool_use", final.content)

image = client.messages.create(
    model=MODEL,
    max_tokens=64,
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_base64()}},
                {"type": "text", "text": "What is in this picture?"},
            ],
        }
    ],
)
check(image.content[0].text == "fake image 512x288", "image: answered by the vlm", image.content)
check(image.model == "qwen3-vl-2b", "image: model is the vlm", image.model)

# The fake reverses the prompt, so this one makes it open with a <think> block.
THINKS = "Hello </think> hmm <think>"
plain = client.messages.create(model=MODEL, max_tokens=64, messages=user(THINKS))
check([b.type for b in plain.content] == ["text"] and plain.content[0].text == "Hello", "thinking: dropped by default", plain.content)
thought = client.messages.create(
    model=MODEL, max_tokens=2048, thinking={"type": "enabled", "budget_tokens": 1024}, messages=user(THINKS)
)
check([b.type for b in thought.content] == ["thinking", "text"], "thinking: block when asked for", thought.content)
check(thought.content[0].thinking == " hmm " and thought.content[1].text == "Hello", "thinking: texts", thought.content)
with client.messages.stream(
    model=MODEL, max_tokens=2048, thinking={"type": "enabled", "budget_tokens": 1024}, messages=user(THINKS)
) as stream:
    final = stream.get_final_message()
check([b.type for b in final.content] == ["thinking", "text"], "thinking: streamed blocks", final.content)
check(final.content[0].thinking == " hmm ", "thinking: streamed deltas", final.content[0])
quiet = client.messages.create(
    model=MODEL, max_tokens=2048, thinking={"type": "enabled", "budget_tokens": 1024}, messages=user("a b")
)
check([b.type for b in quiet.content] == ["text"], "thinking: accepted when the model does not think", quiet.content)

count = client.messages.count_tokens(model=MODEL, system="sys", messages=user("a b c"))
check(count.input_tokens == 10, "count_tokens", count)

stopped = client.messages.create(model=MODEL, max_tokens=64, stop_sequences=["two"], messages=user("one two three"))
check(stopped.stop_reason == "stop_sequence" and stopped.stop_sequence == "two", "stop_sequences", stopped)

try:
    client.messages.create(model=MODEL, max_tokens=64, messages=user("w " * 3000))
    check(False, "context overflow raises")
except anthropic.BadRequestError as e:
    check("context length" in str(e) and "2048" in str(e), "context overflow → 400 with numbers", str(e))

try:
    anthropic.Anthropic(base_url=URL, api_key="wrong", max_retries=0).messages.create(
        model=MODEL, max_tokens=8, messages=user("x")
    )
    check(False, "a wrong key raises")
except anthropic.AuthenticationError as e:
    check(e.body["error"]["type"] == "authentication_error", "wrong key → 401 authentication_error")

done("anthropic sdk")
