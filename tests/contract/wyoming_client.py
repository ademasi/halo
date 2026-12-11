"""halod's Wyoming server with the official `wyoming` client library, used
the way Home Assistant's `wyoming` integration uses it (describe, then
transcribe / audio-start / chunks / audio-stop, read until `transcript` or
`error`) and the way the library's HTTP ASR bridge reads a streamed answer.
The fake backend answers "fake segment <i>" per loud 10 s window."""

import asyncio
import math
import os
import struct
import sys
import time

from wyoming.asr import Transcribe, Transcript, TranscriptChunk, TranscriptStart, TranscriptStop
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.error import Error
from wyoming.info import Describe, Info

from common import check, done

HOST, PORT = os.environ["HALO_WYOMING"].rsplit(":", 1)
PORT = int(PORT)


def tone(seconds: float, rate: int = 16_000, channels: int = 1) -> bytes:
    frames = int(seconds * rate)
    samples = (int(8000 * math.sin(2 * math.pi * 440 * i / rate)) for i in range(frames))
    return b"".join(struct.pack("<h", s) * channels for s in samples)


async def describe() -> Info:
    async with AsyncTcpClient(HOST, PORT) as client:
        await client.write_event(Describe().event())
        while True:
            event = await client.read_event()
            if Info.is_type(event.type):
                return Info.from_event(event)


async def home_assistant(pcm: bytes, language=None, name=None, rate=16_000, channels=1):
    """Home Assistant's WyomingSttProvider.async_process_audio_stream: the
    upload and the read run side by side; returns (text or None, error)."""
    async with AsyncTcpClient(HOST, PORT) as client:
        await client.write_event(Transcribe(language=language, name=name).event())
        await client.write_event(AudioStart(rate=rate, width=2, channels=channels).event())

        async def upload():
            step = 1024 * 2 * channels
            for i in range(0, len(pcm), step):
                chunk = AudioChunk(rate=rate, width=2, channels=channels, audio=pcm[i : i + step])
                await client.write_event(chunk.event())
            await client.write_event(AudioStop().event())

        async def receive():
            while True:
                event = await client.read_event()
                if event is None:
                    return None, "connection lost"
                if Error.is_type(event.type):
                    return None, Error.from_event(event)
                if Transcript.is_type(event.type):
                    return Transcript.from_event(event).text, None

        up = asyncio.create_task(upload())
        result = await receive()
        await up
        return result


async def streamed(pcm: bytes, language: str):
    """Every answer event until transcript-stop, as the HTTP bridge reads them."""
    async with AsyncTcpClient(HOST, PORT) as client:
        await client.write_event(Transcribe(language=language).event())
        await client.write_event(AudioStart(rate=16_000, width=2, channels=1).event())
        await client.write_event(AudioChunk(rate=16_000, width=2, channels=1, audio=pcm).event())
        t0 = time.monotonic()
        await client.write_event(AudioStop().event())
        events = []
        while True:
            event = await client.read_event()
            events.append(event)
            if TranscriptStop.is_type(event.type) or Error.is_type(event.type):
                return events, time.monotonic() - t0


async def main() -> None:
    info = await describe()
    check(len(info.asr) == 1 and info.asr[0].name == "halod", "describe: one asr program, halod")
    program = info.asr[0]
    check(program.installed and program.supports_transcript_streaming, "installed, streams transcripts")
    names = [m.name for m in program.models]
    check(names[0] == "whisper-small" and "whisper-tiny" in names, "the default model first", names)
    languages = set().union(*(m.languages for m in program.models if m.installed))
    check({"en", "fr", "de"} <= languages, "Home Assistant's language list has en, fr, de")
    check(all(m.attribution.url.startswith("https://") for m in program.models), "attributions")

    text, err = await home_assistant(tone(12.0), language="fr")
    check(err is None and text == "fake segment 0 fake segment 1", "Home Assistant's flow: transcript", text or err)
    text, err = await home_assistant(bytes(16_000 * 2 * 2), language="en")
    check(text == "", "silence: an empty transcript", text or err)
    text, err = await home_assistant(tone(3.0, 48_000, 2), language="en", rate=48_000, channels=2)
    check(text == "fake segment 0", "48 kHz stereo is converted", text or err)
    text, err = await home_assistant(tone(1.0), name="qwen3-vl-2b")
    check(text is None and "not a transcription model" in err.text, "a non-asr model: an error event", err)
    check(err.code == "invalid_request_error", "with a code", err.code)

    events, secs = await streamed(tone(21.0), "fr")
    kinds = [e.type for e in events]
    check(
        kinds
        == ["transcript-start"] + ["transcript-chunk"] * 3 + ["transcript", "transcript-stop"],
        "streamed: start, a chunk per window, transcript, stop",
        kinds,
    )
    check(TranscriptStart.from_event(events[0]).language == "fr", "transcript-start carries the language")
    check(
        TranscriptChunk.from_event(events[2]).text == "fake segment 0 fake segment 1",
        "each chunk is the transcript so far",
    )
    check(secs < 2.0, f"answered {secs * 1000:.0f} ms after audio-stop")

    many = await asyncio.gather(*(home_assistant(tone(1.0 + 10 * (i % 2)), language="en") for i in range(8)))
    want = ["fake segment 0", "fake segment 0 fake segment 1"]
    check(all(r == (want[i % 2], None) for i, r in enumerate(many)), "8 clients at once", many)
    done("wyoming")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except ConnectionError as e:
        print(f"  ✗ {e}", file=sys.stderr)
        raise SystemExit(1)
