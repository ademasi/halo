"""Shared bits of the SDK contract tests: server settings, checks, fixtures."""

import base64
import io
import math
import os
import struct
import sys
import wave
import zlib

URL = os.environ["HALO_URL"]
TOKEN = os.environ["HALO_TOKEN"]

_passed = 0


def check(cond: bool, what: str, got=None) -> None:
    global _passed
    if not cond:
        detail = f" (got {got!r})" if got is not None else ""
        print(f"  ✗ {what}{detail}", file=sys.stderr)
        raise SystemExit(1)
    _passed += 1
    print(f"  ✓ {what}")


def done(name: str) -> None:
    print(f"{name}: {_passed} checks passed")


def png_base64(w: int = 32, h: int = 24) -> str:
    """A tiny grey PNG, encoded without any imaging library."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    rows = b"".join(b"\x00" + b"\x80" * (w * 3) for _ in range(h))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode()


def tone_wav(seconds: float, rate: int = 16_000) -> bytes:
    """16-bit mono WAV of a 440 Hz tone."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = (
            struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / rate)))
            for i in range(int(seconds * rate))
        )
        w.writeframes(b"".join(frames))
    return buf.getvalue()
