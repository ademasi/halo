"""Throughput and latency of a halod vision route under concurrent clients.

Each client is a thread with its own keep-alive connection, sending the same
image back to back for `--seconds` per concurrency level. Reports frames per
second, round-trip latency percentiles and halod's own `ms` per frame. No
dependencies beyond the standard library.

    HALO_URL=http://<hailo-host>:8840 HALO_TOKEN=… python3 tests/bench/vision_bench.py \\
        [--image frame.jpg] [--route detect] [--model yolov11s] [--clients 1,6,12] \\
        [--seconds 10] [--batch 1]

Without HALO_URL/HALO_TOKEN it reads the client config
(`$XDG_CONFIG_HOME/halo/config.json`). `--batch N` sends N copies of the
image per request as `"images"` (halod with multi-image requests only).
"""

import argparse
import base64
import http.client
import json
import os
import socket
import statistics
import sys
import threading
import time
import urllib.parse


def settings() -> tuple[str, str]:
    url, token = os.environ.get("HALO_URL"), os.environ.get("HALO_TOKEN")
    if url and token:
        return url, token
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    with open(os.path.join(base, "halo", "config.json")) as f:
        cfg = json.load(f)
    return url or cfg["server"], token or cfg["token"]


def percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def run_level(url: str, token: str, path: str, body: bytes, clients: int, seconds: float, frames_per_req: int):
    parsed = urllib.parse.urlsplit(url if "://" in url else f"http://{url}")
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    stop = time.monotonic() + seconds
    lock = threading.Lock()
    latencies: list[float] = []
    device_ms: list[float] = []
    errors: dict[str, int] = {}
    # Resolve once, to an address that answers (halod may listen on IPv4
    # only); every client then keeps one connection.
    port = parsed.port or 80
    with socket.create_connection((parsed.hostname, port), timeout=10) as probe:
        host = probe.getpeername()[0]

    def connect() -> http.client.HTTPConnection:
        conn = http.client.HTTPConnection(host, port, timeout=60)
        conn.connect()
        # http.client writes headers and body separately; without this, Nagle
        # and delayed ACKs add ~40 ms to every request.
        conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return conn

    def client() -> None:
        conn = connect()
        while time.monotonic() < stop:
            t0 = time.monotonic()
            try:
                conn.request("POST", path, body=body, headers=headers)
                resp = conn.getresponse()
                data = resp.read()
            except (OSError, http.client.HTTPException) as e:
                with lock:
                    errors[type(e).__name__] = errors.get(type(e).__name__, 0) + 1
                conn.close()
                conn = connect()
                continue
            dt = (time.monotonic() - t0) * 1000
            if resp.status != 200:
                with lock:
                    errors[str(resp.status)] = errors.get(str(resp.status), 0) + 1
                if resp.status == 503:
                    time.sleep(0.2)
                continue
            out = json.loads(data)
            results = out["results"] if "results" in out else [out]
            with lock:
                latencies.append(dt)
                device_ms.extend(r["ms"] for r in results)
        conn.close()

    threads = [threading.Thread(target=client) for _ in range(clients)]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - t0
    frames = len(latencies) * frames_per_req
    print(
        f"{clients:>3} clients  {frames / wall:6.1f} frames/s  "
        f"latency p50 {percentile(latencies, 0.5):6.1f}  p90 {percentile(latencies, 0.9):6.1f}  "
        f"p99 {percentile(latencies, 0.99):6.1f} ms  "
        f"halod ms {statistics.fmean(device_ms) if device_ms else float('nan'):5.1f}  "
        f"requests {len(latencies)}" + (f"  errors {errors}" if errors else ""),
        flush=True,
    )


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--image", default=os.path.join(here, "../../crates/halo-vision/tests/data/bus.jpg"))
    p.add_argument("--route", default="detect", help="detect, pose, faces, embed or classify")
    p.add_argument("--model", default=None)
    p.add_argument("--clients", default="1,6,12", help="comma-separated concurrency levels")
    p.add_argument("--seconds", type=float, default=10.0, help="per level")
    p.add_argument("--batch", type=int, default=1, help="images per request (\"images\" array when > 1)")
    a = p.parse_args()

    url, token = settings()
    with open(a.image, "rb") as f:
        image = base64.b64encode(f.read()).decode()
    req: dict = {"images": [image] * a.batch} if a.batch > 1 else {"image": image}
    if a.model:
        req["model"] = a.model
    body = json.dumps(req).encode()
    path = f"/halo/vision/{a.route}"
    print(f"{url}{path}  image {os.path.basename(a.image)} ({len(image) * 3 // 4 // 1024} KB)  batch {a.batch}")
    # One request first, so a model load does not count.
    run_level(url, token, path, body, 1, 0.1, a.batch)
    for clients in (int(c) for c in a.clients.split(",")):
        run_level(url, token, path, body, clients, a.seconds, a.batch)


if __name__ == "__main__":
    sys.exit(main())
