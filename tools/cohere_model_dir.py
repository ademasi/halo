#!/usr/bin/env python3
"""Build a halod model directory for Cohere Transcribe 2.0 Nano from a cohere-hailo end-to-end bundle.

The bundle holds the nets (nets/NAME.hef + nets/NAME.json, the DFC build's ONNX <-> HEF stream map) and assets/
(tables.npz: emb, cos, sin; nat_host.npz: enc_scale, ck; mel_filters.npy; stream_scale.npy; prompts.json;
tokenizer.json) plus the decoder's prompt-prefix constants (an npz with k, v [P, layers, width] and ids [P]).

usage: cohere_model_dir.py BUNDLE OUT --nets front,blockA,...,tail --decoder dec --prefix assets/prefix.npz
                           [--fix 60] [--model NAME] [--link]

--nets: the front end first, then the encoder block nets in order; the last one outputs enc_in and ms and its json
holds ["tail"]["khead"]. --link symlinks the HEFs instead of copying them. Writes OUT/cohere.json, OUT/nets/*.hef
and the tables as raw little-endian files (docs/cohere-transcribe.md). Needs numpy."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

EPS = 2.44140625e-10  # the decoder's rms eps, as the reference host code uses it

ap = argparse.ArgumentParser()
ap.add_argument("bundle", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--nets", required=True)
ap.add_argument("--decoder", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--fix", type=float, default=60.0)
ap.add_argument("--model", default="cohere-transcribe-2-nano")
ap.add_argument("--prompts", default="verbatim", help="prompt set of assets/prompts.json")
ap.add_argument("--eos", type=int, default=3)
ap.add_argument("--link", action="store_true")
args = ap.parse_args()

B, O = args.bundle, args.out
A = B / "assets"
(O / "nets").mkdir(parents=True, exist_ok=True)


def short(n: str) -> str:
    return n.split("/")[-1]


def net(name: str) -> dict:
    info = json.loads((B / "nets" / f"{name}.json").read_text())
    by_onnx = {i["onnx"]: i["hn"] for i in info["inputs"]}
    out_by_onnx = {v: k for k, v in info["output_map"].items()}
    src, dst = (B / "nets" / f"{name}.hef").resolve(), O / "nets" / f"{name}.hef"
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if args.link:
        os.symlink(src, dst)
    else:
        shutil.copyfile(src, dst)
    return {
        "hef": f"nets/{name}.hef",
        "inputs": [{"name": o["name"], "stream": by_onnx[o["name"]], "shape": o["shape"]} for o in info["onnx_inputs"]],
        "outputs": [{"name": o["name"], "stream": out_by_onnx[o["name"]], "shape": o["shape"]}
                    for o in info["onnx_outputs"]],
    }


def put(fname: str, a) -> str:
    np.ascontiguousarray(a).tofile(O / fname)
    return fname


names = args.nets.split(",")
front, blocks = net(names[0]), [net(n) for n in names[1:]]
decoder = net(args.decoder)
khead = json.loads((B / "nets" / f"{names[-1]}.json").read_text())["tail"]["khead"]

t = np.load(A / "tables.npz")
emb = t["emb"].astype(np.float32)
# the smallest dtype that holds the table exactly
if np.array_equal(emb.astype(np.float16).astype(np.float32), emb):
    dtype, emb_file = "f16", put("embed.f16", emb.astype(np.float16))
elif np.array_equal((emb.view(np.uint32) & 0xFFFF0000).view(np.float32), emb):
    dtype, emb_file = "bf16", put("embed.bf16", (emb.view(np.uint32) >> 16).astype(np.uint16))
else:
    dtype, emb_file = "f32", put("embed.f32", emb)
# tok_n = tok / rms, computed exactly as the reference does (float32, numpy's pairwise mean)
rms = np.sqrt((emb ** 2).mean(-1, keepdims=True) + EPS).astype(np.float32).reshape(-1)
nh = np.load(A / "nat_host.npz")
pre = np.load(B / args.prefix)
prompts = json.loads((A / "prompts.json").read_text())[args.prompts]
shutil.copyfile(A / "tokenizer.json", O / "tokenizer.json")

manifest = {
    "model": args.model,
    "eos": args.eos,
    "prompts": {k: [int(i) for i in v] for k, v in prompts.items()},
    "front": front,
    "blocks": blocks,
    "decoder": decoder,
    "tail": {"khead": [float(v) for v in khead], "fix": args.fix},
    "prefix": {"ids": [int(i) for i in pre["ids"]], "k": put("prefix_k.f32", pre["k"].astype(np.float32)),
               "v": put("prefix_v.f32", pre["v"].astype(np.float32))},
    "stream_scale": put("stream_scale.f32", np.load(A / "stream_scale.npy").astype(np.float32)),
    "enc_scale": put("enc_scale.f32", nh["enc_scale"].astype(np.float32)),
    "ck": put("ck.f32", nh["ck"].astype(np.float32)),
    "embed": emb_file,
    "embed_dtype": dtype,
    "embed_rms": put("embed_rms.f32", rms),
    "rope": put("rope.f32", np.concatenate([t["cos"].astype(np.float32).ravel(), t["sin"].astype(np.float32).ravel()])),
    "mel_filters": put("mel.f32", np.load(A / "mel_filters.npy").astype(np.float32)),
    "tokenizer": "tokenizer.json",
}
(O / "cohere.json").write_text(json.dumps(manifest, indent=1))
size = sum(f.stat().st_size for f in O.rglob("*") if f.is_file())
print(f"{O / 'cohere.json'}: {1 + len(blocks)} encoder nets + decoder, embed {dtype}, {size / 1e6:.0f} MB")
