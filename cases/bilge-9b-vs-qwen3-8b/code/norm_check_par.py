"""Range-read norm tensors from Bilge-9B-base and Qwen3-8B-Base; byte-identity + centered cosine.

Parallel version: concurrent range reads via ThreadPoolExecutor.
"""

import hashlib
import json
import os
import statistics
import struct
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def range_read(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


_hlen = {}


def header(repo, fn):
    if (repo, fn) not in _hlen:
        url = f"https://huggingface.co/{repo}/resolve/main/{fn}"
        n = struct.unpack("<Q", range_read(url, 0, 8))[0]
        _hlen[(repo, fn)] = (n, json.loads(range_read(url, 8, 8 + n)))
    return _hlen[(repo, fn)]


def read_tensor(repo, fn, name):
    n, h = header(repo, fn)
    s, e = h[name]["data_offsets"]
    return range_read(f"https://huggingface.co/{repo}/resolve/main/{fn}", 8 + n + s, 8 + n + e), h[
        name
    ]["dtype"]


def to_f32(b, dtype):
    if dtype == "F32":
        return np.frombuffer(b, dtype=np.float32).astype(np.float32)
    if dtype == "BF16":
        a = np.frombuffer(b, dtype=np.uint16).astype(np.uint32)
        return (a << 16).view(np.float32)
    if dtype == "F16":
        return np.frombuffer(b, dtype=np.float16).astype(np.float32)
    raise ValueError(dtype)


BILGE = ("BILGEM-AI/Bilge-9B-base", "model.safetensors")
qwen_files = [f"model-{i:05d}-of-00005.safetensors" for i in range(1, 6)]
qwen_loc = {}
for fn in qwen_files:
    _, h = header("Qwen/Qwen3-8B-Base", fn)
    for name in h:
        if name != "__metadata__":
            qwen_loc[name] = fn

_, bh = header(*BILGE)
names = sorted(n for n in bh if "norm" in n)
print("norm tensors:", len(names), flush=True)

bilge_bytes = {}
qwen_bytes = {}


def fetch_pair(name):
    qfn = qwen_loc[name]
    bb, bdt = read_tensor(*BILGE, name)
    qb, qdt = read_tensor("Qwen/Qwen3-8B-Base", qfn, name)
    return name, bb, bdt, qb, qdt


identical, cos_stats = [], []
with ThreadPoolExecutor(max_workers=16) as ex:
    for name, bb, bdt, qb, qdt in ex.map(fetch_pair, names):
        assert bdt == qdt, (name, bdt, qdt)
        if hashlib.sha256(bb).digest() == hashlib.sha256(qb).digest():
            identical.append(name)
        a, b = to_f32(bb, bdt), to_f32(qb, qdt)
        ca, cb = a - a.mean(), b - b.mean()
        cos = float(ca @ cb / (np.linalg.norm(ca) * np.linalg.norm(cb) + 1e-12))
        cos_stats.append((name, cos, bdt))

cvals = [c for _, c, _ in cos_stats]
print(f"byte-identical norm tensors: {len(identical)}/{len(names)}")
if identical:
    print("IDENTICAL:", identical)
print(
    f"centered cosine: mean {statistics.mean(cvals):+.4f} "
    f"median {statistics.median(cvals):+.4f} min {min(cvals):+.4f} max {max(cvals):+.4f}"
)
print("top |cos| tensors:")
for n, c, d in sorted(cos_stats, key=lambda x: -abs(x[1]))[:10]:
    print(f"  {n}: {c:+.4f} ({d})")
json.dump({"identical": identical, "cos": cos_stats}, open("/tmp/norm_check.json", "w"), indent=1)
print("saved /tmp/norm_check.json")
