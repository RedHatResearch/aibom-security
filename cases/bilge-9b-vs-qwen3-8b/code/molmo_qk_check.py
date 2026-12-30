"""Molmo3-8B q/k_norm spot-check vs Qwen3-8B-Base and Bilge-9B-base.

Tests: (a) does Molmo3-8B's language tower show same-layer cos ~1 vs Qwen3-8B-Base
(anchoring its claimed Qwen3-8B initialization), and (b) what does an independent
third-party Qwen3-8B descendant look like on the Bilge comparison.
"""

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


def files_for(repo):
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}") as r:
        meta = json.load(r)
    return [s["rfilename"] for s in meta["siblings"] if s["rfilename"].endswith(".safetensors")]


def read_tensor(repo, fn, name):
    n, h = header(repo, fn)
    s, e = h[name]["data_offsets"]
    b = range_read(f"https://huggingface.co/{repo}/resolve/main/{fn}", 8 + n + s, 8 + n + e)
    if h[name]["dtype"] == "BF16":
        a = np.frombuffer(b, dtype=np.uint16).astype(np.uint32)
        return (a << 16).view(np.float32)
    if h[name]["dtype"] == "F32":
        return np.frombuffer(b, dtype=np.float32).copy()
    raise ValueError(h[name]["dtype"])


def load_norms(repo, pattern="norm"):
    loc = {}
    for fn in files_for(repo):
        _, h = header(repo, fn)
        for name in h:
            if pattern in name:
                loc[name] = fn
    out = {}

    def fetch(item):
        name, fn = item
        return name, read_tensor(repo, fn, name)

    with ThreadPoolExecutor(max_workers=16) as ex:
        for name, v in ex.map(fetch, sorted(loc.items())):
            out[name] = v
    return out


def centered(v):
    return v - v.mean()


def cos(a, b):
    ca, cb = centered(a), centered(b)
    return float(ca @ cb / (np.linalg.norm(ca) * np.linalg.norm(cb) + 1e-12))


molmo = load_norms("allenai/Molmo3-8B")
qwen = load_norms("Qwen/Qwen3-8B-Base")
bilge = load_norms("BILGEM-AI/Bilge-9B-base")


# map molmo names to qwen names: model.transformer.blocks.N.q_norm -> model.layers.N.self_attn.q_norm.weight
def m2q(name):
    parts = name.split(".")
    return f"model.layers.{parts[3]}.self_attn.{parts[4]}.weight"


molmo_qk = {
    n: v for n, v in molmo.items() if n.endswith("q_norm.weight") or n.endswith("k_norm.weight")
}
print("molmo q/k norms found:", len(molmo_qk))

same_mq, same_mb = [], []
per_layer = []
for n, v in molmo_qk.items():
    qn = m2q(n)
    if qn in qwen and qn in bilge:
        c_q = cos(v, qwen[qn])
        c_b = cos(v, bilge[qn])
        same_mq.append(c_q)
        same_mb.append(c_b)
        per_layer.append((qn, c_q, c_b))

print(
    f"Molmo3-8B vs Qwen3-8B-Base (same layer): mean {statistics.mean(same_mq):+.4f} min {min(same_mq):+.4f} max {max(same_mq):+.4f}"
)
print(
    f"Molmo3-8B vs Bilge-9B-base   (same layer): mean {statistics.mean(same_mb):+.4f} min {min(same_mb):+.4f} max {max(same_mb):+.4f}"
)
print("sample (layer, Molmo-vs-Qwen, Molmo-vs-Bilge):")
for qn, cq, cb in per_layer[:8] + per_layer[-4:]:
    L = qn.split(".")[2]
    print(f"  L{L}: {cq:+.4f}  {cb:+.4f}")
json.dump(per_layer, open("/tmp/molmo_qk.json", "w"))
