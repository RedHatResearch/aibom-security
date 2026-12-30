"""Controls for the q_norm/k_norm cosine anomaly.

1. Cross-model same-layer cos (Bilge vs Qwen3-8B-Base) — the observed signal.
2. Cross-model different-layer cos — empirical null (are these vectors low-dim?).
3. Within-model cross-layer cos — intrinsic structure.
4. Same statistic on a known Qwen3-8B finetune (EleutherAI/qwen3-8b-djinnsdf-dolci) vs Qwen3-8B-Base — same-lineage anchor.
5. Participation ratio of q_norm/k_norm vectors (effective dimensionality).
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


def read_tensor(repo, fn, name):
    n, h = header(repo, fn)
    s, e = h[name]["data_offsets"]
    b = range_read(f"https://huggingface.co/{repo}/resolve/main/{fn}", 8 + n + s, 8 + n + e)
    a = np.frombuffer(b, dtype=np.uint16).astype(np.uint32)
    return (a << 16).view(np.float32)


def files_for(repo):
    import urllib.request as ur

    with ur.urlopen(f"https://huggingface.co/api/models/{repo}") as r:
        meta = json.load(r)
    return [s["rfilename"] for s in meta["siblings"] if s["rfilename"].endswith(".safetensors")]


def load_qk_norms(repo):
    files = files_for(repo)
    loc = {}
    for fn in files:
        _, h = header(repo, fn)
        for name in h:
            if "q_norm" in name or "k_norm" in name:
                loc[name] = fn
    out = {}

    def fetch(name):
        return name, read_tensor(repo, loc[name], name)

    with ThreadPoolExecutor(max_workers=16) as ex:
        for name, v in ex.map(fetch, sorted(loc)):
            out[name] = v
    return out


def centered(v):
    return v - v.mean()


def cos(a, b):
    ca, cb = centered(a), centered(b)
    return float(ca @ cb / (np.linalg.norm(ca) * np.linalg.norm(cb) + 1e-12))


REPOS = {
    "bilge": "BILGEM-AI/Bilge-9B-base",
    "qwen_base": "Qwen/Qwen3-8B-Base",
    "qwen_ft": "EleutherAI/qwen3-8b-djinnsdf-dolci",
}

data = {k: load_qk_norms(v) for k, v in REPOS.items()}

for kind in ["q_norm", "k_norm"]:
    names = sorted(n for n in data["bilge"] if kind in n)
    # 1. same-layer cross-model
    same_bq = [cos(data["bilge"][n], data["qwen_base"][n]) for n in names]
    # 2. cross-layer cross-model null: all pairs different layers
    null = []
    for n1 in names:
        for n2 in names:
            if n1 != n2:
                null.append(cos(data["bilge"][n1], data["qwen_base"][n2]))
    # 3. within-model cross-layer
    within = []
    bn = names
    for n1 in bn:
        for n2 in bn:
            if n1 != n2:
                within.append(cos(data["bilge"][n1], data["bilge"][n2]))
    # 4. same-lineage anchor: finetune vs base, same layer
    same_ft = [cos(data["qwen_ft"][n], data["qwen_base"][n]) for n in names]
    # 5. participation ratio of bilge vectors
    prs = []
    for n in names:
        v = centered(data["bilge"][n])
        c = np.outer(v, v) / 128
        ev = np.linalg.eigvalsh(c)
        prs.append(float(ev.sum() ** 2 / (ev**2).sum()))
    print(f"== {kind} ==")
    print(
        f"  same-layer Bilge-vs-QwenBase : mean {statistics.mean(same_bq):+.3f} max {max(same_bq):+.3f}"
    )
    print(
        f"  cross-layer null (Bilge×Base): mean {statistics.mean(null):+.3f} p99 {np.percentile(null, 99):+.3f} max {max(null):+.3f}"
    )
    print(
        f"  within-Bilge cross-layer     : mean {statistics.mean(within):+.3f} max {max(within):+.3f}"
    )
    print(
        f"  same-layer FTanchor-vs-Base  : mean {statistics.mean(same_ft):+.3f} min {min(same_ft):+.3f}"
    )
    print(f"  participation ratio (Bilge)  : mean {statistics.mean(prs):.1f} of 128")
    print()
