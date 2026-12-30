#!/usr/bin/env python3
"""Build fetch plans for the Pangu lineage case.

- PLAN A (plan_full.json): full snapshots of Qwen2.5-14B (reference/anchor),
  Qwen2.5-14B-Instruct (endpoint), and the four frozen witnesses
  (deepcogito, OpenMath-Nemotron, arcee Virtuoso, legml fp32).
- PLAN S (plan_subject_ranged.json): the Pangu subject at pinned rev, byte
  windows only for attention q/k/v/o (weight+bias), all layernorm/norm
  weights, embed_tokens, lm_head, shared_expert_*, mlp.gate.weight,
  router_scale, and ALL routed experts, plus full small files
  (index/config/tokenizer/code).

Shard tensor offsets come from the safetensors headers fetched via Range
GETs (8-byte length prefix + JSON header); windows are
[8 + header_len + begin, 8 + header_len + end).

Sizes and verification hashes come from the Hub ?blobs=true tree API:
lfs.oid (sha256) for LFS files, git blob oid (sha1) for small files.

Output plans are consumed by fetch_tool.py; a size summary is printed per
plan and stored inside the plan as {"_summary": ...} on each repo entry.
"""

import json
import os
import re
import struct
import time
from pathlib import Path

import requests

WAVE0 = Path(".scratch/pangu/wave0")
WAVE1 = Path(".scratch/pangu/wave1")
STORE = Path(".scratch/pangu/store")

HF_TOKEN = os.environ.get("HF_TOKEN") or (Path.home() / ".hf_token").read_text().strip()
SESSION = requests.Session()
SESSION.headers["Authorization"] = f"Bearer {HF_TOKEN}"
SESSION.headers["User-Agent"] = "pangu-lineage-buildplan/1.0"

SUBJECT_REPO = "IntervitensInc/pangu-pro-moe-model"
SUBJECT_REV = "de0cda650ed01675fbe689f9a525b6a8767981d5"

PLAN_A_REPOS = [
    ("Qwen/Qwen2.5-14B", "97e1e76335b7017d8f67c08a19d103c0504298c9"),
    ("Qwen/Qwen2.5-14B-Instruct", "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"),
    ("deepcogito/cogito-v1-preview-qwen-14B", "b5a6c9ab8fc8e5bc786ae88f66af479096367566"),
    ("nvidia/OpenMath-Nemotron-14B-Kaggle", "735d7fa01ed91486891fa10e27bdfe1085040071"),
    ("arcee-ai/Virtuoso-Small-v2", "b1e0c424683cae4032aed31f43aa0cbda5255efb"),
    ("legmlai/legml-v0.1", "8ede36da64eb65c83518ec396ba99520aefc6398"),
]

# weight shards + config/tokenizer/index/code; never README/media, never GGUF
SMALL_KEEP_PAT = re.compile(
    r"\.(json|txt|model|py|jinja)$|"
    r"^model\.safetensors\.index\.json$|"
    r"^tokenizer\.?$"
)
SMALL_SKIP_PAT = re.compile(
    r"\.(safetensors|bin|pt|pth|gguf|h5|onnx|msgpack|png|jpg|jpeg|webp|gif|md)$|^\.|^README|^LICENSE"
)

# subject ranged-tensor inclusion (anchored on the census pattern list)
SUBJECT_INCLUDE = re.compile(
    r"lm_head\.weight$|"
    r"model\.embed_tokens\.weight$|"
    r"model\.norm\.weight$|"
    r"layers\.\d+\.(input_layernorm|post_attention_layernorm)\.weight$|"
    r"layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.(weight|bias)$|"
    r"layers\.\d+\.mlp\.(shared_expert\.(gate|up|down)_proj\.weight|gate\.weight|router_scale)$|"
    r"layers\.\d+\.mlp\.experts\.\d+\.(gate|up|down)_proj\.weight$"
)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def hub_tree(repo, rev):
    out = {}
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev}"
    r = SESSION.get(url, params={"blobs": "true", "recursive": "true"}, timeout=120)
    r.raise_for_status()
    for e in r.json():
        if e.get("type") != "file":
            continue
        out[e["path"]] = {
            "size": e["size"],
            "git_blob_sha1": e["oid"],
            "lfs_sha256": (e.get("lfs") or {}).get("oid"),
        }
    return out


def safetensors_header(repo, rev, fname, size):
    """Parse one shard header via Range GETs. Returns (header_dict, hlen)."""
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{fname}"
    r = SESSION.get(url, headers={"Range": "bytes=0-7"}, timeout=(30, 120))
    r.raise_for_status()
    (hlen,) = struct.unpack("<Q", r.content)
    if hlen > 100_000_000:
        raise RuntimeError(f"implausible header length {hlen} for {fname}")
    got = b""
    while len(got) < hlen:
        r = SESSION.get(
            url,
            headers={"Range": f"bytes={8 + len(got)}-{8 + hlen - 1}"},
            timeout=(30, 120),
        )
        r.raise_for_status()
        if not r.content:
            break
        got += r.content
    hdr = json.loads(got)
    return hdr, hlen


def is_small_keep(path):
    """Small (non-shard) files worth keeping: config/tokenizer/index/code."""
    p = path.split("/")[-1]
    if SMALL_SKIP_PAT.search(p):
        return False
    return bool(SMALL_KEEP_PAT.search(p))


def plan_full_repo(repo, rev, tree):
    files = []
    for name, info in sorted(tree.items()):
        p = name.split("/")[-1]
        if p.endswith(".safetensors"):
            keep = True
        elif SMALL_SKIP_PAT.search(p):
            continue
        else:
            keep = is_small_keep(name)
        if keep:
            files.append(
                {
                    "name": name,
                    "lfs_sha256": info["lfs_sha256"],
                    "git_blob_sha1": info["git_blob_sha1"],
                    "size": info["size"],
                    "verify": "sha256" if info["lfs_sha256"] else "sha1",
                    "ranges": None,
                }
            )
    n_shards = sum(1 for f in files if f["name"].endswith(".safetensors"))
    total = sum(f["size"] for f in files)
    log(f"  {repo}: {len(files)} files ({n_shards} shards), {total / 2**30:.2f} GiB")
    return {
        "repo": repo,
        "revision": rev,
        "files": files,
        "_summary": {
            "n_files": len(files),
            "n_shards": n_shards,
            "bytes": total,
            "GiB": round(total / 2**30, 2),
        },
    }


def plan_subject_ranged(repo, rev, tree):
    index = json.loads((WAVE0 / "pangu_index.json").read_text())
    weight_map = index["weight_map"]
    shards = sorted(set(weight_map.values()))
    # map tensor name -> [shard, [s,e]] absolute windows
    tensor_window = {}
    log(f"  fetching {len(shards)} shard headers for window computation")
    for i, shard in enumerate(shards):
        size = tree[shard]["size"]
        hdr, hlen = safetensors_header(repo, rev, shard, size)
        base = 8 + hlen
        n = 0
        for tname, spec in hdr.items():
            if tname == "__metadata__":
                continue
            if not SUBJECT_INCLUDE.search(tname):
                continue
            b, e = spec["data_offsets"]
            tensor_window[tname] = (shard, base + b, base + e)
            n += 1
        log(f"    {shard} ({i + 1}/{len(shards)}): header {hlen} B, {n} included tensors")

    # group windows per shard, merged where overlapping/adjacent within 1 MiB
    per_shard = {}
    for tname, (shard, s, e) in tensor_window.items():
        per_shard.setdefault(shard, []).append((s, e, tname))

    files = []
    ranged_bytes = 0
    for shard in shards:
        wins = sorted(per_shard.get(shard, []))
        if not wins:
            continue
        merged = []  # [start, end, [tensors]]
        for s, e, tname in wins:
            if merged and s - merged[-1][1] <= 1 * 1024 * 1024:
                merged[-1][1] = max(merged[-1][1], e)
                merged[-1][2].append(tname)
            else:
                merged.append([s, e, [tname]])
        ranges = [[s, e] for s, e, _ in merged]
        rb = sum(e - s for s, e in ranges)
        ranged_bytes += rb
        files.append(
            {
                "name": shard,
                "lfs_sha256": tree[shard]["lfs_sha256"],
                "git_blob_sha1": tree[shard]["git_blob_sha1"],
                "size": tree[shard]["size"],
                "verify": "sha256",
                "ranges": ranges,
            }
        )
        # window->tensor sidecar data embedded in the plan for reference
        files[-1]["window_map"] = [{"start": s, "end": e, "tensors": ts} for s, e, ts in merged]
    # full small files (index/config/tokenizer/code)
    n_small = 0
    small_bytes = 0
    for name, info in sorted(tree.items()):
        if name in weight_map.values() or not is_small_keep(name):
            continue
        if info["size"] > 64 * 1024 * 1024:
            continue  # safety: no huge non-shard file expected
        files.append(
            {
                "name": name,
                "lfs_sha256": info["lfs_sha256"],
                "git_blob_sha1": info["git_blob_sha1"],
                "size": info["size"],
                "verify": "sha256" if info["lfs_sha256"] else "sha1",
                "ranges": None,
            }
        )
        n_small += 1
        small_bytes += info["size"]

    n_tensors = len(tensor_window)
    log(
        f"  subject: {n_tensors} tensors across {len(shards)} shards -> "
        f"{ranged_bytes / 2**30:.2f} GiB ranged + {n_small} small files "
        f"({small_bytes / 2**20:.1f} MiB)"
    )
    return {
        "repo": repo,
        "revision": rev,
        "files": files,
        "_summary": {
            "n_tensors": n_tensors,
            "n_shards_touched": len(per_shard),
            "n_range_files": sum(1 for f in files if f.get("ranges")),
            "ranged_bytes": ranged_bytes,
            "ranged_GiB": round(ranged_bytes / 2**30, 2),
            "n_small_files": n_small,
            "small_bytes": small_bytes,
            "sparse_stored_bytes": sum(tree[s]["size"] for s in per_shard),
        },
    }


def write_plan(path, entries):
    total = 0
    for e in entries:
        s = e["_summary"]
        total += s.get("bytes") or (s.get("ranged_bytes", 0) + s.get("small_bytes", 0))
    Path(path).write_text(json.dumps(entries, indent=1))
    log(f"wrote {path}: {len(entries)} repos, {total / 2**30:.2f} GiB total")


def main():
    WAVE1.mkdir(parents=True, exist_ok=True)
    log("PLAN A (full snapshots)")
    plan_a = []
    for repo, rev in PLAN_A_REPOS:
        tree = hub_tree(repo, rev)
        plan_a.append(plan_full_repo(repo, rev, tree))
    write_plan(WAVE1 / "plan_full.json", plan_a)

    log("PLAN S (subject ranged)")
    tree = hub_tree(SUBJECT_REPO, SUBJECT_REV)
    plan_s = [plan_subject_ranged(SUBJECT_REPO, SUBJECT_REV, tree)]
    write_plan(WAVE1 / "plan_subject_ranged.json", plan_s)

    # final summary
    print("\n=== PLAN A summary ===")
    for e in plan_a:
        s = e["_summary"]
        print(f"  {e['repo']}: {s['n_files']} files, {s['n_shards']} shards, {s['GiB']} GiB")
    print(f"  TOTAL: {sum(e['_summary']['GiB'] for e in plan_a):.2f} GiB")
    s = plan_s[0]["_summary"]
    print("\n=== PLAN S summary ===")
    print(
        f"  {SUBJECT_REPO}: {s['n_tensors']} tensors, {s['n_range_files']} ranged shards, "
        f"{s['ranged_GiB']} GiB ranged bytes, {s['n_small_files']} small files "
        f"({s['small_bytes'] / 2**20:.1f} MiB); sparse footprint {s['sparse_stored_bytes'] / 2**30:.1f} GiB"
    )


if __name__ == "__main__":
    main()
