#!/usr/bin/env python3
"""Negative-control plan builder for Llama-4-Scout (negctl). Reuses the frozen
wave1/build_plan.py machinery (hub_tree, safetensors_header, is_small_keep,
write_plan) WITHOUT modifying it.

Scout tensor layout (verified from model.safetensors.index.json at the pinned
rev): language_model.model.layers.N.self_attn.{q,k,v,o}_proj.weight (NO bias
tensors: text_config.attention_bias=false) plus Llama-style RMS norms
(input_layernorm / post_attention_layernorm / model.norm). The vision tower is
out of scope.

Output: .scratch/pangu/wave34/negctl/plan_scout_ranged.json
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / ".scratch/pangu/wave1"))

import build_plan as bp  # noqa: E402

SCOUT_REPO = "meta-llama/Llama-4-Scout-17B-16E"
SCOUT_REV = "14d516bdff6ac06cec40678529222f193386189c"

# Scout include: attention weights (no biases exist) + Llama RMS norms.
SCOUT_INCLUDE = re.compile(
    r"^language_model\.model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$|"
    r"^language_model\.model\.layers\.\d+\.(input_layernorm|post_attention_layernorm)\.weight$|"
    r"^language_model\.model\.norm\.weight$"
)
# NOTE: embed_tokens/lm_head deliberately excluded — the negative control is
# attention-only (~6.04 GB bf16). lm_head/embed are not used by any instrument
# in scope and would add ~4.1 GB for no evidentiary value.


def main():
    tree = bp.hub_tree(SCOUT_REPO, SCOUT_REV)
    index = json.loads(
        (HERE.parent.parent / "store/reports/negctl_scout/model.safetensors.index.json").read_text()
    )
    weight_map = index["weight_map"]
    shards = sorted(set(weight_map.values()))

    tensor_window = {}
    bp.log(f"  fetching {len(shards)} shard headers for window computation")
    for i, shard in enumerate(shards):
        size = tree[shard]["size"]
        hdr, hlen = bp.safetensors_header(SCOUT_REPO, SCOUT_REV, shard, size)
        base = 8 + hlen
        n = 0
        for tname, spec in hdr.items():
            if tname == "__metadata__":
                continue
            if not SCOUT_INCLUDE.search(tname):
                continue
            b, e = spec["data_offsets"]
            tensor_window[tname] = (shard, base + b, base + e)
            n += 1
        bp.log(f"    {shard} ({i + 1}/{len(shards)}): header {hlen} B, {n} included tensors")

    per_shard = {}
    for tname, (shard, s, e) in tensor_window.items():
        per_shard.setdefault(shard, []).append((s, e, tname))

    files = []
    ranged_bytes = 0
    for shard in shards:
        wins = sorted(per_shard.get(shard, []))
        if not wins:
            continue
        merged = []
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
                "window_map": [{"start": s, "end": e, "tensors": ts} for s, e, ts in merged],
            }
        )

    n_small = 0
    small_bytes = 0
    for name, info in sorted(tree.items()):
        if name in weight_map.values() or not bp.is_small_keep(name):
            continue
        if info["size"] > 64 * 1024 * 1024:
            continue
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
    bp.log(
        f"  scout: {n_tensors} tensors across {len(per_shard)} shards -> "
        f"{ranged_bytes / 2**30:.2f} GiB ranged + {n_small} small files "
        f"({small_bytes / 2**20:.1f} MiB)"
    )
    entry = {
        "repo": SCOUT_REPO,
        "revision": SCOUT_REV,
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
            "include_pattern": SCOUT_INCLUDE.pattern,
            "note": "attention weights only (no bias tensors exist: text_config.attention_bias=false); Llama RMS norms included; vision tower excluded",
        },
    }
    out = HERE / "plan_scout_ranged.json"
    bp.write_plan(out, [entry])
    print(json.dumps(entry["_summary"], indent=1))


if __name__ == "__main__":
    main()
