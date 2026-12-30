#!/usr/bin/env python3
"""Build the wave5 full-expert-coverage fetch plan (plan_subject_experts_rest.json).

Reuses the wave1 build_plan machinery (hub tree, safetensors headers, window
merging) to compute the byte ranges for the routed-expert tensors
(mlp.experts.*.gate/up/down_proj.weight) of the 42 subject layers whose expert
tensors are NOT yet on disk, minus the ranges already present in the store's
per-window-verified sparse shards.

Constraint: wave1 code is frozen. build_plan.plan_subject_ranged() is
parameterless and hardcodes SUBJECT_INCLUDE; this importer reaches into the
same machinery (hub_tree, safetensors_header) rather than modifying anything.

Output plan is a standard fetch_tool plan for the subject repo@rev whose
entries are the 29 shards, each with only the MISSING windows (existing
windows already verified in the main store are excluded).

Run from the repo root: uv run --with requests python build_plan_rest.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / ".scratch/pangu/wave1"))
sys.path.insert(0, str(REPO_ROOT / ".scratch/pangu/wave1/extract"))

import build_plan as BP  # noqa: E402  (wave1 machinery, read-only)

WAVE5 = REPO_ROOT / ".scratch/pangu/wave5"
BLOB_DIR = (
    REPO_ROOT
    / ".scratch/pangu/store/blobs/IntervitensInc__pangu-pro-moe-model__de0cda650ed01675fbe689f9a525b6a8767981d5"
)

# routed-expert tensors of the 42 layers not on disk
MISSING_LAYERS = [L for L in range(48) if L not in (0, 1, 23, 24, 46, 47)]
EXPERT_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")


def log(msg):
    BP.log(msg)


def main() -> None:
    log(f"missing layers ({len(MISSING_LAYERS)}): {MISSING_LAYERS[0]}..{MISSING_LAYERS[-1]}")
    tree = BP.hub_tree(BP.SUBJECT_REPO, BP.SUBJECT_REV)

    index = json.loads((BP.WAVE0 / "pangu_index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    log(f"  fetching {len(shards)} shard headers via {BP.__name__}.safetensors_header")
    per_shard = {}  # shard -> [(start, end, [tensor names])]
    n_tensors = 0
    for i, shard in enumerate(shards):
        size = tree[shard]["size"]
        hdr, hlen = BP.safetensors_header(BP.SUBJECT_REPO, BP.SUBJECT_REV, shard, size)
        base = 8 + hlen
        wins = []
        for tname, spec in hdr.items():
            if tname == "__metadata__":
                continue
            m = EXPERT_RE.match(tname)
            if not m or int(m.group(1)) not in MISSING_LAYERS:
                continue
            b, e = spec["data_offsets"]
            wins.append((base + b, base + e, tname))
            n_tensors += 1
        log(
            f"    {shard} ({i + 1}/{len(shards)}): header {hlen} B, {len(wins)} missing expert tensors"
        )
        if wins:
            per_shard[shard] = wins

    # window merging (same rule as wave1: merge when gap <= 1 MiB)
    files = []
    missing_bytes = 0
    merged_map = {}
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
        merged_map[shard] = merged
        missing_bytes += sum(e - s for s, e, _ in merged)

    # subtract what the main store already holds (verified windows in sidecars)
    def windows_of(shard: str):
        meta = json.loads((BLOB_DIR / f"{shard}.windows.json").read_text())
        return [(w["start"], w["end"]) for w in meta["windows"]]

    files = []
    new_bytes = 0
    n_new_shards = 0
    for shard in shards:
        if shard not in merged_map:
            continue
        have = windows_of(shard)
        # missing spans = merged want-list minus union(have)
        new_ranges = []
        new_tensors = []
        for s, e, ts in merged_map[shard]:
            segs = subtract([(s, e)], have)
            if segs:
                new_ranges.extend(segs)
                new_tensors.extend(ts)
        if not new_ranges:
            continue
        n_new_shards += 1
        new_bytes += sum(e - s for s, e in new_ranges)
        files.append(
            {
                "name": shard,
                "lfs_sha256": tree[shard]["lfs_sha256"],
                "git_blob_sha1": tree[shard]["git_blob_sha1"],
                "size": tree[shard]["size"],
                "verify": "sha256",
                "ranges": new_ranges,
            }
        )
        files[-1]["window_map"] = [
            {"start": s, "end": e, "tensors": ts}
            for s, e, ts in merged_map[shard]
            if (s, e) not in have
        ]

    total_new = new_bytes
    log(
        f"subject experts-rest: {n_tensors} tensors across {len(shards)} shards -> "
        f"{n_new_shards} shards with new ranges, {total_new / 2**30:.2f} GiB new bytes "
        f"(raw missing-window bytes before subtraction: {missing_bytes / 2**30:.2f} GiB)"
    )

    entry = {
        "repo": BP.SUBJECT_REPO,
        "revision": BP.SUBJECT_REV,
        "files": files,
        "_summary": {
            "n_tensors": n_tensors,
            "n_shards_touched": n_new_shards,
            "n_range_files": len(files),
            "ranged_bytes": total_new,
            "ranged_GiB": round(total_new / 2**30, 2),
            "layers": MISSING_LAYERS,
        },
    }
    out = WAVE5 / "plan_subject_experts_rest.json"
    out.write_text(json.dumps([entry], indent=1))
    print(f"PLAN BYTES: {total_new} ({total_new / 2**30:.2f} GiB)")
    print(f"wrote {out}")


def subtract(want, have):
    """want - have (both lists of (s,e) half-open, sorted/disjoint)."""
    out = []
    for s, e in want:
        cur = [(s, e)]
        for hs, he in have:
            nxt = []
            for a, b in cur:
                if he <= a or hs >= b:
                    nxt.append((a, b))
                else:
                    if a < hs:
                        nxt.append((a, hs))
                    if he < b:
                        nxt.append((he, b))
            cur = nxt
        out.extend(cur)
    return out


if __name__ == "__main__":
    main()
