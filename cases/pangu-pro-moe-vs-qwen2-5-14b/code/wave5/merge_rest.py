#!/usr/bin/env python3
"""Merge the wave5 experts-rest staged ranged downloads into the main sparse
subject shards and rewrite the per-window sidecars.

Runs after fetch_tool completes plan_subject_experts_rest.json into the staging
blob root (.scratch/pangu/store/blobs_wave5_rest, reached via the fetch_rest_cwd
symlink). For every staged shard:

  * re-verify each staged window's sha256 against its sidecar (local-corruption
    check; the sidecar sha was computed by fetch_tool at download time)
  * pwrite the verified bytes into the main sparse shard at the same offsets
  * atomically rewrite the main .windows.json sidecar: preserved existing
    verified windows + the new windows (per-window sha256 kept), with
    downloaded_bytes updated and a merge note
  * delete the staged sparse copy + its sidecar (returns disk space; the
    merged main copy holds the same verified bytes)

Then verify that every routed-expert tensor span of the 42 rest layers lies
inside a single recorded window of its main shard (the same containment check
blobs.open_tensor performs), and write a merge summary report to
store/reports/experts_rest_fetch.json (+ .sha256 sidecar).

Idempotence: re-running re-writes the same bytes at the same offsets; the
staged copy is removed only after the new main sidecar is in place.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
WAVE5 = REPO_ROOT / ".scratch/pangu/wave5"
STORE = REPO_ROOT / ".scratch/pangu/store"
MAIN = STORE / "blobs/IntervitensInc__pangu-pro-moe-model__de0cda650ed01675fbe689f9a525b6a8767981d5"
STAGE = (
    STORE
    / "blobs_wave5_rest/IntervitensInc__pangu-pro-moe-model__de0cda650ed01675fbe689f9a525b6a8767981d5"
)
REPORTS = STORE / "reports"
CHUNK = 8 * 1024 * 1024

sys.path.insert(0, str(REPO_ROOT / ".scratch/pangu/wave1/extract"))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file_span(path: Path, start: int, end: int) -> str:
    hsh = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(start)
        remain = end - start
        while remain:
            b = f.read(min(CHUNK, remain))
            if not b:
                raise RuntimeError(f"short read {path}@{start}+{end - start - remain}")
            hsh.update(b)
            remain -= len(b)
    return hsh.hexdigest()


def merge_shard(shard: str) -> dict:
    stage_file = STAGE / shard
    stage_meta = json.loads((Path(str(stage_file) + ".windows.json")).read_text())
    main_file = MAIN / shard
    main_meta = json.loads((Path(str(main_file) + ".windows.json")).read_text())

    t0 = time.time()
    got = 0
    new_windows = []
    fd = os.open(str(main_file), os.O_WRONLY)
    try:
        for w in stage_meta["windows"]:
            s, e = w["start"], w["end"]
            actual = sha256_file_span(stage_file, s, e)
            if actual != w["sha256"]:
                raise RuntimeError(
                    f"{shard} window [{s},{e}): staged sha {actual} != sidecar {w['sha256']}"
                )
            # stream verified bytes into the main sparse file
            with open(stage_file, "rb") as f:
                f.seek(s)
                remain = e - s
                off = s
                while remain:
                    b = f.read(min(CHUNK, remain))
                    if not b:
                        raise RuntimeError(f"short read {shard}@{off}")
                    os.pwrite(fd, b, off)
                    off += len(b)
                    remain -= len(b)
                    got += len(b)
            new_windows.append({"start": s, "end": e, "sha256": w["sha256"], "bytes": e - s})
    finally:
        os.close(fd)

    # merged sidecar: existing verified windows + the new ones, sorted
    merged = sorted(main_meta["windows"] + new_windows, key=lambda w: w["start"])
    out_meta = dict(main_meta)
    out_meta["windows"] = merged
    out_meta["downloaded_bytes"] = int(main_meta["downloaded_bytes"]) + got
    out_meta["merged_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out_meta["merge_note"] = (
        "wave5 experts-rest merge: routed-expert windows for layers 2..45 "
        "absent 0,1,23,24,46,47 appended from the staged verified ranged fetch "
        "(plan_subject_experts_rest.json); per-window sha256 of the new windows "
        "re-verified against the staged bytes at merge time"
    )
    tmp = Path(str(main_file) + ".windows.json.tmp")
    tmp.write_text(json.dumps(out_meta, indent=1))
    os.replace(tmp, Path(str(main_file) + ".windows.json"))

    # staged copy no longer needed: same verified bytes now live in the main file
    Path(str(stage_file) + ".windows.json").unlink()
    stage_file.unlink()

    dt = time.time() - t0
    log(f"  {shard}: merged {got / 2**20:.1f} MiB ({len(new_windows)} windows) in {dt:.0f}s")
    return {"shard": shard, "new_bytes": got, "n_new_windows": len(new_windows)}


def verify_coverage() -> dict:
    """Every rest-layer expert tensor span must sit inside one recorded window."""
    plan = json.loads((WAVE5 / "plan_subject_experts_rest.json").read_text())
    layers = plan[0]["_summary"]["layers"]
    import re

    pat = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")
    n_ok = 0
    problems = []
    for shard_file in sorted(MAIN.glob("*.safetensors")):
        header_doc = json.loads(Path(str(shard_file) + ".header.json").read_text())
        header, data_start = header_doc["header"], header_doc["data_start"]
        windows = [
            (w["start"], w["end"])
            for w in json.loads(Path(str(shard_file) + ".windows.json").read_text())["windows"]
        ]
        for tname, spec in header.items():
            m = pat.match(tname)
            if not m or int(m.group(1)) not in layers:
                continue
            b, e = spec["data_offsets"]
            a0, a1 = data_start + b, data_start + e
            if not any(s <= a0 and a1 <= t for s, t in windows):
                problems.append(f"{tname} [{a0},{a1}) in {shard_file.name}")
            n_ok += 1
    log(f"  coverage check: {n_ok} rest-layer expert tensors checked, {len(problems)} problems")
    return {"n_tensors_checked": n_ok, "problems": problems}


def main() -> int:
    plan = json.loads((WAVE5 / "plan_subject_experts_rest.json").read_text())
    shards = [f["name"] for f in plan[0]["files"]]
    log(f"merging {len(shards)} staged shards into the main sparse store")
    per_shard = []
    for s in shards:
        per_shard.append(merge_shard(s))
    cov = verify_coverage()
    if cov["problems"]:
        for p in cov["problems"][:20]:
            log(f"  PROBLEM {p}")
        log(
            "FATAL: coverage problems; main sidecars updated but staged copies already removed for merged shards"
        )
        return 4

    total = sum(r["new_bytes"] for r in per_shard)
    out = {
        "schema": "pangu-experts-rest-merge-1",
        "node": "wave5-expert-full-coverage",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plan": "wave5/plan_subject_experts_rest.json",
        "plan_bytes": plan[0]["_summary"]["ranged_bytes"],
        "layers": plan[0]["_summary"]["layers"],
        "merged_bytes": total,
        "n_shards": len(shards),
        "per_shard": per_shard,
        "verification": "staged per-window sha256 re-verified at merge; coverage: every rest-layer expert tensor span inside one recorded window",
        "coverage_check": {
            "n_tensors_checked": cov["n_tensors_checked"],
            "problems": cov["problems"],
        },
    }
    dest = REPORTS / "experts_rest_fetch.json"
    dest.write_text(json.dumps(out, indent=1))
    hsh = hashlib.sha256(dest.read_bytes()).hexdigest()
    (REPORTS / "experts_rest_fetch.json.sha256").write_text(f"{hsh}  experts_rest_fetch.json\n")
    log(
        f"merge complete: {total} bytes into {len(shards)} shards; report {dest.name} sha256 {hsh[:16]}…"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
