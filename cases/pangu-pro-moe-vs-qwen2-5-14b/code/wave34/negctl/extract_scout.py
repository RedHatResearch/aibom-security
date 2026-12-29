#!/usr/bin/env python3
"""Extract features for the Scout negative control with canonical tensor names.

Uses the frozen extract node's tensor_features() (identical numerics), then
rewrites the feature's `tensor` field and output path to the canonical
`model.layers...` namespace so the unmodified wave34 tensorlock/witness code
reads Scout exactly like a Qwen-shaped checkpoint. Real prefixed name and
the canonical name are both recorded for audit.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT / ".scratch/pangu/wave1/extract"))

import extract_features as ef  # noqa: E402
from negctl_common import (  # noqa: E402
    SCOUT_REPO,
    SCOUT_REV,
    canonical,
    feature_extract_jobs,
)


def work(job):
    """Module-level worker (picklable): one Scout tensor -> canonical feature."""
    args_repo, args_revision, real, canon, role = job
    t0 = time.time()
    feat = ef.tensor_features(real, args_repo, args_revision)
    feat["real_tensor"] = real
    feat["tensor"] = canon
    feat["role"] = ef.classify(canon)
    sha = feat["sha256_f32bytes"]
    path = ef._feature_path(args_repo, args_revision, canon, sha)
    feat["path"] = str(path.relative_to(ef.REPO_ROOT))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(feat) + "\n")
    return {"tensor": canon, "real": real, "role": role, "seconds": round(time.time() - t0, 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=SCOUT_REPO)
    ap.add_argument("--revision", default=SCOUT_REV)
    ap.add_argument("--roles", default="q,k,v,o,norm")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    roles = tuple(r.strip() for r in args.roles.split(",") if r.strip())

    jobs = feature_extract_jobs(args.repo, args.revision, roles)
    feat_dir = (
        ef.FEATURE_ROOT / f"{args.repo.split('/')[0]}__{args.repo.split('/')[-1]}__{args.revision}"
    )
    done = set()
    if feat_dir.is_dir():
        for p in feat_dir.glob("*.json"):
            done.add(p.name.split("__")[0])
    todo = [j for j in jobs if j[1] not in done]
    print(
        f"[scout-extract] {args.repo}@{args.revision}: {len(todo)} to do "
        f"({len(jobs)} readable, {len(jobs) - len(todo)} cached)",
        flush=True,
    )

    jobs = [(args.repo, args.revision, real, canon, role) for real, canon, role in todo]
    t0 = time.time()
    results = []
    if args.workers <= 1:
        ef._init_worker(2)
        for j in jobs:
            r = work(j)
            results.append(r)
            print(f"  {r['tensor']} ({r['seconds']}s)", flush=True)
    else:
        with ef.Pool(args.workers, initializer=ef._init_worker, initargs=(2,)) as pool:
            for i, r in enumerate(pool.imap_unordered(work, jobs, chunksize=1), 1):
                results.append(r)
                print(f"  [{i}/{len(jobs)}] {r['tensor']} ({r['seconds']}s)", flush=True)
    dur = time.time() - t0
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "node": "wave34-negctl-extract",
        "repo": args.repo,
        "revision": args.revision,
        "roles": list(roles),
        "n_tensors": len(todo),
        "n_ok": len(results),
        "seconds": round(dur, 1),
        "status": "complete",
        "tool": ".scratch/pangu/wave34/negctl/extract_scout.py",
        "note": "canonical model.layers.* names; real prefixed names in real_tensor; frozen extract_features.tensor_features numerics",
    }
    ef.EXTRACT_LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with ef.EXTRACT_LEDGER.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[scout-extract] {len(results)}/{len(todo)} tensors in {dur:.0f}s", flush=True)
    return 0 if len(results) == len(todo) else 1


if __name__ == "__main__":
    sys.exit(main())
