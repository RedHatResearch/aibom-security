#!/usr/bin/env python3
"""Write the Scout negative-control manifest after the ranged fetch completes."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
STORE = ROOT / ".scratch/pangu/store"
REPO = "meta-llama/Llama-4-Scout-17B-16E"
REV = "14d516bdff6ac06cec40678529222f193386189c"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    plan = json.loads((HERE / "plan_scout_ranged.json").read_text())[0]
    bdir = (
        STORE
        / "blobs"
        / "meta-llama__Llama-4-Scout-17B-16E__14d516bdff6ac06cec40678529222f193386189c"
    )
    cfg = json.loads((STORE / "reports/negctl_scout/config.json").read_text())
    text = cfg.get("text_config", {})
    files = {}
    missing = []
    for f in plan["files"]:
        p = bdir / f["name"]
        if not p.exists():
            missing.append(f["name"])
            continue
        if f.get("ranges"):
            side = Path(str(p) + ".windows.json")
            meta = json.loads(side.read_text())
            files[f["name"]] = {
                "bytes": f["size"],
                "lfs_sha256": f["lfs_sha256"],
                "stored": "sparse ranged; per-window sha256 verified",
                "windows": len(meta["windows"]),
                "downloaded_bytes": meta["downloaded_bytes"],
            }
        else:
            files[f["name"]] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    if missing:
        print(f"MISSING {len(missing)} files: {missing[:5]}", file=sys.stderr)
        return 1
    manifest = {
        "node": "wave34-negctl",
        "role": "negative control (same-geometry independent; calibration-anchor class)",
        "repo_id": REPO,
        "pinned_revision": REV,
        "main_sha": REV,
        "gated": False,
        "private": False,
        "license": "Llama 4 Community License (EU restrictions; weights licensed, not open); non-reproducing statistics only, no redistribution",
        "config_extract": {
            "architectures": cfg.get("architectures"),
            "model_type": text.get("model_type"),
            "hidden_size": text.get("hidden_size"),
            "intermediate_size": text.get("intermediate_size"),
            "num_attention_heads": text.get("num_attention_heads"),
            "num_key_value_heads": text.get("num_key_value_heads"),
            "num_hidden_layers": text.get("num_hidden_layers"),
            "head_dim": text.get("head_dim"),
            "vocab_size": text.get("vocab_size"),
            "num_experts": text.get("num_local_experts"),
            "attention_bias": text.get("attention_bias"),
            "torch_dtype": text.get("torch_dtype"),
        },
        "file_list": sorted(files),
        "n_files": len(files),
        "files": files,
        "weight_files": {
            "safetensors_shards": sum(1 for f in plan["files"] if f.get("ranges")),
            "single_safetensors": 0,
            "bin_files": [],
            "gguf_files": [],
        },
        "fetch_plan": ".scratch/pangu/wave34/negctl/plan_scout_ranged.json",
        "scope": "attention q/k/v/o weights (48 layers) + Llama RMS norms; no attention bias tensors (attention_bias=false); vision tower excluded",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = STORE / "manifests" / "meta-llama__Llama-4-Scout-17B-16E__14d516bd.json"
    out.write_text(json.dumps(manifest, indent=1))
    print(
        f"wrote {out}: {len(files)} files, {manifest['weight_files']['safetensors_shards']} ranged shards"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
