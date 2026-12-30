#!/usr/bin/env python3
"""Hash small files from IntervitensInc/pangu-pro-moe-model @ pinned revision.

Download config/tokenizer/code files via resolve URLs, compute sha256 + md5,
compare md5 against Huawei's checklist.chk shipped inside the repo.
Never executes any fetched code. Artifacts to .scratch/pangu/store/.
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REPO = "IntervitensInc/pangu-pro-moe-model"
REV = "de0cda650ed01675fbe689f9a525b6a8767981d5"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}"
OUT = Path(".scratch/pangu/store/reports")
CACHE = Path(".scratch/pangu/wave0/fidelity/small_files")
CACHE.mkdir(parents=True, exist_ok=True)

FILES = [
    "config.json",
    "generation_config.json",
    "configuration_pangu_moe.py",
    "modeling_pangu_moe.py",
    "tokenization_pangu_moe.py",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
    "tokenizer.model",
    "checklist.chk",
]


def fetch(fname: str) -> tuple[bytes, int]:
    url = f"{BASE}/{fname}"
    req = urllib.request.Request(url, headers={"User-Agent": "pangu-fidelity-check/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    return data, r.status


def digests(data: bytes) -> dict:
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "md5": hashlib.md5(data).hexdigest(),
        "size": len(data),
    }


def main() -> int:
    results = {}
    total = 0
    for f in FILES:
        try:
            data, status = fetch(f)
            (CACHE / f).write_bytes(data)
            d = digests(data)
            d["http_status"] = status
            results[f] = d
            total += len(data)
            print(f"OK  {f} {len(data)}B sha256={d['sha256'][:16]}…", file=sys.stderr)
        except Exception as e:  # noqa: BLE001
            results[f] = {"error": repr(e)}
            print(f"ERR {f}: {e}", file=sys.stderr)
    print(f"total bytes fetched: {total}", file=sys.stderr)

    # compare md5 against checklist.chk
    checklist = {}
    try:
        for line in (CACHE / "checklist.chk").read_text().splitlines():
            md5, name = line.split(maxsplit=1)
            checklist[name.strip()] = md5
    except FileNotFoundError:
        checklist = {}

    cross = {}
    for f, d in results.items():
        if "md5" in d and f in checklist:
            cross[f] = {
                "rehost_md5": d["md5"],
                "checklist_md5": checklist[f],
                "match": d["md5"] == checklist[f],
            }

    artifact = {
        "node": "wave0-2",
        "utc_timestamp": __import__("datetime")
        .datetime.now(__import__("datetime").timezone.utc)
        .isoformat(),
        "repo": REPO,
        "revision": REV,
        "source_urls": f"{BASE}/<file>",
        "files": results,
        "checklist_md5_cross_check": cross,
        "bytes_fetched": total,
        "script": ".scratch/pangu/wave0/fidelity/hash_rehost_small.py",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fidelity_small_files.json").write_text(json.dumps(artifact, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
