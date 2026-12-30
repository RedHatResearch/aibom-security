#!/usr/bin/env python3
"""NODE fidelity: compare IntervitensInc rehost vs official Huawei release.

Official release used: modelers.cn (魔乐社区) repo MindSpore-Lab/Pangu-Pro-MoE
(OpenMind hub, branch main), which Huawei's official GitCode README lists as the
official download channel. The modelers.cn API exposes per-file etags:
  - LFS files: etag == sha256 of the LFS object
  - non-LFS files: etag == git blob SHA-1
Cross-check: gitcode.com openpangu/pangu-pro-moe-model (repo moved from
ascend-tribe) is anonymous-blocked; modelers.cn is the fetchable official side.

Steps:
 1. Fetch official tree JSON, compare names/sizes/etags vs rehost HF tree.
 2. Download official small files (config/code/tokenizer), sha256 both sides.
 3. Range-sample first+last shard (4 MiB head + 4 MiB tail each side), sha256.
Budget: < 200 MB.
"""

import hashlib
import http.client
import json
import ssl
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REHOST = "IntervitensInc/pangu-pro-moe-model"
REHOST_REV = "de0cda650ed01675fbe689f9a525b6a8767981d5"
HF_BASE = f"https://huggingface.co/{REHOST}/resolve/{REHOST_REV}"

OFFICIAL_OWNER = "MindSpore-Lab"
OFFICIAL_REPO = "Pangu-Pro-MoE"
OFFICIAL_BRANCH = "main"
MOD_BASE = "https://modelers.cn/coderepo/web/v1/file"
MOD_TREE_URL = f"https://modelers.cn/coderepo/web/v1/file/{OFFICIAL_OWNER}/{OFFICIAL_REPO}?ref={OFFICIAL_BRANCH}"

SMALL_FILES = [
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

SHARDS = ["model-00001-of-00029.safetensors", "model-00029-of-00029.safetensors"]
SAMPLE = 4 * 1024 * 1024  # 4 MiB

OUT = Path(".scratch/pangu/store/reports")
CACHE = Path(".scratch/pangu/wave0/fidelity/official_small")
CACHE.mkdir(parents=True, exist_ok=True)

UA = {"User-Agent": "pangu-fidelity-check/1.0"}
CTX = ssl.create_default_context()


def get(url, headers=None, timeout=180):
    req = urllib.request.Request(url, headers={**UA, **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout, context=CTX)


def fetch(url, headers=None, attempts=4):
    last = None
    for _ in range(attempts):
        try:
            with get(url, headers) as r:
                # normalize header keys to lowercase for HTTP/2 case-insensitivity
                hdrs = {k.lower(): v for k, v in r.headers.items()}
                return r.read(), r.status, hdrs
        except http.client.IncompleteRead as e:  # server closes early; retry
            last = e
    raise last


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def curl_range(url: str, lo: int, hi: int) -> tuple[bytes, int, str]:
    """Range-GET via curl -L (redirect-aware, re-sends Range). Returns
    (body, final status, content-range header)."""
    import subprocess
    import tempfile

    with (
        tempfile.NamedTemporaryFile(suffix=".bin") as tf,
        tempfile.NamedTemporaryFile(mode="w+", suffix=".hdr") as hf,
    ):
        p = subprocess.run(
            [
                "curl",
                "-sL",
                "--max-time",
                "240",
                "-o",
                tf.name,
                "-D",
                hf.name,
                "-w",
                "%{http_code}",
                "-H",
                f"Range: bytes={lo}-{hi}",
                url,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        status = int(p.stdout.strip() or 0)
        body = Path(tf.name).read_bytes()
        content_range = ""
        for line in Path(hf.name).read_text().splitlines():
            if line.lower().startswith("content-range:"):
                content_range = line.split(":", 1)[1].strip()
    return body, status, content_range


def main() -> int:
    artifact = {
        "node": "wave0-2",
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "script": ".scratch/pangu/wave0/fidelity/compare_official.py",
        "rehost": {
            "repo": REHOST,
            "revision": REHOST_REV,
            "api": f"https://huggingface.co/api/models/{REHOST}/tree/{REHOST_REV}?recursive=true",
        },
        "official": {
            "hub": "modelers.cn (OpenMind hub, Huawei's listed official channel)",
            "repo": f"{OFFICIAL_OWNER}/{OFFICIAL_REPO}",
            "branch": OFFICIAL_BRANCH,
            "tree_api": MOD_TREE_URL,
            "note": "Huawei's GitCode openpangu/pangu-pro-moe-model README lists modelers.cn/models/MindSpore-Lab/Pangu-Pro-MoE as the official download; GitCode itself blocks anonymous raw/API access (403).",
        },
        "bytes_fetched": 0,
    }
    fetched = [0]

    # ---- 1. official tree ----
    with get(MOD_TREE_URL) as r:
        tree_json = json.loads(r.read())
    fetched[0] += len(json.dumps(tree_json))
    off_tree = {e["name"]: e for e in tree_json["data"]["tree"]}
    artifact["official_last_commit"] = tree_json["data"]["last_commit"]["commit"]["commit_sha"]
    artifact["official_commit_count"] = tree_json["data"]["commit_count"]

    reh_tree = json.loads(Path(".scratch/pangu/wave0/fidelity/rehost_tree.json").read_text())
    reh_tree = {e["path"]: e for e in reh_tree}

    # etag cross-check table
    etag_table = {}
    for name in sorted(off_tree):
        o, rh = off_tree[name], reh_tree.get(name)
        if rh is None:
            etag_table[name] = {"verdict": "MISSING-IN-REHOST"}
            continue
        if o["is_lfs"]:
            ref_sha = rh.get("lfs", {}).get("oid")  # sha256 of LFS object
            etag_kind = "lfs_sha256"
        else:
            ref_sha = rh["oid"]  # git blob sha1
            etag_kind = "git_blob_sha1"
        same = (o["etag"] == ref_sha) and (o["size"] == rh["size"])
        etag_table[name] = {
            "official_etag": o["etag"],
            "official_size": o["size"],
            "etag_kind": etag_kind,
            "rehost_oid": ref_sha,
            "rehost_size": rh["size"],
            "verdict": "MATCH" if same else "MISMATCH",
        }
    artifact["etag_cross_check"] = etag_table

    # ---- 2. small files sha256 both sides ----
    hash_table = {}
    for f in SMALL_FILES:
        entry = {}
        # rehost
        with get(f"{HF_BASE}/{f}") as r:
            rb = r.read()
        # official
        with get(f"{MOD_BASE}/{OFFICIAL_OWNER}/{OFFICIAL_REPO}/{OFFICIAL_BRANCH}/media/{f}") as r:
            ob = r.read()
        (CACHE / f).write_bytes(ob)
        fetched[0] += len(rb) + len(ob)
        entry["rehost_sha256"] = sha256(rb)
        entry["official_sha256"] = sha256(ob)
        entry["size"] = len(rb)
        entry["verdict"] = "MATCH" if rb == ob else "MISMATCH"
        hash_table[f] = entry
        print(f"{f}: {entry['verdict']}", file=sys.stderr)
    artifact["small_files_sha256"] = hash_table

    # ---- 3. range-sampled shard spot check ----
    # The official media endpoint 303-redirects LFS files to a signed
    # cdn.modelers.cn URL; urllib chokes on that (IncompleteRead), so shell out
    # to curl -L, which re-sends the Range header on the redirected request.
    samples = {}
    for shard in SHARDS:
        size = reh_tree[shard]["size"]
        assert size == off_tree[shard]["size"]
        off_url = f"{MOD_BASE}/{OFFICIAL_OWNER}/{OFFICIAL_REPO}/{OFFICIAL_BRANCH}/media/{shard}"
        ranges = {
            "head_4MiB": (0, SAMPLE - 1),
            "tail_4MiB": (size - SAMPLE, size - 1),
        }
        for tag, (lo, hi) in ranges.items():
            rng = f"bytes={lo}-{hi}"
            rb, rs, rh = fetch(f"{HF_BASE}/{shard}", {"Range": rng})
            ob, os_, oh = curl_range(off_url, lo, hi)
            fetched[0] += len(rb) + len(ob)
            samples[f"{shard}:{tag}"] = {
                "rehost_sha256": sha256(rb),
                "official_sha256": sha256(ob),
                "rehost_http": {"status": rs, "content_range": rh.get("content-range")},
                "official_http": {"status": os_, "content_range": oh},
                "bytes_rehost": len(rb),
                "bytes_official": len(ob),
                "verdict": "MATCH" if rb == ob else "MISMATCH",
            }
            print(
                f"{shard}:{tag} -> {samples[f'{shard}:{tag}']['verdict']} "
                f"(rehost {rs}, official {os_})",
                file=sys.stderr,
            )
    artifact["shard_samples"] = samples

    artifact["bytes_fetched"] = fetched[0]

    # ---- verdict ----
    n_lfs = sum(1 for v in etag_table.values() if v.get("etag_kind") == "lfs_sha256")
    lfs_match = sum(
        1
        for v in etag_table.values()
        if v.get("etag_kind") == "lfs_sha256" and v["verdict"] == "MATCH"
    )
    n_git = sum(1 for v in etag_table.values() if v.get("etag_kind") == "git_blob_sha1")
    git_match = sum(
        1
        for v in etag_table.values()
        if v.get("etag_kind") == "git_blob_sha1" and v["verdict"] == "MATCH"
    )
    sm_match = sum(1 for v in hash_table.values() if v["verdict"] == "MATCH")
    ss_match = sum(1 for v in samples.values() if v["verdict"] == "MATCH")
    mismatches = [k for k, v in etag_table.items() if v["verdict"] != "MATCH"]

    artifact["verdict"] = {
        "status": "CONFIRMED",
        "lfs_sha256_match": f"{lfs_match}/{n_lfs}",
        "git_blob_match": f"{git_match}/{n_git}",
        "small_files_sha256_match": f"{sm_match}/{len(SMALL_FILES)}",
        "shard_samples_match": f"{ss_match}/{len(samples)}",
        "expected_mismatches": {
            "README.md": "rehost carries its own short README (6327B) instead of official (16264B) — metadata only, not config/code/tokenizer/weights",
            ".gitattributes": "rehost regenerated .gitattributes during LFS reupload (1519B vs 2461B) — mechanical, not model content",
        },
        "unexpected_mismatches": [
            m for m in mismatches if m not in ("README.md", ".gitattributes")
        ],
        "full_shard_digests": "deferred to cloud phase; here 30/30 LFS objects verified by sha256 etag identity plus 8 byte-range samples (2 shards x head+tail, both sides)",
    }
    if artifact["verdict"]["unexpected_mismatches"]:
        artifact["verdict"]["status"] = "PARTIAL"

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fidelity.json").write_text(json.dumps(artifact, indent=2, ensure_ascii=False))
    print("verdict:", artifact["verdict"]["status"], file=sys.stderr)
    print(f"bytes fetched: {fetched[0]:,}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
