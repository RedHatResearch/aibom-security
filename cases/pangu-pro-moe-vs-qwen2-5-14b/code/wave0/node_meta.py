#!/usr/bin/env python3
"""NODE meta (wave0-1): pin revisions, fetch + sha256 small metadata files,
extract architecture fields, write per-repo manifests and combined report."""

import hashlib
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone

STORE = "/Users/aalsoreh/aibom-security/.scratch/pangu/store"
API = "https://huggingface.co/api/models"
NODE = "wave0-1"
BYTES_BUDGET = 100 * 1024 * 1024

REPOS = [
    # (role, repo_id, expected_pin, pin_policy)
    (
        "subject",
        "IntervitensInc/pangu-pro-moe-model",
        "de0cda650ed01675fbe689f9a525b6a8767981d5",
        "verify_and_flag_main_diff",
    ),
    (
        "reference",
        "Qwen/Qwen2.5-14B",
        "97e1e76335b7017d8f67c08a19d103c0504298c9",
        "resolve_current_main",
    ),
    ("anchor", "Qwen/Qwen2.5-14B-Instruct", None, "current_main"),
    ("witness", "deepcogito/cogito-v1-preview-qwen-14B", None, "current_main"),
    ("witness", "nvidia/OpenMath-Nemotron-14B-Kaggle", None, "current_main"),
    ("witness", "legmlai/legml-v0.1", None, "current_main"),
    ("witness", "arcee-ai/Virtuoso-Small-v2", None, "current_main"),
]

WANT_BASE = {
    "config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "special_tokens_map.merges.txt",
    "generation_config.json",
    "added_tokens.json",
    "tokenizer.model",
}
WANT_PREFIX = ("modeling_", "configuration_", "tokenization_")  # *.py at repo root

CFG_FIELDS = [
    "architectures",
    "num_hidden_layers",
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "vocab_size",
    "intermediate_size",
    "rope_theta",
    "torch_dtype",
    "num_experts",
    "num_experts_per_tok",
    "num_routed_experts",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
    "num_shared_experts",
    "expert_intermediate_size",
    "norm_topk_prob",
    "model_type",
]

total_bytes = 0


def http_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "pangu-wave0-meta/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def fetch_bytes(url):
    global total_bytes
    req = urllib.request.Request(url, headers={"User-Agent": "pangu-wave0-meta/1.0"})
    h = hashlib.sha256()
    n = 0
    with urllib.request.urlopen(req, timeout=120) as r:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            n += len(chunk)
    if total_bytes + n > BYTES_BUDGET:
        raise RuntimeError(f"byte budget exceeded ({total_bytes + n})")
    total_bytes += n
    return h.hexdigest(), n


def wanted_files(siblings):
    out = []
    for s in siblings:
        name = s["rfilename"]
        if "/" in name:
            continue
        base = name.lower()
        if base in WANT_BASE or (base.endswith(".py") and base.startswith(WANT_PREFIX)):
            out.append(name)
    return sorted(out)


def process_repo(role, repo, expected_pin, policy):
    rec = {
        "node": NODE,
        "utc": datetime.now(timezone.utc).isoformat(),
        "repo_id": repo,
        "role": role,
        "tool_versions": {"python": sys.version.split()[0], "urllib": "stdlib"},
        "script": ".scratch/pangu/wave0/node_meta.py",
        "pin_policy": policy,
        "notes": [],
    }
    info_main = http_json(f"{API}/{repo}")
    main_sha = info_main.get("sha")
    rec["main_sha"] = main_sha
    rec["main_tags"] = info_main.get("tags", [])
    rec["base_model_tags"] = [t for t in info_main.get("tags", []) if t.startswith("base_model")]
    rec["pipeline_tag"] = info_main.get("pipeline_tag")
    rec["gated"] = info_main.get("gated")
    rec["private"] = info_main.get("private")

    pin = expected_pin if expected_pin else main_sha
    if policy == "resolve_current_main" and main_sha and main_sha != expected_pin:
        rec["notes"].append(
            f"CANDIDATE_PIN {expected_pin} != CURRENT_MAIN {main_sha}; "
            f"pinning CURRENT_MAIN {main_sha}; both recorded."
        )
        pin = main_sha
    if policy == "verify_and_flag_main_diff":
        # verify the expected pin commit exists
        try:
            info_pin = http_json(f"{API}/{repo}/revision/{expected_pin}")
            rec["pin_commit_exists"] = True
        except Exception as e:
            rec["pin_commit_exists"] = False
            rec["notes"].append(f"expected pin lookup failed: {e}")
        if main_sha != expected_pin:
            rec["notes"].append(
                f"FLAG: current main {main_sha} differs from expected pin {expected_pin}."
            )
        pin = expected_pin

    rec["pinned_revision"] = pin

    # full file list at pinned revision
    if pin == main_sha:
        info_pin = info_main
    else:
        info_pin = http_json(f"{API}/{repo}/revision/{pin}")
    siblings = info_pin.get("siblings", [])
    rec["file_list"] = [s["rfilename"] for s in siblings]
    rec["n_files"] = len(rec["file_list"])
    rec["siblings_sizes"] = {s["rfilename"]: s.get("size") for s in siblings}
    sharded = any(f.startswith("model-") and f.endswith(".safetensors") for f in rec["file_list"])
    rec["weight_files"] = {
        "safetensors_shards": sum(
            1 for f in rec["file_list"] if f.startswith("model-") and f.endswith(".safetensors")
        ),
        "single_safetensors": sum(1 for f in rec["file_list"] if f == "model.safetensors"),
        "bin_files": [f for f in rec["file_list"] if f.endswith(".bin")],
        "gguf_files": [f for f in rec["file_list"] if f.endswith(".gguf")],
    }
    rec["quantization"] = info_pin.get("config", {}).get("quantization_config") is not None

    # fetch + hash wanted files
    files = {}
    for name in wanted_files(siblings):
        url = f"https://huggingface.co/{repo}/resolve/{pin}/{name}"
        try:
            sha, size = fetch_bytes(url)
            files[name] = {"sha256": sha, "bytes": size}
        except Exception as e:
            files[name] = {"error": str(e)}
    rec["files"] = files

    # parse config.json fields
    try:
        cfg_raw = http_json(f"https://huggingface.co/{repo}/resolve/{pin}/config.json")
        cfg = {k: cfg_raw.get(k) for k in CFG_FIELDS}
        for alias, src in [("num_experts", "num_experts"), ("num_experts", "n_routed_experts")]:
            if cfg.get(alias) is None and cfg_raw.get(src) is not None:
                cfg[alias] = cfg_raw[src]
        rec["config_extract"] = cfg
        rec["config_raw_keys"] = sorted(cfg_raw.keys())
    except Exception as e:
        rec["config_extract"] = {"error": str(e)}

    # tokenizer_config base model / eos info (useful lineage metadata, tiny)
    try:
        tc = http_json(f"https://huggingface.co/{repo}/resolve/{pin}/tokenizer_config.json")
        rec["tokenizer_model_max_len"] = tc.get("model_max_length")
        rec["tokenizer_eos_token"] = tc.get("eos_token")
    except Exception:
        pass

    return rec


def main():
    t0 = time.time()
    manifests = []
    for role, repo, pin, policy in REPOS:
        print(f"[{role}] {repo} ...", flush=True)
        rec = process_repo(role, repo, pin, policy)
        safe_rev = rec["pinned_revision"][:12]
        org, name = repo.split("/")
        path = f"{STORE}/manifests/{org}__{name}__{safe_rev}.json"
        rec["manifest_path"] = path
        with open(path, "w") as f:
            json.dump(rec, f, indent=2, sort_keys=True)
        manifests.append(rec)
        print(
            f"  pin={rec['pinned_revision'][:12]} files_hashed="
            f"{sum(1 for v in rec['files'].values() if 'sha256' in v)} "
            f"bytes_so_far={total_bytes}",
            flush=True,
        )

    # expectations check
    def find(role):
        return [m for m in manifests if m["role"] == role][0]

    subj = find("subject")["config_extract"]
    ref = find("reference")["config_extract"]
    expect = {
        "subject": {
            "num_hidden_layers": 48,
            "hidden_size": 5120,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "vocab_size": 153376,
        },
        "reference": {"vocab_size": 152064},
    }
    checks = []
    for who, exp in expect.items():
        cfg = subj if who == "subject" else ref
        for k, v in exp.items():
            got = cfg.get(k)
            checks.append(
                {
                    "repo_role": who,
                    "field": k,
                    "expected": v,
                    "got": got,
                    "match": got == v,
                }
            )

    # cross-repo comparison table
    table = {}
    for m in manifests:
        cfg = m.get("config_extract", {})
        table[m["repo_id"]] = {
            "role": m["role"],
            "pinned_revision": m["pinned_revision"],
            "architectures": cfg.get("architectures"),
            "model_type": cfg.get("model_type"),
            "num_hidden_layers": cfg.get("num_hidden_layers"),
            "hidden_size": cfg.get("hidden_size"),
            "num_attention_heads": cfg.get("num_attention_heads"),
            "num_key_value_heads": cfg.get("num_key_value_heads"),
            "vocab_size": cfg.get("vocab_size"),
            "intermediate_size": cfg.get("intermediate_size"),
            "rope_theta": cfg.get("rope_theta"),
            "torch_dtype": cfg.get("torch_dtype"),
            "moe": {
                k: cfg.get(k)
                for k in [
                    "num_experts",
                    "num_experts_per_tok",
                    "moe_intermediate_size",
                    "shared_expert_intermediate_size",
                    "num_shared_experts",
                    "expert_intermediate_size",
                    "norm_topk_prob",
                ]
                if cfg.get(k) is not None
            },
        }

    report = {
        "node": NODE,
        "utc": datetime.now(timezone.utc).isoformat(),
        "script": ".scratch/pangu/wave0/node_meta.py",
        "pinned_revisions": {m["repo_id"]: m["pinned_revision"] for m in manifests},
        "expectation_checks": checks,
        "all_expectations_match": all(c["match"] for c in checks),
        "architecture_comparison": table,
        "bytes_transferred": total_bytes,
        "elapsed_s": round(time.time() - t0, 1),
        "manifests": [m["manifest_path"] for m in manifests],
        "notes": {m["repo_id"]: m["notes"] for m in manifests if m["notes"]},
        "weight_file_summary": {m["repo_id"]: m["weight_files"] for m in manifests},
    }
    out = f"{STORE}/reports/meta.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(f"\nreport -> {out}\nbytes={total_bytes} elapsed={report['elapsed_s']}s")
    print("expectations_match:", report["all_expectations_match"])
    for c in checks:
        print(" ", c)


if __name__ == "__main__":
    main()
