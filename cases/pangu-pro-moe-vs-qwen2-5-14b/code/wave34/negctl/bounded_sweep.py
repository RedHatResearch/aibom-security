#!/usr/bin/env python3
"""Bounded Hub sweep for the Pangu negative-control hunt (config-only).

Top-1500 text-generation models with safetensors by downloads, excluding
gated / quantized / known-Qwen-descended orgs. Fetches config.json (handles
text_config nesting), matches the exact Qwen2.5-14B attention geometry
(48 layers / 5120 hidden / 40 Q-heads / 8 KV-heads / head_dim 128), and flags
any hit with vocab_size==152064 and intermediate_size==13824 as a stealth
Qwen2.5-14B derivative regardless of naming.

24-way concurrency, ~5 s timeouts, token from ~/.hf_token. Bounded, not
exhaustive. Rate limits are backed off and recorded.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REPORT = ROOT / ".scratch/pangu/store/reports/negative_control_hunt.json"
CFG_DIR = ROOT / ".scratch/pangu/store/reports/negctl_configs"
TOKEN = (Path.home() / ".hf_token").read_text().strip()
HDRS = {"Authorization": f"Bearer {TOKEN}", "User-Agent": "pangu-negctl-sweep/1.0"}

TARGET = {
    "num_hidden_layers": 48,
    "hidden_size": 5120,
    "num_attention_heads": 40,
    "num_key_value_heads": 8,
}
TARGET_HEAD_DIM = 128
STEALTH_VOCAB = 152064
STEALTH_INTERMEDIATE = 13824

# Known-Qwen-descended orgs: excluded from the independent-negative search.
QWEN_DESCENDED_ORGS = {
    "qwen",
    "qwenlm",
    "alibaba",
    "alibabacloud",
    "modelscope",
    "tongyi",
    "deepseek-ai",
    "deepseek",
    "01-ai",
    "01ai",
    "internlm",
    "opengvlab",
    "opencompass",
    "baichuan-inc",
    "baichuan",
    "zhipu-ai",
    "zhipuai",
    "thudm",
    "moonshotai",
    "moonshot",
    "minimaxai",
    "minimax",
    "stepfun-ai",
    "stepfun",
    "inclusionai",
    "bytedance-seed",
    "bytedance",
    "xiaomi",
    "xiaomimimo",
    "meituan",
    "meituan-longcat",
    "tencent",
    "baidu",
    "sensetime",
    "iflytek",
    "skywork",
    "skyworkai",
    "openbmb",
    "面壁智能",
}

QUANT_PAT = re.compile(
    r"(?i)(?:^|[-_.])(gptq|awq|gguf|exl2|exllamav2|int4|int8|fp8|nf4|bnb|bitsandbytes|quantized|w4a16|w8a8|hqq|aqlm|quip|marlin|compressed-tensors)(?:[-_.]|$)"
)

lock = threading.Lock()
stats = {
    "api_calls": 0,
    "config_fetches": 0,
    "config_ok": 0,
    "config_cached": 0,
    "config_errors": 0,
    "rate_limited": 0,
    "backoff_seconds": 0.0,
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def http_json(url, timeout=5.0, retries=4):
    """GET JSON with bounded backoff on 429/5xx. Returns (obj, error)."""
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=HDRS)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8", "replace")), None
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code in (429, 500, 502, 503, 504):
                wait = min(2**attempt, 16)
                with lock:
                    stats["rate_limited"] += 1
                    stats["backoff_seconds"] += wait
                time.sleep(wait)
                continue
            return None, last
        except Exception as e:  # noqa: BLE001
            last = type(e).__name__
            time.sleep(min(2**attempt, 8))
    return None, last


def list_models(limit=1500, page=100):
    """Top text-generation models with safetensors by downloads."""
    out = []
    skip = 0
    while len(out) < limit:
        url = (
            "https://huggingface.co/api/models?pipeline_tag=text-generation"
            "&library=safetensors&sort=downloads&direction=-1"
            f"&limit={page}&skip={skip}&full=false"
        )
        with lock:
            stats["api_calls"] += 1
        data, err = http_json(url, timeout=15.0)
        if err or not isinstance(data, list) or not data:
            log(f"list page skip={skip} stopped: {err or 'empty'}")
            break
        out.extend(data)
        skip += len(data)
        if len(data) < page:
            break
    return out[:limit]


def org_of(repo):
    return repo.split("/")[0].lower() if "/" in repo else ""


def excluded(m):
    repo = m.get("id") or m.get("modelId") or ""
    if m.get("gated"):
        return "gated"
    if m.get("private"):
        return "private"
    if org_of(repo) in QWEN_DESCENDED_ORGS:
        return "qwen-descended-org"
    if QUANT_PAT.search(repo):
        return "quantized"
    tags = [t.lower() for t in (m.get("tags") or [])]
    if any("gguf" in t or "gptq" in t or "awq" in t for t in tags):
        return "quantized-tag"
    return None


def get_config(repo):
    """Fetch config.json from resolve/main; cache raw JSON."""
    safe = repo.replace("/", "__")
    cache = CFG_DIR / f"{safe}.json"
    if cache.exists():
        try:
            with lock:
                stats["config_cached"] += 1
            return json.loads(cache.read_text()), "cached"
        except Exception:  # noqa: BLE001
            pass
    url = f"https://huggingface.co/{repo}/resolve/main/config.json"
    with lock:
        stats["config_fetches"] += 1
    data, err = http_json(url, timeout=5.0)
    if err:
        with lock:
            stats["config_errors"] += 1
        return None, err
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data))
    with lock:
        stats["config_ok"] += 1
    return data, "fetched"


def attention_fields(cfg):
    """Geometry across config conventions, including text_config nesting."""
    if not isinstance(cfg, dict):
        return None
    c = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    # some multimodal configs nest deeper
    if not any(k in c for k in ("hidden_size", "num_hidden_layers")):
        for key in ("llm_config", "language_config", "text", "language_model"):
            if isinstance(c.get(key), dict):
                c = c[key]
                break
    layers = c.get("num_hidden_layers", c.get("n_layer", c.get("num_layers")))
    hidden = c.get("hidden_size", c.get("d_model", c.get("n_embd")))
    qh = c.get("num_attention_heads", c.get("n_head", c.get("num_heads")))
    kvh = c.get("num_key_value_heads", c.get("num_kv_heads", c.get("n_head_kv")))
    if kvh is None:
        kvh = qh
    hd = c.get("head_dim")
    if hd is None and hidden and qh:
        hd = hidden // qh
    return {
        "layers": layers,
        "hidden": hidden,
        "q_heads": qh,
        "kv_heads": kvh,
        "head_dim": hd,
        "vocab_size": c.get("vocab_size"),
        "intermediate_size": c.get("intermediate_size"),
        "model_type": c.get("model_type", cfg.get("model_type")),
        "architectures": cfg.get("architectures"),
        "num_experts": c.get("num_local_experts", c.get("num_experts", c.get("n_routed_experts"))),
    }


def is_match(a):
    if not a:
        return False
    return (
        a["layers"] == TARGET["num_hidden_layers"]
        and a["hidden"] == TARGET["hidden_size"]
        and a["q_heads"] == TARGET["num_attention_heads"]
        and a["kv_heads"] == TARGET["num_key_value_heads"]
        and a["head_dim"] == TARGET_HEAD_DIM
    )


def is_stealth(a):
    return bool(
        a
        and a.get("vocab_size") == STEALTH_VOCAB
        and a.get("intermediate_size") == STEALTH_INTERMEDIATE
    )


def scan_one(m):
    repo = m.get("id") or m.get("modelId")
    ex = excluded(m)
    if ex:
        return {"repo": repo, "excluded": ex}
    cfg, how = get_config(repo)
    if cfg is None:
        return {"repo": repo, "config_error": how}
    a = attention_fields(cfg)
    rec = {"repo": repo, "downloads": m.get("downloads"), "config": how, "geometry": a}
    if is_match(a):
        rec["MATCH"] = True
        rec["stealth_qwen25_14b_derivative"] = is_stealth(a)
    return rec


def main():
    t0 = time.time()
    models = list_models(1500)
    log(f"listed {len(models)} candidate models")
    excluded_list_counts: dict[str, int] = {}
    for m in models:
        ex = excluded(m)
        if ex:
            excluded_list_counts[ex] = excluded_list_counts.get(ex, 0) + 1
    kept = [m for m in models if not excluded(m)]
    log(f"after exclusions: {len(kept)} to config-scan ({excluded_list_counts})")

    results = []
    with ThreadPoolExecutor(max_workers=24) as ex:
        futs = {ex.submit(scan_one, m): m for m in kept}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                results.append(fut.result())
            except Exception as e:  # noqa: BLE001
                results.append({"repo": (futs[fut].get("id") or "?"), "error": repr(e)})
            if i % 200 == 0:
                log(f"  scanned {i}/{len(kept)}")

    matches = [r for r in results if r.get("MATCH")]
    stealth = [r for r in matches if r.get("stealth_qwen25_14b_derivative")]
    scanned = [r for r in results if "geometry" in r]
    excluded_counts = {}
    for r in results:
        if "excluded" in r:
            excluded_counts[r["excluded"]] = excluded_counts.get(r["excluded"], 0) + 1

    block = {
        "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "bounded, not exhaustive",
        "known_control_exclusion_note": (
            "meta-llama/Llama-4-Scout-17B-16E is intentionally absent from the sweep population: "
            "the Hub API marks it gated='manual' (excluded by the gated filter) and its pipeline_tag is "
            "image-text-to-text, not text-generation (excluded by the query). Both are correct per the "
            "bounded-sweep spec; Scout is handled as the dedicated negative control, not as a sweep hit."
        ),
        "query": {
            "api": "https://huggingface.co/api/models?pipeline_tag=text-generation&library=safetensors&sort=downloads&direction=-1",
            "limit": 1500,
            "exclusions": [
                "gated",
                "private",
                "quantized (name/tag: gptq/awq/gguf/fp8/int4/int8/nf4/bnb/...)",
                "known-Qwen-descended orgs (Qwen, DeepSeek, 01-ai, InternLM, Baichuan, Zhipu, Moonshot, MiniMax, StepFun, ByteDance, Xiaomi, Meituan, Tencent, Baidu, ...)",
            ],
            "geometry_target": {**TARGET, "head_dim": TARGET_HEAD_DIM},
            "stealth_rule": "vocab_size==152064 and intermediate_size==13824 -> stealth Qwen2.5-14B derivative regardless of naming",
            "text_config_nesting": "handled (text_config / llm_config / language_config / text / language_model)",
            "concurrency": 24,
            "timeout_seconds": 5,
            "token_source": "~/.hf_token",
        },
        "counts": {
            "listed": len(models),
            "after_exclusions": len(kept),
            "config_scanned": len(scanned),
            "config_errors": stats["config_errors"],
            "excluded_breakdown": excluded_counts,
            "excluded_at_list_stage": excluded_list_counts,
            "note": "exclusions (gated/quantized/Qwen-descended orgs) are applied to the listed top-1500 before config scanning; excluded_at_list_stage counts them",
            "geometry_matches": len(matches),
            "stealth_qwen25_14b_derivatives": len(stealth),
            "api_calls": stats["api_calls"],
            "config_fetches": stats["config_fetches"],
            "config_ok": stats["config_ok"],
            "config_cached": stats["config_cached"],
            "rate_limit_events": stats["rate_limited"],
            "backoff_seconds_total": round(stats["backoff_seconds"], 1),
            "wall_seconds": round(time.time() - t0, 1),
        },
        "hits": matches,
        "stealth_hits": stealth,
        "scanned_repos": sorted(r["repo"] for r in scanned),
    }
    report = json.loads(REPORT.read_text())
    report["bounded_sweep"] = block
    REPORT.write_text(json.dumps(report, indent=1))
    log(
        f"bounded sweep done: {len(scanned)} configs, {len(matches)} geometry hits, "
        f"{len(stealth)} stealth; rate-limit events={stats['rate_limited']}"
    )
    print(
        json.dumps({"counts": block["counts"], "hits": matches, "stealth_hits": stealth}, indent=1)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
