#!/usr/bin/env python3
"""Finalize negative_control_llama4.json with fetch/extract/readings/sweep.

Preserves the pre_registration block verbatim (it was written before any
Scout byte was read). Appends the post-run record.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
STORE = ROOT / ".scratch/pangu/store"
REPORTS = STORE / "reports"


def load(name):
    return json.loads((REPORTS / name).read_text())


def main() -> int:
    path = REPORTS / "negative_control_llama4.json"
    doc = json.loads(path.read_text())
    tl = load("tensorlock_negative_control_scout.json")["pairs"][0]
    th = load("threshold_negative_control_scout.json")["pairs"][0]
    wo = load("witness_orientation_negative_control_scout.json")
    chk = load("negative_control_llama4_expectation_check.json")
    sweep = load("negative_control_hunt.json")["bounded_sweep"]
    plan = json.loads((HERE / "plan_scout_ranged.json").read_text())[0]
    feat_dir = (
        STORE
        / "features"
        / "meta-llama__Llama-4-Scout-17B-16E__14d516bdff6ac06cec40678529222f193386189c"
    )

    doc["fetch"] = {
        "status": "complete",
        "plan": ".scratch/pangu/wave34/negctl/plan_scout_ranged.json",
        "plan_summary": plan["_summary"],
        "repo": "meta-llama/Llama-4-Scout-17B-16E",
        "revision": "14d516bdff6ac06cec40678529222f193386189c",
        "scope": "attention q/k/v/o weights, all 48 layers (192 tensors) + Llama RMS norms (97 tensors); vision tower excluded",
        "attention_bias": "structurally inapplicable: Llama 4 has no attention bias tensors (text_config.attention_bias=false; 0 bias tensors in the language model index)",
        "bytes_transferred": plan["_summary"]["ranged_bytes"] + plan["_summary"]["small_bytes"],
        "ranged_bytes": plan["_summary"]["ranged_bytes"],
        "small_files": plan["_summary"]["n_small_files"],
        "shards_touched": plan["_summary"]["n_shards_touched"],
        "verification": "per-window sha256 (journal in each *.windows.json); LFS sha256 oids from ?blobs=true tree API; full-file sha256 not computable on sparse ranged copies",
        "blob_dir": "store/blobs/meta-llama__Llama-4-Scout-17B-16E__14d516bdff6ac06cec40678529222f193386189c",
        "manifest": "store/manifests/meta-llama__Llama-4-Scout-17B-16E__14d516bd.json",
        "ledger": "store/ledger/fetch_ledger.jsonl",
        "log": "store/reports/negctl_scout/fetch.log",
    }
    doc["extraction"] = {
        "status": "complete",
        "tool": ".scratch/pangu/wave34/negctl/extract_scout.py (frozen extract_features.tensor_features numerics; canonical model.layers.* names; real language_model.* names retained in real_tensor)",
        "feature_dir": "store/features/meta-llama__Llama-4-Scout-17B-16E__14d516bdff6ac06cec40678529222f193386189c",
        "n_feature_jsons": len(list(feat_dir.glob("*.json"))) if feat_dir.is_dir() else 0,
        "roles": "q/k/v/o weights (192) + norm (97); no biases exist; no embed/lm_head (out of scope for the negative control)",
        "ledger": "store/ledger/extract_ledger.jsonl (wave34-negctl-extract record)",
    }
    doc["readings"] = {
        "tensorlock_report": "tensorlock_negative_control_scout.json",
        "threshold_report": "threshold_negative_control_scout.json",
        "witness_report": "witness_orientation_negative_control_scout.json",
        "s_msa": tl["s_msa"]["score"],
        "s_msa_per_role": tl["s_msa"]["per_role"],
        "s_msa_ci_per_role_mean": tl["confidence_intervals"]["s_msa_per_role_mean"],
        "tau": th["tau"],
        "gate_at_tau": th["gate"],
        "qps": tl["qps"]["qps"],
        "qps_per_layer_min": tl["qps"]["per_layer_min"],
        "qps_per_layer_max": tl["qps"]["per_layer_max"],
        "qps_ci_95": tl["qps"].get("bootstrap_mean_ci"),
        "eq6_a_dis": tl["ft_distance"]["a_dis"],
        "eq7_S_a_to_b": tl["ft_direction"]["S_a_to_b"],
        "eq7_direction_valid": tl["ft_direction"]["a_to_b_valid"],
        "eq7_S_b_to_a": tl["ft_direction"]["S_b_to_a"],
        "witness_pooled": wo["pooled"],
        "witness_bootstrap_ci": wo["bootstrap_ci"],
        "witness_leave_one_out": wo["leave_one_out"],
        "comparison": {
            "pangu_independent": chk["reference_bands"]["pangu_independent"],
            "ft_anchor": chk["reference_bands"]["ft_anchor"],
        },
        "compute_seconds_tensorlock": tl["compute_seconds"],
        "compute_seconds_witness": wo["compute_seconds"],
    }
    doc["expectation_check"] = {
        "report": "negative_control_llama4_expectation_check.json",
        "checks": chk["checks"],
        "all_expectations_hold": chk["all_expectations_hold"],
        "verdict_edit_permitted": chk["verdict_edit_permitted"],
    }
    doc["bias_lni_applicability"] = {
        "bias_probe": "structurally inapplicable (no attention bias tensors in Llama 4)",
        "lni_probe": "structurally inapplicable as a Qwen-lineage probe (Llama-style RMS norms, no Qwen norm-equivalent pairing); 97 norm weights fetched for completeness only",
    }
    doc["bounded_sweep"] = {
        "report": "negative_control_hunt.json->bounded_sweep",
        "counts": sweep["counts"],
        "hits": sweep["hits"],
        "stealth_hits": sweep["stealth_hits"],
        "scope": "bounded, not exhaustive",
    }
    doc["verdict_fold"] = {
        "status": "applied" if chk["verdict_edit_permitted"] else "NOT applied",
        "files": ["final_verdict.md", "final_verdict.json"],
        "changes": [
            "§2: replaced 'No same-architecture 72B independent negative exists' with the verified Scout same-geometry independent negative and its readings + bounded-sweep result",
            "§3: added NEGATIVE CONTROL rows (existing rows unchanged); evidence-class list now includes Scout as calibration-anchor (negative control)",
            "§7: one clause noting the Scout negative control",
            "JSON: scope_limits.independent_negative_caveat replaced; negative_control block added; calibration_table rows appended; verdict.basis appended",
        ],
        "verdict_direction_change": False,
    }
    doc["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    doc["status"] = (
        "complete; all pre-registered expectations held; verdict folded"
        if chk["verdict_edit_permitted"]
        else "complete; EXPECTATION FAILURE — verdict NOT edited"
    )
    path.write_text(json.dumps(doc, indent=1))
    print(f"[negctl] wrote {path}")
    print(
        f"[negctl] s_MSA={tl['s_msa']['score']:.4f} QPS={tl['qps']['qps']:.4f} "
        f"Eq6={tl['ft_distance']['a_dis']:.2f} Eq7_valid={tl['ft_direction']['a_to_b_valid']} "
        f"sA={(wo['pooled']['s_A']['svd']):.4f} sB={(wo['pooled']['s_B']['svd']):.4f} "
        f"all_hold={chk['all_expectations_hold']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
