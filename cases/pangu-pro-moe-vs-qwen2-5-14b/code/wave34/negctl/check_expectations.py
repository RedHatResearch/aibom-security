#!/usr/bin/env python3
"""Mechanical check of Scout negative-control readings vs pre-registration.

Reads negative_control_llama4.json (pre_registration), the tensorlock,
threshold, and witness reports, and emits per-expectation pass/fail. The
verdict edit gate is: ALL applicable expectations must pass. Any FT-like
reading -> instrument failure -> do NOT edit the verdict.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REPORTS = ROOT / ".scratch/pangu/store/reports"


def load(name):
    return json.loads((REPORTS / name).read_text())


def main() -> int:
    pre = load("negative_control_llama4.json")["pre_registration"]
    tl = load("tensorlock_negative_control_scout.json")["pairs"][0]
    th = load("threshold_negative_control_scout.json")["pairs"][0]
    wo = load("witness_orientation_negative_control_scout.json")

    s_msa = tl["s_msa"]["score"]
    qps = tl["qps"]["qps"]
    a_dis = tl["ft_distance"]["a_dis"]
    S = tl["ft_direction"]["S_a_to_b"]
    valid = tl["ft_direction"]["a_to_b_valid"]
    tau = th["tau"]
    gate_pass = th["gate"] == "pass"

    pangu = {
        "s_msa": 0.7428173397018382,
        "qps": 0.006748834527922171,
        "eq6": 87.50660730000858,
        "eq7_S": -0.04802849238842514,
        "witness_sA": 0.02666025179285943,
        "witness_sB": 0.977435415280804,
    }
    ft = {
        "s_msa": 0.9998281227384571,
        "qps": 0.8494138444164744,
        "eq6": 1.0640950875388764,
        "witness_sA": 0.25713335302144535,
    }

    # bands: independent must be on the Pangu side of the midpoint between the
    # Pangu independent reading and the FT anchor, and far from the anchor.
    def on_independent_side(value, ind, anchor_):
        mid = (ind + anchor_) / 2.0
        return value <= mid if ind < anchor_ else value >= mid

    checks = {}
    checks["qps_independent_band"] = {
        "value": qps,
        "pangu": pangu["qps"],
        "ft_anchor": ft["qps"],
        "pass": on_independent_side(qps, pangu["qps"], ft["qps"]),
    }
    checks["s_msa_architecture_inflation_band"] = {
        "value": s_msa,
        "pangu": pangu["s_msa"],
        "ft_anchor": ft["s_msa"],
        "tau": tau,
        "gate_pass_at_tau": bool(gate_pass),
        "pass": on_independent_side(s_msa, pangu["s_msa"], ft["s_msa"]),
    }
    checks["eq6_independent_band"] = {
        "value": a_dis,
        "pangu": pangu["eq6"],
        "ft_anchor": ft["eq6"],
        "pass": on_independent_side(a_dis, pangu["eq6"], ft["eq6"]),
    }
    checks["eq7_direction_not_parent_to_child"] = {
        "S_a_to_b": S,
        "direction_valid": bool(valid),
        "pass": (not valid),
    }

    pooled = wo.get("pooled") or {}
    sA = (pooled.get("s_A") or {}).get("svd")
    sB = (pooled.get("s_B") or {}).get("svd")
    pred = (pooled.get("predicted_parent") or {}).get("svd")
    child_key = f"{wo['child']['repo']}@{wo['child']['revision'][:12]}"
    parent_key = f"{wo['parent']['repo']}@{wo['parent']['revision'][:12]}"
    # Outlier signature (same as the Pangu subject): s_A (base->child delta vs
    # base->witness deltas) far below the true-child value, and s_B (child
    # endpoint) saturating toward 1 because from an outside point the base and
    # every witness sit in the same far cluster. predicted_parent is reported
    # but is not the discriminator: the Pangu subject also "predicts" the base
    # (s_A 0.0267 << s_B 0.9774); the discriminator is the s_A/s_B signature.
    sA_band_ok = sA is not None and on_independent_side(sA, pangu["witness_sA"], ft["witness_sA"])
    sB_band_ok = sB is not None and on_independent_side(sB, pangu["witness_sB"], 0.3495571727288741)
    checks["witness_outside_qwen_cluster"] = {
        "pooled_s_A_svd": sA,
        "pooled_s_B_svd": sB,
        "predicted_parent_svd": pred,
        "parent_key": parent_key,
        "child_key": child_key,
        "true_child_s_A_reference": ft["witness_sA"],
        "true_child_s_B_reference": 0.3495571727288741,
        "pangu_s_A_reference": pangu["witness_sA"],
        "pangu_s_B_reference": pangu["witness_sB"],
        "rule": "outlier signature on the Pangu side of the Pangu/true-child midpoint for both s_A and s_B",
        "s_A_band_ok": sA_band_ok,
        "s_B_band_ok": sB_band_ok,
        "pass": bool(sA_band_ok and sB_band_ok),
    }
    checks["bias_probe"] = {
        "status": "structurally inapplicable (Llama 4 has no attention bias tensors)",
        "pass": True,
    }
    checks["lni_probe"] = {
        "status": "structurally inapplicable to Scout as a Qwen-lineage probe (Llama RMS norms; fetched for completeness only)",
        "pass": True,
    }

    all_pass = all(c["pass"] for c in checks.values())
    out = {
        "node": "wave34-negctl-expectation-check",
        "pre_registration_ref": "negative_control_llama4.json->pre_registration",
        "readings": {
            "s_msa": s_msa,
            "qps": qps,
            "eq6_a_dis": a_dis,
            "eq7_S_a_to_b": S,
            "eq7_direction_valid": bool(valid),
            "tau": tau,
            "gate_pass_at_tau": bool(gate_pass),
            "witness_pooled_s_A_svd": sA,
            "witness_pooled_s_B_svd": sB,
            "witness_predicted_parent_svd": pred,
        },
        "reference_bands": {"pangu_independent": pangu, "ft_anchor": ft},
        "checks": checks,
        "all_expectations_hold": all_pass,
        "verdict_edit_permitted": all_pass,
        "rule": "verdict edited only if all applicable expectations hold; any FT-like reading -> STOP and report",
    }
    p = REPORTS / "negative_control_llama4_expectation_check.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(f"[negctl] ALL EXPECTATIONS HOLD: {all_pass}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
