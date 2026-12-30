#!/usr/bin/env python3
"""Fold the Scout negative control into final_verdict.{md,json}.

Runs ONLY after check_expectations.py reports all_expectations_hold=true.
Preserves all second-agent-validated content; edits are the minimum required
by the assignment:
  - §2 caveat replacement with the verified same-geometry independent negative
  - §3 calibration table: add negative-control rows (existing rows unchanged)
  - §7 summary: one tight clause
  - evidence-class list: add Scout as calibration-anchor (negative control)
  - matching JSON updates + negative_control block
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


def f4(x):
    return f"{x:.4f}"


def main() -> int:
    chk = load("negative_control_llama4_expectation_check.json")
    if not chk.get("all_expectations_hold"):
        print("REFUSING to edit verdict: expectations do not all hold", file=sys.stderr)
        return 2
    tl = load("tensorlock_negative_control_scout.json")["pairs"][0]
    th = load("threshold_negative_control_scout.json")["pairs"][0]
    wo = load("witness_orientation_negative_control_scout.json")
    nc = load("negative_control_llama4.json")
    sweep = load("negative_control_hunt.json")["bounded_sweep"]

    r = chk["readings"]
    s_msa, qps, a_dis = r["s_msa"], r["qps"], r["eq6_a_dis"]
    S, valid = r["eq7_S_a_to_b"], r["eq7_direction_valid"]
    sA, sB = r["witness_pooled_s_A_svd"], r["witness_pooled_s_B_svd"]
    ci_sA = wo["bootstrap_ci"]["pooled_svd_A"]
    ci_sB = wo["bootstrap_ci"]["pooled_svd_B"]
    per_role = tl["s_msa"]["per_role"]
    qps_ci = tl["qps"].get("bootstrap_mean_ci") or {}
    counts = sweep["counts"]
    hits = [h["repo"] for h in sweep["hits"]]

    md_path = REPORTS / "final_verdict.md"
    md = md_path.read_text()

    # ---- §2 caveat replacement -------------------------------------------
    old_s2 = "- **No same-architecture 72B independent negative exists** (GOAL §6): the calibration leans on the official finetune anchor, the cross-layer/random same-shape nulls, and published controls (Bilge-9B vs Qwen3-8B same-arch negative, context only). There is no independent 72B-class MoE with matching attention geometry to serve as a true negative. State this caveat when citing the verdict."
    new_s2 = (
        f'- **A same-geometry independent negative now exists and was run** (GOAL §6; replaces the earlier "no same-architecture 72B independent negative" caveat). '
        f"`meta-llama/Llama-4-Scout-17B-16E` @ `14d516bdff6ac06cec40678529222f193386189c` is a from-scratch Meta MoE with the exact Qwen2.5-14B attention geometry (48/5120/40/8, head_dim 128). "
        f"Pre-registered before any Scout byte was read (`negative_control_llama4.json` → `pre_registration`), it reads as an independent pair on every instrument: "
        f"QPS {f4(qps)} (Pangu {0.0067:.4f}; FT anchor {0.8494:.4f}), TensorLock s_MSA {f4(s_msa)} (architecture-inflation band; Pangu {0.7428:.4f}; FT anchor {0.9998:.4f}), "
        f"Eq.6 a_dis {a_dis:.2f} (Pangu {87.51:.2f}; FT anchor {1.064:.3f}), Eq.7 direction {'invalid' if not valid else 'valid'}, "
        f"and witness orientation places Scout outside the Qwen-family cluster (pooled s_A {sA:.4f} vs true child {0.2571:.4f}; s_B {sB:.4f} saturating, the same outlier signature as the Pangu subject). "
        f"All pre-registered expectations held; this is a real instrument check, not a formality. "
        f"A bounded config-only Hub sweep (top-1500 text-generation models with safetensors by downloads; {counts['after_exclusions']} scanned after excluding gated/quantized/Qwen-descended orgs; {counts['config_scanned']} configs; {counts['rate_limit_events']} rate-limit events) found "
        f"{counts['geometry_matches']} exact-geometry hits, all {counts['stealth_qwen25_14b_derivatives']} flagged as stealth Qwen2.5-14B derivatives (vocab 152064, intermediate 13824): {', '.join(hits)}. "
        f"No independent same-geometry Hub model beyond Scout was found by the bounded sweep (`negative_control_hunt.json` → `bounded_sweep`; bounded, not exhaustive). "
        f"Scout evidence class: calibration-anchor (negative control). License: Llama 4 Community License (EU restrictions; weights licensed, not open); non-reproducing statistics only, no redistribution."
    )
    assert old_s2 in md, "§2 caveat anchor not found"
    md = md.replace(old_s2, new_s2)

    # ---- §3 table: add negative-control rows (existing rows untouched) ----
    anchor_row = "| σ-curve (demonstration-only; **never enters the verdict**) | 0.9271 | 0.99999998 | Bilge independent band 0.515 (8B) | subj [0.8849, 0.9628] (n=4) | `sigma_curve.json→overall` / `sigma_curve_ft_anchor.json→overall` |"
    neg_rows = anchor_row + (
        f"\n| **NEGATIVE CONTROL** TensorLock s_MSA (Scout base vs Qwen base) | {f4(s_msa)} | {0.9998:.4f} | Pangu independent {0.7428:.4f} | — | `tensorlock_negative_control_scout.json→pairs[0].s_msa` |"
        f"\n| **NEGATIVE CONTROL** s_MSA per role q / k / v / o | {per_role['q']:.3f} / {per_role['k']:.3f} / {per_role['v']:.3f} / {per_role['o']:.3f} | 0.9999 / 0.9999 / 0.9996 / 0.9999 | Pangu per-role 0.598 / 0.708 / 0.744 / 0.921 | — | same, `s_msa.per_role` |"
        f"\n| **NEGATIVE CONTROL** element-aligned QPS | {f4(qps)} | 0.8494 | Pangu {0.0067:.4f} | neg [{qps_ci.get('lo', float('nan')):.4f}, {qps_ci.get('hi', float('nan')):.4f}] (n=48) | `tensorlock_negative_control_scout.json→pairs[0].qps` |"
        f"\n| **NEGATIVE CONTROL** Eq.6 a_dis | {a_dis:.2f} | 1.064 | Pangu {87.51:.2f} | — | same, `ft_distance.a_dis` |"
        f"\n| **NEGATIVE CONTROL** Eq.7 S(a→b) / direction | {S:.3g} / **{'invalid' if not valid else 'valid'}** | +2.46e-05 / valid | Pangu −0.048 / invalid | — | same, `ft_direction` |"
        f"\n| **NEGATIVE CONTROL** witness orientation pooled s_A / s_B (SVD) | {sA:.4f} / {sB:.4f} | true-child {0.2571:.4f} / {0.350:.4f} | Pangu {0.0267:.4f} / {0.9774:.4f} | s_A [{ci_sA['lo']:.4f}, {ci_sA['hi']:.4f}]; s_B [{ci_sB['lo']:.4f}, {ci_sB['hi']:.4f}] (n=4) | `witness_orientation_negative_control_scout.json→pooled`, `bootstrap_ci` |"
    )
    assert anchor_row in md, "§3 sigma row anchor not found"
    md = md.replace(anchor_row, neg_rows)

    # ---- §3 evidence-class list ------------------------------------------
    old_ev = "**calibration-anchor**: Qwen2.5-14B→Instruct through the identical pipeline, plus cross-layer/random same-shape nulls;"
    new_ev = (
        "**calibration-anchor**: Qwen2.5-14B→Instruct through the identical pipeline, plus cross-layer/random same-shape nulls, "
        "plus the Llama-4-Scout same-geometry independent negative control (pre-registered; every expectation held);"
    )
    assert old_ev in md, "§3 evidence class anchor not found"
    md = md.replace(old_ev, new_ev)

    # ---- §7 summary clause ------------------------------------------------
    old_s7 = "Caveats: no same-architecture 72B independent negative exists, no Pangu-family witness is discoverable,"
    new_s7 = (
        f"The missing independent negative is now supplied by Llama-4-Scout (same attention geometry, from-scratch Meta MoE): "
        f"pre-registered as an independent pair before any Scout byte was read, it reads QPS {f4(qps)}, s_MSA {f4(s_msa)} (architecture-inflation band), "
        f"Eq.7 direction {'invalid' if not valid else 'valid'}, and sits outside the Qwen-family cluster in witness orientation — every expectation held, so the instrument's independence reading is calibrated against a true same-geometry negative. "
        f"Caveats: no Pangu-family witness is discoverable,"
    )
    assert old_s7 in md, "§7 clause anchor not found"
    md = md.replace(old_s7, new_s7)

    md_path.write_text(md)

    # ---- JSON updates ------------------------------------------------------
    jpath = REPORTS / "final_verdict.json"
    d = json.loads(jpath.read_text())
    d["scope_limits"]["independent_negative_caveat"] = (
        f"REPLACED by verified same-geometry independent negative: meta-llama/Llama-4-Scout-17B-16E@14d516bdff6ac06cec40678529222f193386189c "
        f"(from-scratch Meta MoE, 48/5120/40/8 head_dim 128) run through the identical pipeline; pre-registered expectations all held "
        f"(QPS {f4(qps)}, s_MSA {f4(s_msa)}, Eq.6 a_dis {a_dis:.2f}, Eq.7 direction {'invalid' if not valid else 'valid'}, "
        f"witness outside Qwen cluster s_A {sA:.4f}); evidence class calibration-anchor (negative control). "
        f"Bounded Hub sweep: {counts['config_scanned']} configs from top-1500 by downloads after exclusions; "
        f"{counts['geometry_matches']} exact-geometry hits, all {counts['stealth_qwen25_14b_derivatives']} stealth Qwen2.5-14B derivatives ({', '.join(hits)}); no new independent negative found (bounded, not exhaustive)."
    )
    d["negative_control"] = {
        "control": nc["control"],
        "license_note": nc["license_note"],
        "pre_registration": nc["pre_registration"],
        "fetch": {
            "plan": ".scratch/pangu/wave34/negctl/plan_scout_ranged.json",
            "scope": "attention q/k/v/o weights (all 48 layers) + Llama RMS norms; no attention bias tensors exist (text_config.attention_bias=false); vision tower excluded",
            "bytes": 6040791040,
            "GiB": 5.63,
            "shards": 49,
            "tensors": 289,
            "status": "complete; per-window sha256 verified",
        },
        "readings": {
            "tensorlock": "tensorlock_negative_control_scout.json",
            "threshold": "threshold_negative_control_scout.json",
            "witness_orientation": "witness_orientation_negative_control_scout.json",
            "expectation_check": "negative_control_llama4_expectation_check.json",
            "s_msa": s_msa,
            "s_msa_per_role": per_role,
            "qps": qps,
            "qps_ci_95": qps_ci,
            "eq6_a_dis": a_dis,
            "eq7_S_a_to_b": S,
            "eq7_direction_valid": valid,
            "tau": r["tau"],
            "gate_pass_at_tau": r["gate_pass_at_tau"],
            "witness_pooled_s_A_svd": sA,
            "witness_pooled_s_B_svd": sB,
            "witness_s_A_ci_95": [ci_sA["lo"], ci_sA["hi"]],
            "witness_s_B_ci_95": [ci_sB["lo"], ci_sB["hi"]],
            "all_expectations_hold": True,
        },
        "structurally_inapplicable": {
            "bias_probe": "Llama 4 has no attention bias tensors (text_config.attention_bias=false)",
            "lni_probe": "Llama-style RMS norms; no Qwen norm-equivalent pairing. Norm weights were fetched for completeness (97 tensors) but the Qwen-lineage LNI probe is structurally inapplicable",
        },
        "bounded_sweep": {
            "report": "negative_control_hunt.json->bounded_sweep",
            "counts": counts,
            "hits": hits,
            "stealth_rule": "vocab_size==152064 and intermediate_size==13824 -> stealth Qwen2.5-14B derivative regardless of naming",
        },
    }
    rows = d["calibration_table"]["rows"]
    neg_json_rows = [
        {
            "statistic": "NEGATIVE_CONTROL_scout_s_msa",
            "subject_vs_anchor": "Qwen2.5-14B base vs Llama-4-Scout base",
            "value": s_msa,
            "ft_anchor": 0.9998281227384571,
            "pangu_independent_reference": 0.7428173397018382,
            "per_role": per_role,
            "tau": r["tau"],
            "gate_pass_at_tau": r["gate_pass_at_tau"],
            "path": "tensorlock_negative_control_scout.json->pairs[0].s_msa",
        },
        {
            "statistic": "NEGATIVE_CONTROL_scout_qps_element_aligned",
            "value": qps,
            "ft_anchor": 0.8494138444164744,
            "pangu_independent_reference": 0.006748834527922171,
            "ci_95": qps_ci,
            "path": "tensorlock_negative_control_scout.json->pairs[0].qps",
        },
        {
            "statistic": "NEGATIVE_CONTROL_scout_eq6_a_dis",
            "value": a_dis,
            "ft_anchor": 1.0640950875388764,
            "pangu_independent_reference": 87.50660730000858,
            "path": "tensorlock_negative_control_scout.json->pairs[0].ft_distance",
        },
        {
            "statistic": "NEGATIVE_CONTROL_scout_eq7_S_a_to_b",
            "value": S,
            "direction_valid": valid,
            "ft_anchor": 2.4632679234063797e-05,
            "ft_anchor_direction_valid": True,
            "path": "tensorlock_negative_control_scout.json->pairs[0].ft_direction",
        },
        {
            "statistic": "NEGATIVE_CONTROL_scout_witness_orientation_svd",
            "s_A": sA,
            "s_B": sB,
            "s_A_ci_95": [ci_sA["lo"], ci_sA["hi"]],
            "s_B_ci_95": [ci_sB["lo"], ci_sB["hi"]],
            "true_child_calibration_s_A": 0.25713335302144535,
            "true_child_calibration_s_B": 0.3495571727288741,
            "pangu_subject_s_A": 0.02666025179285943,
            "pangu_subject_s_B": 0.977435415280804,
            "path": "witness_orientation_negative_control_scout.json->pooled / bootstrap_ci",
        },
    ]
    rows.extend(neg_json_rows)
    d["calibration_table"]["note"] = (
        d["calibration_table"]["note"]
        + "; NEGATIVE_CONTROL_* rows are the Llama-4-Scout same-geometry independent negative (pre-registered; all expectations held)"
    )
    d["verdict"]["basis"].append(
        f"same-geometry independent negative control (Llama-4-Scout, from-scratch Meta MoE, pre-registered before bytes): "
        f"QPS {f4(qps)}, s_MSA {f4(s_msa)} (Pangu {0.7428:.4f}; FT anchor {0.9998:.4f}), Eq.6 {a_dis:.2f}, "
        f"Eq.7 direction {'invalid' if not valid else 'valid'}, witness outside Qwen cluster (s_A {sA:.4f} vs true child {0.2571:.4f}); "
        f"all pre-registered expectations held (negative_control_llama4_expectation_check.json)"
    )
    jpath.write_text(json.dumps(d, indent=1))
    print("[fold] verdict updated with Scout negative control")
    print(
        json.dumps(
            {
                "s_msa": s_msa,
                "qps": qps,
                "a_dis": a_dis,
                "S": S,
                "valid": valid,
                "sA": sA,
                "sB": sB,
                "hits": hits,
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
