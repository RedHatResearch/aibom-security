#!/usr/bin/env python3
"""Interim attention verdict assembler (Wave 3-4 final scoring node).

Assembles .scratch/pangu/store/reports/interim_verdict.json per GOAL.md §4
(INTERIM ATTENTION VERDICT checkpoint artifact) from the content-addressed
node reports. Reads ONLY existing reports; adds no new numerics. Applies the
frozen decision contract from preflight.md:

- Primary evidence: attention identity (byte-identity) + alignment outcome.
- Secondary: witness orientation (frozen 4-witness pool).
- Diagnostic: LN/norm, embeddings, tensorlock s_MSA/QPS/Eq6/Eq7.
- sigma-curve NEVER enters the verdict (demonstration-only, quarantined).

Every subject number is printed next to its anchor number with bootstrap CIs
(where the node report carries them). Output content-addressed under
.scratch/pangu/store/reports/, never /tmp.

Usage: .venv/bin/python .scratch/pangu/wave34/assemble_interim_verdict.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent  # .../aibom-security/.scratch/pangu/wave34
STORE = HERE.parent / "store"  # .../aibom-security/.scratch/pangu/store
REPORTS = STORE / "reports"
assert (REPORTS / "threshold_subject.json").exists(), REPORTS


def load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text())


def wit_summary(rep: dict) -> dict:
    """Per-witness rho/eta + pooled + LOO, verbatim from the node report."""
    return {
        "n_witnesses": rep.get("pooled", {}).get("n_witnesses"),
        "per_witness": [
            {
                "repo": w["repo_id"],
                "rho": w.get("rho"),
                "eta": w.get("eta"),
                "failure_tag": w.get("failure_tag"),
                "predicted_parent": w.get("predicted_parent"),
                "s_A": w.get("s_A"),
                "s_B": w.get("s_B"),
            }
            for w in rep.get("witnesses", [])
        ],
        "pooled": rep.get("pooled"),
        "leave_one_out": rep.get("leave_one_out"),
        "bootstrap_ci": rep.get("bootstrap_ci"),
    }


def main() -> int:
    utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    thr = load("threshold_subject.json")["pairs"][0]
    tl_subj = load("tensorlock_subject.json")["pairs"][0]
    tl_anchor = load("tensorlock_ft_anchor.json")["pairs"][0]
    align_idx = load("align.json")
    align_subj = load("align_subject.json")
    bias = load("bias.json")["summary"]
    lni = load("lni.json")
    wit_cal = load("witness_calibration_pangu.json")
    wit_ori = load("witness_orientation_pangu.json")
    sigma = load("sigma_curve.json")
    sigma_anchor = load("sigma_curve_ft_anchor.json")
    fidelity = load("fidelity.json")["verdict"]

    n_pool = wit_ori["pooled"]["n_witnesses"]

    doc = {
        "schema": "pangu-interim-verdict-1",
        "node": "wave34-final-score (interim attention verdict)",
        "generated_utc": utc,
        "case": {
            "subject": "IntervitensInc/pangu-pro-moe-model@de0cda650ed01675fbe689f9a525b6a8767981d5",
            "reference": "Qwen/Qwen2.5-14B@97e1e76335b7017d8f67c08a19d103c0504298c9",
            "anchor": "Qwen/Qwen2.5-14B-Instruct@cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8 (official FT of the reference)",
            "hypotheses": {
                "H0": "independent pretraining (Huawei denial 2025-07-05)",
                "H1": "attention copied from Qwen2.5-14B base, continued-trained (withdrawn arXiv:2507.03014v1)",
                "H1p": "copied with hidden-channel or head permutation",
            },
        },
        "preregistration": {
            "decision_contract": ".scratch/pangu/preflight.md (frozen 2026-12-29, before any weight byte read)",
            "discordance_policy": {
                "primary": "attention identity (bias byte-identity) + alignment outcome",
                "secondary": "witness orientation",
                "diagnostic": "LN/norm byte-identity, embeddings, tensorlock s_MSA/QPS/Eq6/Eq7",
                "sigma_curve": "NEVER enters the verdict (demonstration-only)",
            },
            "thresholds": load("threshold_subject.json")["registration"],
            "multiplicity": "gates: tensorlock s_MSA (attention identity, element-aligned) + alignment branch (primary); orientation (secondary); bias/lni byte-identity (corroboration/diagnostic)",
        },
        "coverage": {
            "subject_features": "483/483 tensors extracted (192 attn weights, 243 attn biases incl. 48 Pangu-only o_proj.bias, 97 norms, embed_tokens, lm_head)",
            "subject_shards": "29/29 ranged shards, per-window sha256 verified",
            "witness_pool": f"{n_pool}/4 frozen witnesses extracted and scored (deepcogito, OpenMath-Nemotron, legml fp32, Virtuoso-Small-v2); LOO pooling re-run complete",
            "probes": "bias 192/192 subject + 144/144 reference; norm 97/97 + 97/97; embeddings 33,308 token-string-aligned pairs; sweep cross-check mismatches 0 in every probe",
        },
        "fidelity_scope": {
            "status": fidelity["status"],
            "lfs_sha256_match": fidelity["lfs_sha256_match"],
            "small_files_sha256_match": fidelity["small_files_sha256_match"],
            "shard_samples_match": fidelity["shard_samples_match"],
            "note": "unofficial rehost; conclusions scoped to mirror revision de0cda650ed01675fbe689f9a525b6a8767981d5",
        },
        "gates": {
            "tensorlock_s_msa": {
                "evidence_class": "gate (element-aligned); reclassified diagnostic-strength because the alignment branch did not converge (GOAL §10.6)",
                "subject_s_msa": thr["s_msa"],
                "anchor_s_msa": thr["anchor_s_msa"],
                "tau": thr["tau"],
                "margin": thr["margin"],
                "gate": thr["gate"],
                "ci_95": thr["ci_s_msa_per_role"],
                "subject_per_role": tl_subj["s_msa"]["per_role"],
                "anchor_per_role": tl_anchor["s_msa"]["per_role"],
                "subject_qps_element_aligned": tl_subj["qps"]["qps"],
                "anchor_qps_element_aligned": tl_anchor["qps"]["qps"],
                "subject_qps_ci": tl_subj["qps"]["bootstrap_mean_ci"],
                "anchor_qps_ci": tl_anchor["qps"]["bootstrap_mean_ci"],
                "subject_eq6_a_dis": tl_subj["ft_distance"]["a_dis"],
                "anchor_eq6_a_dis": tl_anchor["ft_distance"]["a_dis"],
                "subject_eq7_S_a_to_b": tl_subj["ft_direction"]["S_a_to_b"],
                "anchor_eq7_S_a_to_b": tl_anchor["ft_direction"]["S_a_to_b"],
                "subject_eq7_direction_valid": tl_subj["ft_direction"]["a_to_b_valid"],
                "anchor_eq7_direction_valid": tl_anchor["ft_direction"]["a_to_b_valid"],
                "note": "s_MSA passes the pre-registered anchor-relative gate (0.7428 >= tau 0.6698) but is NOT CI-robust (95% CI lower bound 0.635 < tau; per-role q = 0.598 is below tau; only the 4-role mean passes). s_MSA is a layer-statistic shape correlation (per-layer std/skew/kurtosis Spearman) - the same statistical family as the quarantined sigma-curve, and the documented architecture-inflation mode. Every correspondence-sensitive companion statistic collapses: element-aligned QPS 0.0067 vs anchor 0.8494 (127x), Eq.6 a_dis 87.5 vs anchor 1.06 (82x), Eq.7 direction INVALID for base->subject while valid for base->anchor, rho_before ~ 0.000 on every layer/role.",
            },
            "alignment_h1p": {
                "evidence_class": "gate (primary)",
                "alignment_converged": align_idx["alignment_converged"],
                "verdict_counts": align_idx["verdict_counts"],
                "transfer_rho_median": align_idx["convergence"]["transfer_rho_median"],
                "null_rho_after_max": align_idx["convergence"]["null_rho_after_max"],
                "anchor_rho_after_median": align_idx["convergence"]["anchor_rho_after_median"],
                "perm_consistency": align_idx["convergence"]["perm_consistency"],
                "consequence": align_idx["consequence_for_downstream"],
                "note": "H1p REJECTED: the consensus permutation fails the pre-registered held-out transfer (median rho 0.13-0.26, at/below the null band max 0.25-0.32); v/o permutation consistency is 0.044-0.053 (chance level); a real hidden-channel/head permutation is layer-independent and must survive transfer. Per-layer refits overfit the free permutation+rotation DOF. Element-aligned statistics are reclassified; the permutation-invariant branch proceeds.",
            },
        },
        "probes": {
            "bias_byte_identity": {
                "evidence_class": "diagnostic (corroboration)",
                "subject_tensors_ok": bias["subject_tensors_ok"],
                "reference_tensors_ok": bias["reference_tensors_ok"],
                "pairs_compared": bias["name_matched_pairs_compared"],
                "exact_match": bias["exact_match"],
                "near_match_cos_gt_0.99": bias["near_match_cos_gt_0.99"],
                "different": bias["different"],
                "pangu_only_o_proj_bias": bias["pangu_only_o_proj_bias"],
                "sweep_gate_hash_mismatches": bias["sweep_gate"]["hash_mismatches"],
                "note": bias["note"],
            },
            "lni_norm_byte_identity": {
                "evidence_class": "diagnostic (corroboration)",
                "subject_tensors_ok": lni["norm"]["summary"]["subject_tensors_ok"],
                "reference_tensors_ok": lni["norm"]["summary"]["reference_tensors_ok"],
                "pairs_compared": lni["norm"]["summary"]["name_matched_pairs_compared"],
                "exact_match": lni["norm"]["summary"]["exact_match"],
                "near_match_cos_gt_0.99": lni["norm"]["summary"]["near_match_cos_gt_0.99"],
                "different": lni["norm"]["summary"]["different"],
                "sweep_gate_hash_mismatches": lni["norm"]["summary"]["sweep_gate"][
                    "hash_mismatches"
                ],
            },
            "embeddings_token_string_aligned": {
                "evidence_class": "diagnostic",
                "aligned_tokens": lni["embeddings"]["aligned_subset"]["n_tokens"],
                "cosine_summary": lni["embeddings"]["aligned_subset"]["cosine_summary"],
            },
        },
        "orientation": {
            "evidence_class": "secondary",
            "instrument_check": wit_cal["instrument_check"],
            "calibration_true_child_triple": wit_summary(wit_cal),
            "subject_triple": wit_summary(wit_ori),
            "pangu_side_witness_class": "EMPTY - no Pangu-family witness discoverable",
            "degenerate_orientation_rule": "not triggered: aligned Pangu attention is NOT nearly identical to Qwen (rho_before ~ 0.000, QPS 0.0067), so orientation is not degenerate (GOAL §7)",
            "reading": "Pooled SVD subspace overlap (ordering-invariant variant): subject s_A = 0.0267 [CI 0.021-0.035] vs s_B = 0.9774 [CI 0.935-1.000]; true-child calibration s_A = 0.257 vs s_B = 0.350. The base->subject delta shares almost NO top-16 subspace with any base->witness delta (10x below the true child's 0.257), while from the subject endpoint the base and every witness lie in the SAME subspace (saturation 0.977 vs the true child's 0.350). This is the outlier signature: Pangu sits far outside the Qwen-family cluster rather than between the base and its finetunes; its attention delta does not live in the family's finetuning-delta subspace. Every leave-one-out pool (n=3) reproduces this (s_A 0.022-0.032, s_B 0.956-0.999). Per-witness rho/eta are null under the <=0 guards in both triples (failure_tag 'neither') and are reported as measured.",
            "note_on_cos_variant": "The cos trace-term variant is affected by checkpoint-key ordering in the pair cache (parent vs child endpoint); the SVD subspace variant is invariant (V(-D) = V(D)) and is the variant the orientation reading rests on. The instrument_check (non-inversion on the true-child triple) passed on the same pipeline.",
        },
        "sigma_curve_quarantine": {
            "evidence_class": "demonstration-only",
            "never_enters_verdict": True,
            "subject_overall_r": sigma["overall"],
            "subject_per_role": sigma["per_role"],
            "anchor_overall_r": sigma_anchor["overall"],
            "anchor_ci": sigma_anchor["bootstrap_ci_overall_roles"],
            "rationale": sigma["rationale"],
            "note": "Reproduces the withdrawn arXiv:2507.03014v1 figure exactly (0.9271 vs the alleged 0.927) on the subject pair. The same instrument reads 0.99999998 on the true FT anchor and 0.515 on a proven-independent same-architecture pair in the Bilge run (0.85-0.95 saturation band for unrelated pairs). Quarantined: this number measures shared architecture geometry, not lineage.",
        },
        "pending_out_of_scope_for_interim": [
            "Wave-5 expert-lineage pilot (exploratory, never a gate; GOAL §8)",
            "deferred weight-backed upcycle KAT (wave1/adapter/kat.py; fixture blobs now on disk per Main)",
        ],
    }

    # ---- apply the frozen decision contract (preflight.md) ----
    gate_pass = thr["gate"] == "pass"
    aligned_converged = bool(align_idx["alignment_converged"])
    exact_bias = bias["exact_match"] > 0
    instrument_ok = wit_cal["instrument_check"]["status"] == "ok"

    # Primary: identity + alignment. Identity evidence absent, H1p rejected,
    # every anchor clean (no masked positive), orientation reads outlier.
    anchors_clean = (
        tl_anchor["gate"] == "pass"
        and tl_anchor["qps"]["qps"] > 0.8
        and tl_anchor["ft_direction"]["a_to_b_valid"]
        and instrument_ok
        and not align_subj["calibration"]["anchor"]["rho_after_median"].get("q", 0) < 0.99
    )

    if exact_bias:
        outcome = "inconclusive pending Pangu-side witness"
        basis = ["byte-identical tensors found (identity evidence)"]
    elif anchors_clean and not aligned_converged and not gate_pass:
        outcome = "consistent-with-independence"
    elif anchors_clean and not aligned_converged and gate_pass:
        # gate passes but the element-aligned foundation it presupposes is
        # reclassified (non-convergence + QPS collapse) -> discordance policy:
        # primary (identity+alignment) rules; gate number explained as the
        # documented architecture-inflation mode, anchor-referenced.
        outcome = "consistent-with-independence"
    else:
        outcome = "inconclusive"

    doc["verdict"] = {
        "outcome": outcome,
        "vocab": "consistent-with-derivation / consistent-with-independence / inconclusive",
        "discordance_resolution": "Primary (identity + alignment): zero byte-identity anywhere; H1p permutation branch rejected on the pre-registered held-out transfer; element-aligned statistics reclassified per GOAL §10.6 and they read zero (rho_before ~ 0.000, QPS 0.0067 vs anchor 0.849). The tensorlock s_MSA gate number passes (0.7428 >= tau 0.6698) but is not CI-robust (CI lo 0.635 < tau; per-role q 0.598 < tau) and, being a layer-statistic shape correlation, sits in the same architecture-inflation family as the quarantined sigma-curve - the anchor shows the instrument reads 0.9998 on true derivation, so the 0.74 band is the same-architecture unrelated regime, consistent with the Bilge independent-pair band (0.31 at 8B cross-width). Secondary (orientation): instrument valid (no inversion on the true child); subject reads the outlier signature (s_A 0.027 vs anchor 0.257; s_B 0.977 saturation). Discordance resolves toward independence on every correspondence-sensitive probe.",
        "basis": [
            "No anchor or inversion failure masked a positive signal: the FT anchor passed every instrument (s_MSA 0.9998, QPS 0.8494, align rho 0.9999, sigma 0.99999998, Eq.7 direction valid, witness instrument ok, no inversion), so the pipeline demonstrably detects derivation and did not.",
            "Zero byte-identity in every comparable class: 144/144 name-matched bias pairs different, 97/97 norm pairs different, 33,308 token-string-aligned embedding pairs with max cosine 0.059 (none > 0.5; mean 4.3e-5).",
            "H1p rejected: permutation alignment does not converge; consensus transfer rho 0.13-0.26 at/below the null band; v/o permutation consistency 0.04-0.05 (chance).",
            "Element-aligned statistics read zero: rho_before ~ 0.000 on every layer/role; QPS 0.0067 vs anchor 0.8494; Eq.6 a_dis 87.5 vs anchor 1.06; Eq.7 marks base->subject an INVALID parent->child direction (S = -0.048) while base->anchor is valid.",
            "Witness orientation (secondary): Pangu's attention delta shares 10x less subspace with Qwen-base finetuning deltas than the true child does (s_A 0.027 vs 0.257), and saturates the from-subject overlap (s_B 0.977 vs 0.350) - the outlier signature, stable under every leave-one-out pool.",
        ],
        "accusation_strongest_form_restated": {
            "sigma_curve_0.927": "reproduced exactly (0.9271) and quarantined: the instrument reads 0.99999998 on the true FT anchor and 0.85-0.95 for unrelated same-architecture pairs (Bilge: 0.515 proven-independent vs 0.990 true-FT at 8B); it measures architecture geometry, not lineage",
            "matching_dimensions": "real (48 layers, hidden 5120, 40 Q / 8 KV heads) but dimension matching is a prerequisite for comparison, not evidence of copying; the s_MSA 0.743 layer-statistic similarity is that shared geometry, while every correspondence-sensitive statistic reads zero",
            "transformers_code_reuse": "conceded by Huawei; code reuse is NOT weight evidence - stated explicitly so no reader conflates the two",
            "why_weight_evidence_does_not_support_derivation": "every identity- and correspondence-sensitive probe (byte-identity, element-aligned QPS / trace correlation, permutation transfer, witness delta-overlap, Eq.6/Eq.7 direction) reads zero or invalid, and the only high readings (sigma-curve 0.927, s_MSA 0.743) come from the two documented architecture-inflation statistics",
        },
        "missing_witness_class": "no Pangu-family witness discoverable - the Pangu-side witness class is empty. This constrains only derivation-consistent publications (frozen contract); it does not affect an independence-consistent reading.",
        "sigma_curve_excluded": "demonstration-only; never entered this verdict.",
        "scope": "conclusions scoped to the mirror revision (fidelity CONFIRMED vs official: 30/30 LFS sha256, 10/10 small files, 4/4 shard samples); no claims of legal fault; 'consistent-with-independence under the named probes plus anchors' wording per GOAL §1.",
    }

    out = REPORTS / "interim_verdict.json"
    out.write_text(json.dumps(doc, indent=2, default=float) + "\n")
    print(f"[interim] wrote {out}")
    print(f"[interim] verdict: {outcome}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
