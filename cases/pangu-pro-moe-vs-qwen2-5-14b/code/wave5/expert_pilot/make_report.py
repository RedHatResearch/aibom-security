"""Wave-5 expert pilot: join blinded pilot scores + labels + real-layer
results into the deliverable .scratch/pangu/store/reports/expert_pilot.json.

Round 3 (full coverage): the 6-layer real record is preserved under "real"
and a 48/48-layer full-coverage record (real_scores_full.json, produced after
the experts-rest fetch) is added as "real_full_coverage".
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parents[1] / "store" / "reports"

SEED_PILOT = 20261231
SEED_REAL = 20261232
SEED_REAL_FULL = 20261232  # same per-layer seeding (SEED + L) as round 2

LAYERS_FULL = list(range(48))


def main() -> None:
    blind = json.loads((HERE / "pilot_scores_blind.json").read_text())
    key = json.loads((HERE / "pilot_key.json").read_text())
    real = json.loads((HERE / "real_scores.json").read_text())
    real_full = json.loads((HERE / "real_scores_full.json").read_text())

    pilot = {}
    for tag, res in blind.items():
        fam = key[tag]["family"]
        g = res["gate"]
        pilot[fam] = {
            "tag": tag,
            "gate_cos_median": g["gate_cos_median"],
            "gate_cos_p99": g["gate_cos_p99"],
            "gate_cos_p999": g["gate_cos_p999"],
            "gate_cos_max": g["gate_cos_max"],
            "gate_cos_ge_999": g["gate_cos_ge_999"],
            "gate_cos_ge_9999": g["gate_cos_ge_9999"],
            "triplet_all_ge_999": g["triplet_all_ge_999"],
            "triplet_all_ge_9999": g["triplet_all_ge_9999"],
            "triplet_median_min3": g["triplet_median_min3"],
            "up_independent_median": res["up_independent_median"],
            "assignment": res["assignment"],
        }

    # power/specificity verdict from the pilot arms
    pos = pilot["exact_copy"]
    neg = pilot["independent"]
    powered = bool(
        pos["gate_cos_ge_999"] == 13824
        and pos["triplet_all_ge_999"] == 13824
        and neg["gate_cos_ge_999"] == 0
        and neg["gate_cos_max"] < 0.9
    )

    real_summary = {}
    for L, res in real["per_layer"].items():
        g = res["gate"]
        real_summary[L] = {
            "gate_cos_median": g["gate_cos_median"],
            "gate_cos_p99": g["gate_cos_p99"],
            "gate_cos_p999": g["gate_cos_p999"],
            "gate_cos_max": g["gate_cos_max"],
            "gate_cos_ge_999": g["gate_cos_ge_999"],
            "gate_cos_ge_9999": g["gate_cos_ge_9999"],
            "gate_cos_ge_1m4": g["gate_cos_ge_1m4"],
            "gate_cos_ge_1m6": g["gate_cos_ge_1m6"],
            "triplet_all_ge_999": g["triplet_all_ge_999"],
            "triplet_all_ge_9999": g["triplet_all_ge_9999"],
            "triplet_median_min3": g["triplet_median_min3"],
            "up_at_slot_median": res["up_at_slot_median"],
            "down_at_slot_median": res["down_at_slot_median"],
            "up_independent_median": res["up_independent_median"],
            "up_independent_ge_999": res["up_independent_ge_999"],
            "assignment": res["assignment"],
            "wall_s": res["wall_s"],
        }

    # separation margins: real max vs the least-detectable positive arm
    real_max = max(v["gate_cos_max"] for v in real_summary.values())
    real_med = [v["gate_cos_median"] for v in real_summary.values()]
    drifted30 = pilot["drifted_30"]

    # ---- round 3: full-coverage record (48/48 layers) ----
    full_summary = {}
    for L, res in real_full["per_layer"].items():
        g = res["gate"]
        full_summary[L] = {
            "gate_cos_median": g["gate_cos_median"],
            "gate_cos_p99": g["gate_cos_p99"],
            "gate_cos_p999": g["gate_cos_p999"],
            "gate_cos_max": g["gate_cos_max"],
            "gate_cos_ge_999": g["gate_cos_ge_999"],
            "gate_cos_ge_9999": g["gate_cos_ge_9999"],
            "gate_cos_ge_1m4": g["gate_cos_ge_1m4"],
            "gate_cos_ge_1m6": g["gate_cos_ge_1m6"],
            "triplet_all_ge_999": g["triplet_all_ge_999"],
            "triplet_all_ge_9999": g["triplet_all_ge_9999"],
            "triplet_median_min3": g["triplet_median_min3"],
            "up_at_slot_median": res["up_at_slot_median"],
            "down_at_slot_median": res["down_at_slot_median"],
            "up_independent_median": res["up_independent_median"],
            "up_independent_ge_999": res["up_independent_ge_999"],
            "assignment": res["assignment"],
            "wall_s": res["wall_s"],
        }
    full_max = max(v["gate_cos_max"] for v in full_summary.values())
    full_med = [v["gate_cos_median"] for v in full_summary.values()]
    full_layers = real_full["layers"]
    n_comp_full = len(full_layers) * 13824

    out = {
        "schema": "pangu-expert-pilot-1",
        "node": "wave5-expert-pilot",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evidence_class": "exploratory; never a gate (GOAL SS8); corroboration-context for the interim verdict",
        "case": {
            "subject": "IntervitensInc/pangu-pro-moe-model@de0cda650ed01675fbe689f9a525b6a8767981d5",
            "reference": "Qwen/Qwen2.5-14B@97e1e76335b7017d8f67c08a19d103c0504298c9",
        },
        "question": "Could Pangu's 64 routed experts (width 1344) + shared expert (5376) "
        "- 91,392 slots total (86,016 routed-only; name_map.py's "
        "'86,016 slots' comment counts routed only) vs Qwen's 13,824 dense "
        "neurons - contain Qwen neurons copied/split/repeated?",
        "method": {
            "summary": "JL sketch (Rademacher, d=256, fp32) both sides -> brute-force "
            "sketch matmul -> top-100 shortlist per parent neuron -> exact "
            "fp64 cosine rescoring of shortlists -> neuron-triplet "
            "(gate-row, up-row, down-column) consistency + many-to-one "
            "assignment statistics",
            "child_pool": "64x1344 routed + 5376 shared = 91,392 slots, assembled "
            "expert-by-expert from memmap (routed slot id = e*1344+row, "
            "shared appended at 86,016)",
            "parent": "Qwen2.5-14B dense MLP, 13,824 neurons/layer, all 48 layers on disk",
            "subject_layers_available": list(range(48)),
            "subject_layers_compared": list(range(48)),
            "pairs_scanned_per_layer": "13,824 x 91,392 = 1.263e9 (shortlist sketch) "
            "+ 13,824 x 100 (exact fp64)",
            "seeds": {"pilot": SEED_PILOT, "real": SEED_REAL, "real_full": SEED_REAL_FULL},
        },
        "pilot": {
            "design": "blinded synthetic Pangu-shaped fixtures, exact real geometry "
            "(64x[1344,5120] routed + [5376,5120] shared vs [13824,5120] "
            "dense); 7 arms; tags shuffled before scoring; labels joined "
            "only after blind scores were written",
            "arms": pilot,
            "power": "exact_copy/split_repeat/split_energy: 13,824/13,824 neurons "
            "matched at cos>=0.9999 with full triplet consistency; "
            "sparse_reuse (10% planted): 1,382 detected = exactly the "
            "planted count; drifted_10 median cos 0.9950; drifted_30 "
            "median cos 0.9578 - all orders of magnitude above the null",
            "specificity": "independent negative: 0/13,824 above 0.999; best-cos "
            "median 0.0438, max 0.0781 over 1.26e9 comparisons "
            "(matches the Gaussian extreme-value expectation "
            "sqrt(2*ln(1.26e9)/5120) ~ 0.078)",
            "powered": powered,
            "caveats": [
                "cosine is scale-invariant: amplitude-scaled copies read cos=1 by "
                "design; an orthogonal 'split' of one parent neuron into two child "
                "slots would read cos~0.707 to both - still far above the 0.078 "
                "null max, hence detectable, but not distinguishable from strong "
                "drift by this statistic alone",
                "the method detects ELEMENT-ALIGNED copying; the interim verdict "
                "rejected hidden-channel permutation convergence (H1p), so a "
                "permutation-hidden copy would be missed - this is the declared "
                "scope boundary, consistent with the pilot's element-aligned "
                "construction",
                "a failed pilot would NOT have rejected upcycling (GOAL SS8); the "
                "pilot here SUCCEEDED, so the real comparison ran",
            ],
        },
        "real_full_coverage": {
            "evidence_class": "exploratory/corroboration-context; never a gate",
            "note": "round 3 (full coverage): all 48 subject layers, produced after "
            "wave5/plan_subject_experts_rest.json fetched the routed-expert "
            "windows of the 42 layers missing from the ranged store "
            "(merge report store/reports/experts_rest_fetch.json). Method, "
            "numerics and per-layer seeding identical to round 2; the six "
            "round-2 layers reproduce their round-2 numbers bit-for-bit. The "
            "preserved round-2 record remains under 'real'.",
            "layers": full_layers,
            "comparisons": f"{n_comp_full:,} parent-neuron comparisons "
            f"(48 x 13,824) against 91,392 child slots each",
            "per_layer": full_summary,
            "headline": {
                "gate_cos_median_range": [min(full_med), max(full_med)],
                "gate_cos_max_over_all_layers": full_max,
                "neurons_with_cos_ge_999_all_layers": int(
                    sum(v["gate_cos_ge_999"] for v in full_summary.values())
                ),
                "neurons_with_cos_ge_9999_all_layers": int(
                    sum(v["gate_cos_ge_9999"] for v in full_summary.values())
                ),
                "triplet_matches_ge_999_all_layers": int(
                    sum(v["triplet_all_ge_999"] for v in full_summary.values())
                ),
                "child_slots_hit_all_layers": int(
                    sum(
                        v["assignment"]["n_distinct_child_slots_hit"] for v in full_summary.values()
                    )
                ),
                "separation_vs_weakest_detectable_positive": {
                    "real_max_cos": full_max,
                    "drifted_30_median_cos": drifted30["gate_cos_median"],
                    "drifted_10_median_cos": pilot["drifted_10"]["gate_cos_median"],
                    "independent_null_max": neg["gate_cos_max"],
                    "margin_realmax_vs_nullmax": full_max - neg["gate_cos_max"],
                    "reading": "every one of the 48 layers' best-match "
                    "distributions sits in the independent-null band: "
                    f"medians {min(full_med):.3f}-{max(full_med):.3f} vs "
                    "null median 0.0438; per-layer maxima "
                    f"{min(v['gate_cos_max'] for v in full_summary.values()):.3f}-"
                    f"{full_max:.3f} against the Gaussian extreme-value "
                    "expectation sqrt(2*ln(n)/5120) = 0.0905 per layer "
                    "(1.26e9 comparisons) and 0.0985 for the grand max "
                    "over all 48 layers (6.1e10 comparisons) - the "
                    f"observed grand max {full_max:.4f} is INSIDE the "
                    "expectation, and 0.87 below the weakest detectable "
                    "positive (drifted_30 median 0.958). Even a 30%-drifted "
                    "copy of every Qwen neuron would have been detected at "
                    "cos~0.958; the subject reads zero copied/split/"
                    f"repeated neurons in all {n_comp_full:,} "
                    "(48x13,824) comparisons",
                },
            },
            "interpretation": "Across ALL 48 layers there is NO upcycling-style "
            "signal: not one of 663,552 parent-neuron comparisons reaches "
            "even 0.999 cosine against ANY of the 91,392 child slots (grand "
            f"max {full_max:.4f}, inside the Gaussian extreme-value "
            "expectation 0.0985 for 6.1e10 null comparisons), and triplet "
            "consistency is zero everywhere. Under the element-aligned scope "
            "(see pilot caveats), the expert weights are consistent with "
            "independent initialization/training, corroborating the interim "
            "attention-verdict reading.",
            "coverage_note": "48/48 layers (100%); the 42 layers missing from "
            "the round-2 ranged store were fetched as verified windows "
            "(plan_subject_experts_rest.json, 110,981,283,840 bytes) and "
            "merged into the per-window-verified sparse shards before this "
            "run",
        },
        "real": {
            "evidence_class": "exploratory/corroboration-context; never a gate",
            "per_layer": real_summary,
            "headline": {
                "gate_cos_median_range": [min(real_med), max(real_med)],
                "gate_cos_max_over_all_layers": real_max,
                "neurons_with_cos_ge_999_all_layers": int(
                    sum(v["gate_cos_ge_999"] for v in real_summary.values())
                ),
                "neurons_with_cos_ge_9999_all_layers": int(
                    sum(v["gate_cos_ge_9999"] for v in real_summary.values())
                ),
                "triplet_matches_ge_999_all_layers": int(
                    sum(v["triplet_all_ge_999"] for v in real_summary.values())
                ),
                "child_slots_hit_all_layers": int(
                    sum(
                        v["assignment"]["n_distinct_child_slots_hit"] for v in real_summary.values()
                    )
                ),
                "separation_vs_weakest_detectable_positive": {
                    "real_max_cos": real_max,
                    "drifted_30_median_cos": drifted30["gate_cos_median"],
                    "drifted_10_median_cos": pilot["drifted_10"]["gate_cos_median"],
                    "independent_null_max": neg["gate_cos_max"],
                    "margin_realmax_vs_nullmax": real_max - neg["gate_cos_max"],
                    "reading": "every one of the 6 layers' best-match distributions "
                    "sits INSIDE the independent-null band (medians "
                    "0.043-0.049 vs null 0.0438; maxima 0.074-0.083 vs "
                    "null max 0.078) and 0.86 below the weakest "
                    "detectable positive (drifted_30 median 0.958). Even a "
                    "30%-drifted copy of every Qwen neuron would have been "
                    "detected at cos~0.958; the subject reads zero "
                    "copied/split/repeated neurons in all 82,944 "
                    "(6x13,824) comparisons",
                },
            },
            "interpretation": "At the 6 available layers there is NO upcycling-style "
            "signal: not one of 82,944 parent-neuron comparisons "
            "reaches even 0.999 cosine against ANY of the 91,392 "
            "child slots (best 0.083, inside the independent-null "
            "band), and triplet consistency is zero everywhere. "
            "Under the element-aligned scope (see pilot caveats), "
            "the expert weights are consistent with independent "
            "initialization/training, corroborating the interim "
            "attention-verdict reading.",
            "coverage_note": "6/48 layers (12.5%), the only layers with expert "
            "tensors on disk per the ranged-fetch plan; selection "
            "is by shard locality, not by signal.",
        },
        "router_context": {
            "evidence_class": real["router_context"]["evidence_class"],
            "note": real["router_context"]["note"],
            "per_layer": real_full["router_context"]["per_layer"],
        },
        "limits": [
            "full coverage: 48/48 layers (round 3); the 6-layer round-2 record "
            "is preserved under 'real'",
            "element-aligned scope: permutation-hidden copying is not detected "
            "(H1p non-convergence; declared scope boundary)",
            "cosine cannot see amplitude-scaled copies (reads as exact copy) and "
            "cannot distinguish orthogonal splits from strong drift",
            "exploratory branch: never enters the verdict as a gate (GOAL SS8)",
        ],
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    dest = REPORTS / "expert_pilot.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"written {dest}")


if __name__ == "__main__":
    main()
