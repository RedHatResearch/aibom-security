"""Wave-5 REAL run: subject expert MLPs vs Qwen dense MLP.

EXPLORATORY / corroboration-context only — never a gate (GOAL SS8).

Two records:
  * full coverage (48/48 layers) -> real_scores_full.json (round 3, after the
    experts-rest fetch merged the routed-expert windows of the 42 missing
    layers into the store; method/numerics identical to the 6-layer round)
  * the round-2 6-layer record (real_scores.json) is preserved unchanged.

Method identical to the powered pilot: JL sketch d=256 fp32 -> top-100
shortlist -> exact fp64 rescoring -> neuron-triplet consistency + many-to-one
assignment stats, per layer, with routed (64x1344) + shared (5376) pooled into
one 91,392-slot child pool.

Memory discipline: stream tensors; child assembled expert-by-expert from
memmap; one layer at a time; peak RSS target < 6 GB.

Also runs the tiny router tensors as corroboration context (labeled;
Router-Gram vs dense is structurally inapplicable - stated in report).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core as C  # noqa: E402

SEED = 20261232
LAYERS = list(range(48))  # full coverage: 48/48 layers (round 3)
SEED_6L = 20261232  # seed of the preserved 6-layer round-2 record


def router_context() -> dict:
    """Tiny router tensors, corroboration context only.

    Router-Gram (router-weight histogram similarity) is structurally
    inapplicable vs a dense model: the dense reference has NO router. We report
    only basic statistics (norms, entropy of row softmax) with the explicit
    structural-inapplicability label; no comparison score is computed.
    """
    out = {
        "evidence_class": "corroboration_context",
        "note": "Router-Gram vs dense is structurally inapplicable: the dense "
        "reference has no router. Reported as descriptive stats only; "
        "never a comparison score.",
        "per_layer": {},
    }
    for L in LAYERS:
        mm, meta = C.blobs.open_tensor(*C.SUBJ, f"model.layers.{L}.mlp.gate.weight")
        w = np.asarray(mm, dtype=np.float64)  # [64, 5120]
        row_nrm = np.linalg.norm(w, axis=1)
        mx = w.max(axis=1)
        mn = w.min(axis=1)
        mm2, _ = C.blobs.open_tensor(*C.SUBJ, f"model.layers.{L}.mlp.router_scale")
        rs = np.asarray(mm2, dtype=np.float64).ravel()  # [64]
        out["per_layer"][str(L)] = {
            "router_row_norm_min": float(row_nrm.min()),
            "router_row_norm_median": float(np.median(row_nrm)),
            "router_row_norm_max": float(row_nrm.max()),
            "router_row_max_w_median": float(np.median(mx)),
            "router_row_min_w_median": float(np.median(mn)),
            "router_scale_min": float(rs.min()),
            "router_scale_median": float(np.median(rs)),
            "router_scale_max": float(rs.max()),
            "router_scale_n_nonzero": int((rs != 0).sum()),
        }
        del mm, mm2, w, rs
    return out


def main() -> None:
    out = {
        "evidence_class": "exploratory_corroboration_context",
        "never_a_gate": True,
        "layers": LAYERS,
        "child_pool": "64x1344 routed + 5376 shared = 91392 slots",
        "parent": "Qwen2.5-14B dense MLP 13824 neurons",
        "per_layer": {},
    }
    for L in LAYERS:
        rng = np.random.default_rng(SEED + L)
        t0 = time.time()
        res = C.run_layer(C.REF[0], C.REF[1], C.SUBJ[0], C.SUBJ[1], L, rng)
        res["wall_s"] = round(time.time() - t0, 1)
        out["per_layer"][str(L)] = res
        g = res["gate"]
        print(
            f"L{L:2d} gate_med={g['gate_cos_median']:.4f} p99={g['gate_cos_p99']:.4f} "
            f"p999={g['gate_cos_p999']:.4f} max={g['gate_cos_max']:.6f} "
            f"ge999={g['gate_cos_ge_999']} ge9999={g['gate_cos_ge_9999']} "
            f"trip999={g['triplet_all_ge_999']} trip_med3={g['triplet_median_min3']:.4f} "
            f"({res['wall_s']}s)",
            flush=True,
        )
    out["router_context"] = router_context()
    (HERE / "real_scores_full.json").write_text(json.dumps(out, indent=1))
    print("real scores written (48 layers, full coverage)")


if __name__ == "__main__":
    main()
