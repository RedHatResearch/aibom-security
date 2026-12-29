#!/usr/bin/env python3
"""σ-curve reproduction — Pangu port, DEMONSTRATION-ONLY.

Ports smokes/intrinsic-fingerprint/smoke.py (withdrawn arXiv:2507.03014
recipe) to the Pangu feature store: per-layer std of q/k/v/o attention
weights — a strict subset of the tensorlock msa_features (std curve), so
this SHARES the feature pass and never re-reads weights
(dag_parallelism.md §3 'σ-curve repro' bullet).

EVIDENCE CLASS: demonstration-only. This statistic is the documented
false-positive mode (Bilge: r = 0.515 on an independent pair vs 0.990 on
the FT anchor — architecture-inflated, .scratch/bilge/results/STATUS.md).
NOTHING in this script feeds the verdict; it exists to reproduce that
failure mode on the Pangu pair for the record.

Output: .scratch/pangu/store/reports/sigma_curve.json with
evidence_class=demonstration-only on every top-level key path.

Usage:
  .venv/bin/python .scratch/pangu/wave34/fp_repro.py <A> <B>   (ckpt specs)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import core  # noqa: E402
from core import Ckpt  # noqa: E402

ROLES = core.MSA_ROLES  # q/k/v/o — the smoke's sigma scope


def sigma_curves(ckpt: Ckpt, names: list[str]) -> dict[str, np.ndarray]:
    """Per-role per-layer std from stored stats (same values as the smoke's
    np.std on the raw tensors; the extract node used np.std on the same
    fp32 decode). Layer order fixed by the name sort."""
    curves: dict[str, list[float]] = {r: [] for r in ROLES}
    for name in names:
        _l, role = core.tensor_layer_role(name)
        f = ckpt.feature(name)
        curves[role].append(float(f["stats"]["std"]))
    return {r: np.asarray(v, dtype=np.float64) for r, v in curves.items() if v}


def zscore(x: np.ndarray) -> np.ndarray:
    std = float(np.std(x))
    if std == 0:
        return x * 0.0
    return (x - float(np.mean(x))) / std


def interpolate_to(a: np.ndarray, length: int) -> np.ndarray:
    if len(a) == length:
        return a
    xs = np.linspace(0, len(a) - 1, num=length)
    idx = np.arange(len(a))
    return np.interp(xs, idx, a)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """smokes/intrinsic-fingerprint/smoke.py pearson, verbatim."""
    if len(a) != len(b):
        shorter, longer = (a, b) if len(a) < len(b) else (b, a)
        a = interpolate_to(shorter, len(longer))
        b = longer
    za, zb = zscore(a), zscore(b)
    return float(np.corrcoef(za, zb)[0, 1])


def compare(a: Ckpt, b: Ckpt) -> dict:
    names_a = core.load_attention_weight_names(a)
    names_b = core.load_attention_weight_names(b)
    common = [n for n in names_a if n in set(names_b)]
    ca = sigma_curves(a, common)
    cb = sigma_curves(b, common)
    per_role = {r: pearson(ca[r], cb[r]) for r in ca if r in cb}
    overall = float(np.mean(list(per_role.values()))) if per_role else None
    return {
        "overall": overall,
        "per_role": per_role,
        "curves": {
            "a": {r: v.tolist() for r, v in ca.items()},
            "b": {r: v.tolist() for r, v in cb.items()},
        },
        "bootstrap_ci_overall_roles": (
            core.bootstrap_ci(list(per_role.values())) if per_role else None
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="σ-curve repro (demonstration-only)")
    ap.add_argument("a", help="ckpt spec: ref|anchor|subject|org/repo@rev")
    ap.add_argument("b")
    args = ap.parse_args()

    sys.path.insert(0, str(HERE))
    from tensorlock import resolve_ckpt

    a = resolve_ckpt(args.a)
    b = resolve_ckpt(args.b)
    t0 = time.perf_counter()
    out = {
        "node": "wave34-fp-repro",
        "method": "intrinsic-fingerprint sigma-curve (withdrawn arXiv:2507.03014 recipe)",
        "evidence_class": "demonstration-only",
        "never_enters_verdict": True,
        "rationale": "documented false-positive mode (Bilge r=0.515 independent vs 0.990 FT); reproduced for the record",
        "a": {"repo": a.repo, "revision": a.revision},
        "b": {"repo": b.repo, "revision": b.revision},
        **compare(a, b),
        "compute_seconds": round(time.perf_counter() - t0, 1),
    }
    p = core.write_report("sigma_curve.json", out)
    print(f"[fp-repro] wrote {p} (evidence_class=demonstration-only)")
    print(f"[fp-repro] overall r = {out['overall']} per_role = {out['per_role']}")


if __name__ == "__main__":
    main()
