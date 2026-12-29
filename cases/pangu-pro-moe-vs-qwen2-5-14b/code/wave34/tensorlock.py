#!/usr/bin/env python3
"""TensorLock s_MSA (+ QPS, Eq.6 distance, Eq.7 spectral entropy) — Pangu port.

Ports the Bilge-validated tensorlock pipeline
(.scratch/bilge/run_tensorlock.py + smokes/tensorlock/smoke.py) to the Pangu
blob store + feature store, per dag_parallelism.md §3 'tensorlock' bullets:

- s_MSA (Eq. 1): per-layer/per-role std-skew-kurtosis Spearman curves, from
  the feature store (extract node computed them with the identical
  np.std / scipy.stats skew / kurtosis calls the smoke uses). Scoring core
  = TL.msa_similarity, VERBATIM.
- QPS (Eq. 3): NMI on element-aligned layer weight vectors with the
  500k-stride cap — needs the raw weights (per-layer concat of q/k/v/o),
  streamed per-tensor from the blob store. Core = TL.qps_score, VERBATIM.
- Eq. 6 A_dis: per-layer block Frobenius norms, fp64, streamed. Core =
  TL.ft_distance, VERBATIM.
- Eq. 7 spectral entropy: H_sigma(W) from the FULL svdvals spectrum stored
  by the extract node (scipy gesvd at extract time — the Bilge-approved
  svdvals-for-svd swap, values identical). NEVER Gram+eigsh top-k for
  entropy (pre-registered guard, dag_parallelism.md §3). Direction score
  core = TL.ft_direction_score, VERBATIM, on stored spectra.
- Per-layer/per-role curves reported, not one scalar (GOAL §9).

Roles: comparable attention weights q/k/v/o only (adapter contract:
comparability.json). o_proj.bias is Pangu-only (evidence-only, excluded
here); embed/lm_head are token-string-only (excluded).

Inputs: two checkpoints' feature dirs (+ blob store for QPS).
Output: .scratch/pangu/store/reports/tensorlock_<pair>.json

Usage:
  .venv/bin/python .scratch/pangu/wave34/tensorlock.py \
      <repoA>@<revA> <repoB>@<revB> [--label LABEL] [--no-qps]
  Aliases: ref / anchor / subject.

Numerics contract: every scalar is produced either by a smokes/ core
function invoked unchanged, or by the extract node's feature computation
(already Bilge-verified; see verify_fixtures.py for the measured record).
This file introduces NO new numerics — I/O adaptation only.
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
from core import Ckpt, TL  # noqa: E402

MSA_ROLES = core.MSA_ROLES


def resolve_ckpt(spec: str) -> Ckpt:
    """'org/repo@rev' | feature-dir name | one of ref/anchor/subject."""
    aliases = {
        "ref": (core.REF, core.REF_REV),
        "anchor": (core.ANCHOR, core.ANCHOR_REV),
        "subject": (core.SUBJECT, core.SUBJECT_REV),
    }
    if spec in aliases:
        repo, rev = aliases[spec]
        return Ckpt(repo, rev)
    if "@" in spec and "/" in spec.split("@")[0]:
        repo, rev = spec.rsplit("@", 1)
        return Ckpt(repo, rev)
    d = core.FEATURE_ROOT / spec
    if not d.is_dir():
        raise SystemExit(f"cannot resolve checkpoint spec {spec!r}")
    repo, rev = blobs_repo_of(d.name)
    return Ckpt(repo, rev)


def blobs_repo_of(dirname: str) -> tuple[str, str]:
    import blobs

    return blobs.repo_of(dirname)


# ---------------------------------------------------------------------------
# Feature-store -> smoke-core adapters (pure I/O)
# ---------------------------------------------------------------------------


def msa_features_from_store(ckpt: Ckpt, names: list[str]) -> dict:
    """TL.msa_features shape: role -> {std, skew, kurtosis} over layers,
    assembled from the stored per-tensor stats. Values identical to what
    TL.msa_features would compute on the raw tensors (the extract node used
    the same np.std/skew/kurtosis on the same fp32 decode)."""
    return core.msa_role_curves(ckpt, names)


def entropy_table_from_store(ckpt: Ckpt, names: list[str]) -> dict[str, list[float]]:
    """TL._entropy_table shape: role -> [H_sigma per layer], from stored
    full svdvals (Eq. 7 scope; gesvd at extract time)."""
    table: dict[str, list[float]] = {}
    for role in MSA_ROLES:
        vals = []
        for name in names:
            _layer, r = core.tensor_layer_role(name)
            if r != role:
                continue
            f = ckpt.feature(name)
            vals.append(float(f["spectral_entropy"]))
        if vals:
            table[role] = vals
    return table


def load_msa_matrices(ckpt: Ckpt, names: list[str]) -> dict:
    """TL.Matrices shape: role -> [per-layer 2-D fp32 arrays] — raw weights
      streamed per-tensor from the blob store (only needed for QPS and Eq. 6,
    which have no stored-feature shortcut). Memory: one layer's q/k/v/o
      at 5120² fp32 = 400 MiB, released after each layer."""
    mats: dict[str, list[np.ndarray]] = {}
    for role in MSA_ROLES:
        mats[role] = []
    for name in names:
        layer, role = core.tensor_layer_role(name)
        w = core.read_attention_weight(ckpt, name)
        mats[role].append((layer, w))
    for role in MSA_ROLES:
        mats[role] = [w for _l, w in sorted(mats[role], key=lambda t: t[0])]
    return mats


# ---------------------------------------------------------------------------
# Per-layer / per-role curve assembly (GOAL §9: curves, not one scalar)
# ---------------------------------------------------------------------------


def per_role_spearman_curves(feat_a: dict, feat_b: dict) -> dict:
    """GOAL §9 per-layer/per-role curves for s_MSA:
    - per-role mean over the three features (the exact per_role block of
      TL.msa_similarity — the only numbers the gate reads);
    - per-(role, feature) Spearman over the L_min prefix;
    - the underlying per-layer feature vectors for BOTH sides (the raw
      curves every Spearman is computed from — for the record).
    """
    sim = TL.msa_similarity(feat_a, feat_b)
    curves = {"s_msa_score": sim["score"], "per_role_mean": sim["per_role"]}
    for role in MSA_ROLES:
        if role not in feat_a or role not in feat_b:
            continue
        curves[f"layers_{role}_a"] = feat_a[role]["std"].tolist()
        curves[f"layers_{role}_b"] = feat_b[role]["std"].tolist()
        for feat in ("std", "skew", "kurtosis"):
            va, vb = feat_a[role][feat], feat_b[role][feat]
            n = min(va.size, vb.size)
            if n == 0:
                continue
            curves[f"curve_{role}_{feat}_spearman"] = float(TL._safe_spearman(va[:n], vb[:n]))
    return curves


def entropy_curve_detail(tab_a: dict, tab_b: dict) -> dict:
    """Per-role mean H-diff, per-layer diff curves, and both sides' H_sigma
    vectors (GOAL §9 per-layer/per-role curves)."""
    out = TL.ft_direction_score(tab_a, tab_b)
    roles = [r for r in MSA_ROLES if r in tab_a and r in tab_b]
    for role in roles:
        n = min(len(tab_a[role]), len(tab_b[role]))
        out[f"per_layer_diff_{role}"] = [tab_b[role][li] - tab_a[role][li] for li in range(n)]
        out[f"per_layer_H_a_{role}"] = list(tab_a[role][:n])
        out[f"per_layer_H_b_{role}"] = list(tab_b[role][:n])
    return out


# ---------------------------------------------------------------------------
# Main pair scoring
# ---------------------------------------------------------------------------


def run_pair(a: Ckpt, b: Ckpt, label: str, run_qps: bool = True) -> dict:
    t0 = time.perf_counter()
    names_a = core.load_attention_weight_names(a)
    names_b = core.load_attention_weight_names(b)
    common = [n for n in names_a if n in set(names_b)]
    only_a = [n for n in names_a if n not in set(names_b)]
    only_b = [n for n in names_b if n not in set(names_a)]
    if not common:
        raise SystemExit(f"no common attention-weight tensors between {a.key} and {b.key}")

    entry: dict = {
        "label": label,
        "a": {"repo": a.repo, "revision": a.revision},
        "b": {"repo": b.repo, "revision": b.revision},
        "n_common": len(common),
        "dropped_a_only": only_a,
        "dropped_b_only": only_b,
    }

    # --- Eq. 1 s_MSA (feature store; pure CPU-stat) ---
    feat_a = msa_features_from_store(a, common)
    feat_b = msa_features_from_store(b, common)
    sim = TL.msa_similarity(feat_a, feat_b)
    entry["s_msa"] = {
        "score": sim["score"],
        "per_role": sim["per_role"],
        "curves": per_role_spearman_curves(feat_a, feat_b),
    }
    # per-role skew/kurtosis vectors (std already in curves.layers_*)
    for role in MSA_ROLES:
        if role in feat_a and role in feat_b:
            for feat in ("skew", "kurtosis"):
                entry["s_msa"]["curves"][f"{feat}_{role}_a"] = feat_a[role][feat].tolist()
                entry["s_msa"]["curves"][f"{feat}_{role}_b"] = feat_b[role][feat].tolist()
    gate_pass = sim["score"] >= TL.TAU_CONN
    entry["gate"] = "pass" if gate_pass else "fail"
    entry["gate_threshold"] = TL.TAU_CONN

    # --- Eq. 7 spectral entropy direction (stored full spectra) ---
    tab_a = entropy_table_from_store(a, common)
    tab_b = entropy_table_from_store(b, common)
    fwd = TL.ft_direction_score(tab_a, tab_b)
    rev = TL.ft_direction_score(tab_b, tab_a)
    entry["ft_direction"] = {
        "S_a_to_b": fwd["S"],
        "a_to_b_valid": fwd["direction_valid"],
        "S_b_to_a": rev["S"],
        "sign_agrees_effective_rank_form": fwd["sign_agrees_effective_rank_form"],
        "S_effective_rank_form": fwd["S_effective_rank_form"],
        "per_role": fwd["per_role"],
        "curves": entropy_curve_detail(tab_a, tab_b),
    }

    # --- Eq. 6 distance (raw weights, streamed; context only) ---
    mats_a = load_msa_matrices(a, common)
    mats_b = load_msa_matrices(b, common)
    entry["ft_distance"] = TL.ft_distance(mats_a, mats_b)

    # --- Eq. 3 QPS (raw weights, streamed) ---
    if run_qps:
        entry["qps"] = TL.qps_score(mats_a, mats_b)
    else:
        entry["qps"] = None

    # --- bootstrap CIs on the summary scalars (GOAL §6; seeded) ---
    entry["confidence_intervals"] = {
        "s_msa_per_role_mean": core.bootstrap_ci(list(sim["per_role"].values())),
        "ft_direction_per_role_mean": core.bootstrap_ci([v for v in fwd["per_role"].values()]),
    }
    if run_qps and isinstance(entry["qps"], dict) and entry["qps"].get("qps") is not None:
        # per-layer NMI resample: rebuild the per-layer vector, bootstrap mean
        per_layer = []
        n_layers = min(len(mats_a[r]) for r in mats_a)
        for li in range(n_layers):
            vp = TL._layer_vector(mats_a, li)
            vc = TL._layer_vector(mats_b, li)
            idx = TL._stride_indices(vp.size, TL.NMI_SAMPLE_CAP)
            per_layer.append(TL.nmi(vp[idx], vc[idx], TL.QPS_BINS))
        entry["qps"]["per_layer_values"] = per_layer
        entry["qps"]["bootstrap_mean_ci"] = core.bootstrap_ci(per_layer)

    entry["params"] = {
        "tau_conn": TL.TAU_CONN,
        "qps_bins": TL.QPS_BINS,
        "nmi_sample_cap": TL.NMI_SAMPLE_CAP,
        "roles": list(MSA_ROLES),
    }
    entry["compute_seconds"] = round(time.perf_counter() - t0, 1)
    return entry


def main() -> None:
    ap = argparse.ArgumentParser(description="TensorLock port (Pangu case)")
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--label", default=None)
    ap.add_argument("--no-qps", action="store_true", help="skip Eq.3 QPS (raw-weight NMI)")
    args = ap.parse_args()

    a = resolve_ckpt(args.a)
    b = resolve_ckpt(args.b)
    label = args.label or f"{a.key}_vs_{b.key}"
    entry = run_pair(a, b, label, run_qps=not args.no_qps)

    out = {
        "node": "wave34-tensorlock",
        "method": "tensorlock s_MSA + QPS + Eq.6 + Eq.7 (Bilge-ported)",
        "paper": "TensorLock (Wu et al., ISSTA 2026), doi:10.1145/3832119",
        "comparability": "q/k/v/o weights only (adapter comparability.json)",
        "pairs": [entry],
    }
    name = f"tensorlock_{label}.json".replace("/", "_")
    p = core.write_report(name, out)
    print(f"[tensorlock] wrote {p}")
    print(
        f"[tensorlock] {label}: s_MSA={entry['s_msa']['score']:.4f} "
        f"gate={entry['gate']} S={entry['ft_direction']['S_a_to_b']:.6g} "
        f"a_dis={entry['ft_distance'].get('a_dis')}"
    )


if __name__ == "__main__":
    main()
