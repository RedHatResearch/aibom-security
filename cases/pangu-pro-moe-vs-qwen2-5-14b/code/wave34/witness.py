#!/usr/bin/env python3
"""Witness orientation + true-child calibration — Pangu port (Wave 4).

Ports the Bilge-validated witness pipeline
(.scratch/bilge/run_witness_overlap.py + run_witness_calibration.py over
smokes/witness-overlap/smoke.py) to the Pangu feature store.

ORDER IS FIXED (GOAL §7 / dag_parallelism.md §2 Wave 4):
  1. TRUE-CHILD CALIBRATION TRIPLE FIRST: parent = ref (Qwen2.5-14B base),
     child = anchor (Qwen2.5-14B-Instruct — the documented official FT of
     the base), witnesses = the frozen Qwen-side pool. The witnesses must
     orient the true child correctly (predicted parent = base); if they
     INVERT instead, the instrument is broken and the subject orientation
     is marked invalid-calibration, never scored as evidence.
  2. SUBJECT ORIENTATION: parent = ref, child = subject (Pangu), same
     witnesses, per-witness rho/eta + leave-one-out pooling.

Numerics (all Bilge-verified; nothing new here):
- Per-tensor cos: trace-term decomposition. The Bilge runner computed
  trXX/trYY/trXY per (pair, tensor) on fp64 casts; here the extract node
  precomputed trXX per tensor (same convention) and this port computes the
  pair cross-term trXY = sum(x*y) on fp64 casts streamed from the blob
  store — the same bilinear form, accumulated in the same dtype. The delta
  algebra (d2 = aa+bb-2ab, num = bw-ab-aw+aa) is verbatim Bilge.
- svd variant: per-pair delta Gram + eigsh top-k basis with the Bilge
  deterministic v0 and full-eigh fallback (gram_topk stored per TENSOR is
  NOT usable for deltas — the delta basis is computed here from the raw
  weights; basis k = 16, the Bilge/paper K, not the extract TOP_K=256).
- rho/eta: concatenated-delta accumulators (num_a, d2_ab_sum, d2_aw_sum),
  exact Bilge algebra.
- Aggregation: WO._block_mean / WO._aggregate / WO._predicted, verbatim.

Witness basis note: per the smoke, right-singular bases of DELTAS are
needed, so per-(pair, tensor) Grams are formed here from raw weights
(fp64), one pair at a time (one-heavy-node discipline: peak RSS one
200 MiB Gram + streamed tensors).

Usage:
  .venv/bin/python .scratch/pangu/wave34/witness.py calibrate
  .venv/bin/python .scratch/pangu/wave34/witness.py orient [--pool pool.json]
  .venv/bin/python .scratch/pangu/wave34/witness.py all
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sla
import scipy.sparse.linalg as spla

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import core  # noqa: E402
from core import Ckpt, WO  # noqa: E402

K = 16  # paper/Bilge K for delta bases (v0 built at basis time)


# ---------------------------------------------------------------------------
# Per-pair jobs (Bilge _pair_job / _topk_basis, verbatim algebra)
# ---------------------------------------------------------------------------


def _topk_basis(delta: np.ndarray, k: int = K) -> np.ndarray | None:
    """Bilge run_witness_overlap._topk_basis verbatim: eigsh on the smaller
    Gram side, deterministic v0, full-eigh ARPACK fallback."""
    m, n = delta.shape
    if float((delta * delta).sum()) == 0.0:
        return None
    kk = max(1, min(k, m, n))
    d = min(m, n)
    v0 = (np.arange(1, d + 1, dtype=np.float64) / np.sqrt(d * 1.0)) * np.sqrt(2.0)
    v0 = v0 / np.linalg.norm(v0)
    try:
        if n <= m:
            gram = delta.T @ delta
            w, vec = spla.eigsh(gram, k=kk, which="LA", v0=v0, tol=0)
            return vec[:, np.argsort(w)[::-1]]
        gram = delta @ delta.T
        w, u_k = spla.eigsh(gram, k=kk, which="LA", v0=v0, tol=0)
        u_k = u_k[:, np.argsort(w)[::-1]]
        v, _ = np.linalg.qr(delta.T @ u_k)
        return v
    except spla.ArpackError:
        if n <= m:
            gram = delta.T @ delta
            _, vec = sla.eigh(gram)
            return vec[:, -kk:][:, ::-1]
        gram = delta @ delta.T
        _, vec = sla.eigh(gram)
        u_k = vec[:, -kk:][:, ::-1]
        v, _ = np.linalg.qr(delta.T @ u_k)
        return v


class PairCache:
    """trXX/trYY/trXY + delta basis per (unordered pair, tensor).
    V(−Δ)=V(Δ), so each unordered pair is computed once."""

    def __init__(self) -> None:
        self.tr: dict[tuple[str, str, str], tuple[float, float, float]] = {}
        self.basis: dict[tuple[str, str, str], np.ndarray | None] = {}
        self._tensors: dict[tuple[str, str], np.ndarray] = {}

    def _tensor64(self, ckpt: Ckpt, name: str) -> np.ndarray:
        key = (ckpt.key, name)
        if key not in self._tensors:
            w32 = core.read_attention_weight(ckpt, name)
            self._tensors[key] = w32.astype(np.float64)
        return self._tensors[key]

    def terms(self, x: Ckpt, y: Ckpt, name: str) -> tuple[float, float, float]:
        """(trXX(x), trXX(y)=trYY, trXY) — trXX from the stored fp64 feature
        (extract node, same convention), cross-term streamed here."""
        lo, hi = (x, y) if x.key <= y.key else (y, x)
        key = (lo.key, hi.key, name)
        if key not in self.tr:
            fx = lo.feature(name)["trace"]["trXX"]
            fy = hi.feature(name)["trace"]["trXX"]
            a = self._tensor64(lo, name)
            b = self._tensor64(hi, name)
            trxy = float((a * b).sum())
            self.tr[key] = (float(fx), float(fy), trxy)
        return self.tr[key]

    def delta_basis(self, x: Ckpt, y: Ckpt, name: str) -> np.ndarray | None:
        lo, hi = (x, y) if x.key <= y.key else (y, x)
        key = (lo.key, hi.key, name)
        if key not in self.basis:
            a = self._tensor64(lo, name)
            b = self._tensor64(hi, name)
            self.basis[key] = _topk_basis(b - a)
        return self.basis[key]

    def evict_tensors(self) -> None:
        """Free the raw fp64 cache between witness passes (RSS discipline)."""
        self._tensors.clear()


# ---------------------------------------------------------------------------
# Triple scoring (Bilge main-loop algebra, feature-store I/O)
# ---------------------------------------------------------------------------


def score_triple(
    parent: Ckpt,
    child: Ckpt,
    witnesses: list[tuple[Ckpt, str]],
    names: list[str],
) -> dict:
    """Per-witness s_A/s_B (cos+svd), rho/eta, failure tags, pooled +
    leave-one-out pooling. Algebra verbatim from
    .scratch/bilge/run_witness_overlap.py main(); aggregation and
    prediction via the WO core, verbatim."""
    cache = PairCache()

    # Phase 1: {parent, child} pair-set once (reused by every witness)
    set_pc = {n: cache.terms(parent, child, n) for n in names}

    witness_results: list[dict] = []
    pooled: dict[str, list[float]] = {"cos_A": [], "cos_B": [], "svd_A": [], "svd_B": []}
    for w_ckpt, w_kind in witnesses:
        tw = time.perf_counter()
        cos_a: dict[str, float | None] = {}
        cos_b: dict[str, float | None] = {}
        svd_a: dict[str, float | None] = {}
        svd_b: dict[str, float | None] = {}
        # rho/eta accumulators (concatenated-delta equivalents)
        num_a = 0.0  # <delta_pc, delta_pw>
        d2_pc_sum = 0.0
        d2_pw_sum = 0.0
        for name in names:
            aa, bb, ab = set_pc[name]
            # terms(parent, witness) / terms(child, witness)
            _pa, ww, aw = cache.terms(parent, w_ckpt, name)
            _cb, _wb, bw = cache.terms(child, w_ckpt, name)
            d2_pc = aa + bb - 2.0 * ab
            d2_pw = aa + ww - 2.0 * aw
            d2_cw = bb + ww - 2.0 * bw
            # <delta_pc, delta_pw> = tr(BW) - tr(AB) - tr(AW) + tr(AA)
            num_pw = bw - ab - aw + aa
            # <delta_cp, delta_cw> = tr(AW) - tr(AB) - tr(BW) + tr(BB)
            num_cw = aw - ab - bw + bb
            # <=0 guard: fp64 cancellation can make a near-zero delta's
            # squared norm round to exactly 0 or below; Bilge's ==0 guard
            # covered the exact case, this covers the rounding case too.
            cos_a[name] = None if d2_pc <= 0.0 or d2_pw <= 0.0 else num_pw / np.sqrt(d2_pc * d2_pw)
            cos_b[name] = None if d2_pc <= 0.0 or d2_cw <= 0.0 else num_cw / np.sqrt(d2_pc * d2_cw)
            v_pc = cache.delta_basis(parent, child, name)
            v_pw = cache.delta_basis(parent, w_ckpt, name)
            v_cw = cache.delta_basis(child, w_ckpt, name)
            svd_a[name] = (
                None
                if v_pc is None or v_pw is None
                else float(np.sum((v_pw.T @ v_pc) ** 2) / min(v_pc.shape[1], v_pw.shape[1]))
            )
            svd_b[name] = (
                None
                if v_pc is None or v_cw is None
                else float(np.sum((v_cw.T @ v_pc) ** 2) / min(v_pc.shape[1], v_cw.shape[1]))
            )
            num_a += num_pw
            d2_pc_sum += d2_pc
            d2_pw_sum += d2_pw

        s_a = {"cos": WO._aggregate(cos_a), "svd": WO._aggregate(svd_a)}
        s_b = {"cos": WO._aggregate(cos_b), "svd": WO._aggregate(svd_b)}
        predicted = {
            variant: WO._predicted(
                {parent.key: s_a[variant], child.key: s_b[variant]}, (parent.key, child.key)
            )
            for variant in ("cos", "svd")
        }
        rho = (
            None if d2_pc_sum <= 0.0 or d2_pw_sum <= 0.0 else num_a / np.sqrt(d2_pc_sum * d2_pw_sum)
        )
        eta = None if d2_pc_sum <= 0.0 or d2_pw_sum < 0.0 else np.sqrt(d2_pw_sum / d2_pc_sum)
        tag = "neither"
        if (
            rho is not None
            and rho >= WO.RHO_THRESHOLD
            and eta is not None
            and eta >= WO.ETA_THRESHOLD
        ):
            tag = "both"
        elif rho is not None and rho >= WO.RHO_THRESHOLD:
            tag = "high-rho"
        elif eta is not None and eta >= WO.ETA_THRESHOLD:
            tag = "high-eta"

        witness_results.append(
            {
                "repo_id": w_ckpt.repo,
                "revision": w_ckpt.revision,
                "kind": w_kind,
                "status": "scored",
                "s_A": s_a,
                "s_B": s_b,
                "per_role": {
                    "s_A": {"cos": WO._block_mean(cos_a), "svd": WO._block_mean(svd_a)},
                    "s_B": {"cos": WO._block_mean(cos_b), "svd": WO._block_mean(svd_b)},
                },
                "predicted_parent": predicted,
                "rho": rho,
                "eta": eta,
                "failure_tag": tag,
                "seconds": round(time.perf_counter() - tw, 1),
            }
        )
        for variant in ("cos", "svd"):
            if s_a[variant] is not None:
                pooled[f"{variant}_A"].append(s_a[variant])
            if s_b[variant] is not None:
                pooled[f"{variant}_B"].append(s_b[variant])
        cache.evict_tensors()

    pooled_scores = {
        "s_A": {"cos": WO._mean(pooled["cos_A"]), "svd": WO._mean(pooled["svd_A"])},
        "s_B": {"cos": WO._mean(pooled["cos_B"]), "svd": WO._mean(pooled["svd_B"])},
    }
    pooled_predicted = {
        variant: WO._predicted(
            {parent.key: pooled_scores["s_A"][variant], child.key: pooled_scores["s_B"][variant]},
            (parent.key, child.key),
        )
        for variant in ("cos", "svd")
    }

    # Leave-one-out pooling (GOAL §7): drop each witness in turn.
    loo: list[dict] = []
    for i in range(len(witness_results)):
        rest = [w for j, w in enumerate(witness_results) if j != i]
        lo = {"cos_A": [], "cos_B": [], "svd_A": [], "svd_B": []}
        for w in rest:
            for variant in ("cos", "svd"):
                if w["s_A"][variant] is not None:
                    lo[f"{variant}_A"].append(w["s_A"][variant])
                if w["s_B"][variant] is not None:
                    lo[f"{variant}_B"].append(w["s_B"][variant])
        lo_scores = {
            "s_A": {"cos": WO._mean(lo["cos_A"]), "svd": WO._mean(lo["svd_A"])},
            "s_B": {"cos": WO._mean(lo["cos_B"]), "svd": WO._mean(lo["svd_B"])},
        }
        lo_pred = {
            variant: WO._predicted(
                {parent.key: lo_scores["s_A"][variant], child.key: lo_scores["s_B"][variant]},
                (parent.key, child.key),
            )
            for variant in ("cos", "svd")
        }
        loo.append(
            {
                "dropped": witness_results[i]["repo_id"],
                "n_witnesses": len(rest),
                **lo_scores,
                "predicted_parent": lo_pred,
            }
        )

    return {
        "witnesses": witness_results,
        "pooled": {
            "n_witnesses": len(witness_results),
            **pooled_scores,
            "predicted_parent": pooled_predicted,
        },
        "leave_one_out": loo,
        "bootstrap_ci": {f"pooled_{k_}": core.bootstrap_ci(v) for k_, v in pooled.items() if v},
    }


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def available_witnesses() -> list[tuple[Ckpt, str]]:
    """Frozen pool entries whose blob store + features exist locally."""
    out = []
    for repo, rev, kind in core.WITNESS_POOL:
        c = Ckpt(repo, rev)
        if c.dir.is_dir() and any(c.dir.glob("*.json")):
            out.append((c, kind))
        else:
            print(f"[witness] SKIP {repo}@{rev}: no features yet", file=sys.stderr)
    return out


def common_names(a: Ckpt, others: list[Ckpt]) -> list[str]:
    sets = [set(core.load_attention_weight_names(c)) for c in [a, *others]]
    common = sets[0]
    for s in sets[1:]:
        common &= s
    return [n for n in core.load_attention_weight_names(a) if n in common]


def run_calibration() -> dict:
    """TRUE-CHILD calibration triple: ref base -> anchor Instruct + pool."""
    t0 = time.perf_counter()
    parent = Ckpt(core.REF, core.REF_REV)
    child = Ckpt(core.ANCHOR, core.ANCHOR_REV)
    witnesses = available_witnesses()
    if len(witnesses) < 2:
        return {
            "node": "wave34-witness-calibration",
            "gate": {
                "status": "abstain",
                "reason": f"only {len(witnesses)} witnesses with features",
            },
            "note": "GOAL §7: fewer than two usable witnesses means abstain",
        }
    names = common_names(parent, [child, *[w for w, _ in witnesses]])
    res = score_triple(parent, child, witnesses, names)
    entry = {
        "node": "wave34-witness-calibration",
        "triple": "true-child calibration: Qwen2.5-14B (base) -> Qwen2.5-14B-Instruct",
        "parent": {"repo": parent.repo, "revision": parent.revision},
        "child": {"repo": child.repo, "revision": child.revision},
        "tensor_count": len(names),
        "k": K,
        **res,
        "instrument_check": None,  # filled by caller after inspecting predicted
        "compute_seconds": round(time.perf_counter() - t0, 1),
    }
    # Instrument check: witnesses must NOT invert on the true child
    pred = res["pooled"]["predicted_parent"]
    inverted = pred["cos"] is not None and pred["cos"] == child.key
    entry["instrument_check"] = {
        "pooled_predicted_parent": pred,
        "inverted": inverted,
        "status": "broken" if inverted else "ok",
        "rule": "pooled cos must predict the BASE on the true-child triple; inversion invalidates the subject orientation",
    }
    return entry


def run_orientation(calibration: dict | None) -> dict:
    t0 = time.perf_counter()
    parent = Ckpt(core.REF, core.REF_REV)
    child = Ckpt(core.SUBJECT, core.SUBJECT_REV)
    witnesses = available_witnesses()
    cal_ok = True
    if calibration is not None:
        chk = calibration.get("instrument_check")
        cal_ok = bool(chk and chk.get("status") == "ok")
    if len(witnesses) < 2:
        return {
            "node": "wave34-witness-orientation",
            "gate": {
                "status": "abstain",
                "reason": f"only {len(witnesses)} witnesses with features",
            },
        }
    names = common_names(parent, [child, *[w for w, _ in witnesses]])
    res = score_triple(parent, child, witnesses, names)
    return {
        "node": "wave34-witness-orientation",
        "triple": "subject orientation: Qwen2.5-14B (base) -> pangu-pro-moe",
        "parent": {"repo": parent.repo, "revision": parent.revision},
        "child": {"repo": child.repo, "revision": child.revision},
        "tensor_count": len(names),
        "k": K,
        "calibration_status": "ok" if cal_ok else "broken/abstained",
        "evidence_class": ("gate" if cal_ok else "invalid-calibration"),
        **res,
        "compute_seconds": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Witness calibration + orientation (Pangu)")
    ap.add_argument("cmd", choices=["calibrate", "orient", "all"], nargs="?", default="all")
    args = ap.parse_args()

    cal = None
    if args.cmd in ("calibrate", "all"):
        cal = run_calibration()
        p = core.write_report("witness_calibration_pangu.json", cal)
        print(f"[witness] calibration -> {p}")
        print(f"[witness] instrument: {cal.get('instrument_check', {}).get('status')}")
    if args.cmd in ("orient", "all"):
        ori = run_orientation(cal)
        p = core.write_report("witness_orientation_pangu.json", ori)
        print(f"[witness] orientation -> {p}")
        pred = (ori.get("pooled") or {}).get("predicted_parent")
        print(f"[witness] pooled predicted parent: {pred}")


if __name__ == "__main__":
    main()
