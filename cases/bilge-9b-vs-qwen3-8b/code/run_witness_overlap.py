"""Optimized Witness Overlap smoke on the Bilge critical pair.

Triple: parent=Qwen/Qwen3-8B-Base, child=Bilge-9B-base, witnesses =
Qwen3-8B (instruct), EleutherAI SFT, SUSTech-NLP/UniRRM-8B (verified
Qwen3-8B SFT), t-tech/T-lite-it-2.1 (Turkish-lab Qwen3-8B-family SFT,
expert-merged — same-family witness with a Turkish-data angle), and
DenizDius/Bilge-9B-Talimat (Bilge-family negative witness).

DeepSeek-R1-0528-Qwen3-8B was dropped (reasoning-heavy, undocumented base
field); Molmo3-8B was dropped earlier (VLM config nesting, Molmo-native
tensor names; lineage already anchored via q/k_norm spot-check).

Scoring mirrors smokes/witness-overlap/smoke.run_triple exactly; only I/O
and linear algebra are optimized:
- per-tensor streaming reads from the local HF cache (never full fp32 models)
- each unordered checkpoint pair is decomposed once: the delta Gram matrix
  is built per (pair, tensor) and its top-16 right-singular basis comes
  from scipy.sparse.linalg.eigsh on the smaller Gram side (11.4x faster
  than the smoke's full eigh; subspace overlap is ordering-invariant)
- cosines/rho/eta come from per-pair trace terms (tr(XY), tr(XX), tr(YY)),
  an exact algebraic rearrangement of the smoke's delta inner products
- 2-worker multiprocessing pool over independent (pair, tensor) jobs

Run: .venv/bin/python .scratch/bilge/run_witness_overlap.py
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.linalg as sla
import scipy.sparse.linalg as spla

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "smokes"))
sys.path.insert(0, str(REPO / "smokes" / "witness-overlap"))
sys.path.insert(0, str(HERE))

from _fast_lib import read_tensor, register_pids, snapshot_dir, start_peak_sampler, tensor_index  # noqa: E402

A = "Qwen/Qwen3-8B-Base"  # parent
B = "BILGEM-AI/Bilge-9B-base"  # child
WITNESSES: list[tuple[str, str]] = [
    ("Qwen/Qwen3-8B", "fresh"),
    ("EleutherAI/qwen3-8b-djinnsdf-dolci", "fresh"),
    ("SUSTech-NLP/UniRRM-8B", "fresh"),
    ("t-tech/T-lite-it-2.1", "fresh"),
    ("DenizDius/Bilge-9B-Talimat", "fresh"),
]
K = 16
N_WORKERS = 2

_INDEX: dict[str, dict] = {}


def _init_worker(paths: dict[str, str]) -> None:
    global _INDEX
    _INDEX = {repo: tensor_index(Path(p)) for repo, p in paths.items()}


def _topk_basis(delta: np.ndarray, k: int) -> np.ndarray | None:
    """Top-k right-singular vectors of delta: eigsh on the smaller Gram
    side, mirroring the smoke's right_singular_basis branching. Full eigh
    fallback if ARPACK fails to converge."""
    m, n = delta.shape
    if float((delta * delta).sum()) == 0.0:
        return None
    kk = max(1, min(k, m, n))
    v0 = (np.arange(1, min(m, n) + 1, dtype=np.float64) / np.sqrt(min(m, n) * 1.0)) * np.sqrt(2.0)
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


def _pair_job(job: tuple) -> tuple:
    """One (unordered pair, tensor): trace terms + top-16 delta basis."""
    x_repo, y_repo, name = job
    x = read_tensor(_INDEX[x_repo][name]).astype(np.float64)
    y = read_tensor(_INDEX[y_repo][name]).astype(np.float64)
    trxy = float((x * y).sum())
    trxx = float((x * x).sum())
    tryy = float((y * y).sum())
    basis = _topk_basis(y - x, K)
    return name, trxx, tryy, trxy, basis


def _run_pair_set(pool: Pool, x_repo: str, y_repo: str, names: list[str]) -> dict:
    out: dict[str, tuple[float, float, float, np.ndarray | None]] = {}
    jobs = [(x_repo, y_repo, name) for name in names]
    for res in pool.imap_unordered(_pair_job, jobs, chunksize=8):
        out[res[0]] = res[1:]
    return out


def main() -> None:
    import config as wo_config  # noqa: F401 — Triple/Witness shapes
    import smoke as wo_smoke  # pure scoring core (imports torch via _lib.hub)

    t0 = time.perf_counter()
    peak = start_peak_sampler()
    repos = [A, B] + [w for w, _ in WITNESSES]
    snaps = {r: snapshot_dir(r) for r in repos}
    paths = {r: str(p) for r, p in snaps.items()}

    # Config gate + revisions (smoke logic, parent-side).
    from huggingface_hub import hf_hub_download

    def _cfg(repo: str) -> dict:
        with open(hf_hub_download(repo, filename="config.json")) as f:
            return json.load(f)

    import re

    def _rev(repo: str) -> str | None:
        name = snaps[repo].name
        return name if re.fullmatch(r"[0-9a-f]{40}", name) else None

    configs = {repo: wo_smoke.parse_model_config(repo, _cfg(repo)) for repo in repos}
    mismatch = wo_smoke._gate_reason(configs)

    # Name∩shape intersection from header metadata (no tensor reads).
    idxs = {r: tensor_index(snaps[r]) for r in repos}
    block_names: dict[str, set[str]] = {}
    shapes: dict[str, dict[str, tuple]] = {}
    for r in repos:
        block_names[r] = {
            name
            for name, (_p, _dt, shape, _b, _e) in idxs[r].items()
            if wo_smoke.block_role(name) is not None and len(shape) == 2
        }
        shapes[r] = {name: shape for name, (_p, _dt, shape, _b, _e) in idxs[r].items()}
    common: set[str] | None = None
    for r in repos:
        common = block_names[r] if common is None else common & block_names[r]
    common = common or set()
    first = repos[0]
    kept = sorted(
        name for name in common if all(shapes[r][name] == shapes[first][name] for r in repos)
    )
    dropped = sorted({name for r in repos for name in block_names[r] if name not in kept})
    print(
        f"[witness] kept={len(kept)} dropped={len(dropped)} mismatch={mismatch}",
        flush=True,
    )

    pool = Pool(N_WORKERS, initializer=_init_worker, initargs=(paths,))
    register_pids([p.pid for p in pool._pool])

    # Phase 1: the {parent, child} pair-set once (reused by every witness).
    set_ab = _run_pair_set(pool, A, B, kept)

    witness_results: list[dict] = []
    pooled: dict[str, list[float]] = {"cos_A": [], "cos_B": [], "svd_A": [], "svd_B": []}
    for w_repo, w_kind in WITNESSES:
        tw = time.perf_counter()
        set_aw = _run_pair_set(pool, A, w_repo, kept)
        set_bw = _run_pair_set(pool, B, w_repo, kept)

        cos_a: dict[str, float | None] = {}
        cos_b: dict[str, float | None] = {}
        svd_a: dict[str, float | None] = {}
        svd_b: dict[str, float | None] = {}
        # rho_eta accumulators (concatenated-delta equivalents).
        num_a = 0.0  # <Δ_ab, Δ_aw>
        d2_ab_sum = 0.0  # |Δ_ab|²
        d2_aw_sum = 0.0  # |Δ_aw|²
        for name in kept:
            aa, bb, ab = set_ab[name][0], set_ab[name][1], set_ab[name][2]
            ww, aw = set_aw[name][1], set_aw[name][2]
            bw = set_bw[name][2]
            d2_ab = aa + bb - 2.0 * ab
            d2_aw = aa + ww - 2.0 * aw
            d2_bw = bb + ww - 2.0 * bw
            # <Δ_ab, Δ_aw> = tr(BW) - tr(AB) - tr(AW) + tr(AA)
            num_aw = bw - ab - aw + aa
            # <Δ_ba, Δ_bw> = tr(AW) - tr(AB) - tr(BW) + tr(BB)
            num_bw = aw - ab - bw + bb
            cos_a[name] = None if d2_ab == 0.0 or d2_aw == 0.0 else num_aw / np.sqrt(d2_ab * d2_aw)
            cos_b[name] = None if d2_ab == 0.0 or d2_bw == 0.0 else num_bw / np.sqrt(d2_ab * d2_bw)
            v_ab, v_aw, v_bw = set_ab[name][3], set_aw[name][3], set_bw[name][3]
            svd_a[name] = (
                None
                if v_ab is None or v_aw is None
                else float(np.sum((v_aw.T @ v_ab) ** 2) / min(v_ab.shape[1], v_aw.shape[1]))
            )
            svd_b[name] = (
                None
                if v_ab is None or v_bw is None
                else float(np.sum((v_bw.T @ v_ab) ** 2) / min(v_ab.shape[1], v_bw.shape[1]))
            )
            num_a += num_aw
            d2_ab_sum += d2_ab
            d2_aw_sum += d2_aw

        s_a = {
            "cos": wo_smoke._aggregate(cos_a),
            "svd": wo_smoke._aggregate(svd_a),
        }
        s_b = {
            "cos": wo_smoke._aggregate(cos_b),
            "svd": wo_smoke._aggregate(svd_b),
        }
        predicted = {
            variant: wo_smoke._predicted({A: s_a[variant], B: s_b[variant]}, (A, B))
            for variant in ("cos", "svd")
        }
        rho = (
            None if d2_ab_sum == 0.0 or d2_aw_sum == 0.0 else num_a / np.sqrt(d2_ab_sum * d2_aw_sum)
        )
        eta = None if d2_ab_sum == 0.0 else np.sqrt(d2_aw_sum / d2_ab_sum)
        tag = "neither"
        if (
            rho is not None
            and rho >= wo_smoke.RHO_THRESHOLD
            and eta is not None
            and eta >= wo_smoke.ETA_THRESHOLD
        ):
            tag = "both"
        elif rho is not None and rho >= wo_smoke.RHO_THRESHOLD:
            tag = "high-rho"
        elif eta is not None and eta >= wo_smoke.ETA_THRESHOLD:
            tag = "high-eta"

        witness_results.append(
            {
                "repo_id": w_repo,
                "kind": w_kind,
                "status": "scored",
                "s_A": s_a,
                "s_B": s_b,
                "per_role": {
                    "s_A": {"cos": wo_smoke._block_mean(cos_a), "svd": wo_smoke._block_mean(svd_a)},
                    "s_B": {"cos": wo_smoke._block_mean(cos_b), "svd": wo_smoke._block_mean(svd_b)},
                },
                "predicted_parent": predicted,
                "ground_truth_parent": None,
                "correct": None,
                "rho": rho,
                "eta": eta,
                "failure_tag": tag,
            }
        )
        for variant in ("cos", "svd"):
            if s_a[variant] is not None:
                pooled[f"{variant}_A"].append(s_a[variant])
            if s_b[variant] is not None:
                pooled[f"{variant}_B"].append(s_b[variant])
        print(
            f"[witness] {w_repo}: cos s_A={s_a['cos']:.6f} s_B={s_b['cos']:.6f} "
            f"svd s_A={s_a['svd']:.6f} s_B={s_b['svd']:.6f} "
            f"predicted={predicted} rho={rho} eta={eta} ({time.perf_counter() - tw:.0f}s)",
            flush=True,
        )
        del set_aw, set_bw

    pool.close()
    pool.join()

    pooled_scores = {
        "s_A": {"cos": wo_smoke._mean(pooled["cos_A"]), "svd": wo_smoke._mean(pooled["svd_A"])},
        "s_B": {"cos": wo_smoke._mean(pooled["cos_B"]), "svd": wo_smoke._mean(pooled["svd_B"])},
    }
    pooled_predicted = {
        variant: wo_smoke._predicted(
            {A: pooled_scores["s_A"][variant], B: pooled_scores["s_B"][variant]}, (A, B)
        )
        for variant in ("cos", "svd")
    }

    reason = f"config mismatch ({mismatch}); " if mismatch is not None else ""
    reason += f"{len(dropped)} of {len(kept) + len(dropped)} block tensors dropped"
    entry = {
        "label": "bilge_vs_qwen3_8b_base",
        "note": "Same-arch independent-pretrain test. If Bilge descends from "
        "Qwen3-8B-Base, the Qwen3 witnesses orient the pair coherently "
        "(pooled rho high, root=Qwen3-8B-Base); if independent, pooled "
        "signal collapses toward the coin-flip and the Bilge-family "
        "witness disagrees with the Qwen3 witnesses.",
        "allow_partial": True,
        "ground_truth_parent": None,
        "gate": {
            "status": "degraded" if (mismatch is not None or dropped) else "ok",
            "reason": reason if (mismatch is not None or dropped) else "compatible",
            "dropped_tensors": dropped,
            "tensor_count": len(kept),
        },
        "repos": [
            {"repo_id": A, "revision": _rev(A), "role": "parent", "kind": "endpoint"},
            {"repo_id": B, "revision": _rev(B), "role": "child", "kind": "endpoint"},
            *[
                {"repo_id": w, "revision": _rev(w), "role": "witness", "kind": kind}
                for w, kind in WITNESSES
            ],
        ],
        "witnesses": witness_results,
        "pooled": {
            "n_witnesses": len(WITNESSES),
            **pooled_scores,
            "predicted_parent": pooled_predicted,
            "ground_truth_parent": None,
            "correct": None,
        },
        "compute_seconds": round(time.perf_counter() - t0, 1),
        "peak_rss_gb": round(peak[0], 2),
        "optimization": {
            "workers": N_WORKERS,
            "basis": "eigsh top-16 on smaller Gram side (full-eigh fallback)",
            "io": "per-tensor streaming; pair Grams computed once per unordered pair",
        },
    }
    out = {"smoke": "witness-overlap-bilge", "triples": [entry]}
    out_path = HERE / "results" / "witness.json"
    out_path.write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(
        f"[witness] pooled: {json.dumps(pooled_scores)} predicted={pooled_predicted} "
        f"({entry['compute_seconds']}s, peak {entry['peak_rss_gb']}GB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
