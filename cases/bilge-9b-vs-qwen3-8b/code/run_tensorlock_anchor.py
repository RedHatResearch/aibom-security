"""Optimized TensorLock FT-anchor pair: EleutherAI/qwen3-8b-djinnsdf-dolci
vs Qwen/Qwen3-8B-Base (the Bilge critical pair is banked; do not rerun).

Mirrors smokes/tensorlock/smoke.run_dense_pair's output for the FT pair.
Scoring is numerically identical; only I/O and linear algebra are optimized:
- per-tensor streaming reads from the local HF cache (never a full fp32 model)
- scipy.linalg.svdvals (LAPACK gesvd) instead of np.linalg.svd(
  compute_uv=False) for spectral_entropy, which needs the full sigma vector
- multiprocessing.Pool with 2 workers over independent per-tensor jobs
- distance contributions computed in the smoke's exact role/group order

Run: .venv/bin/python .scratch/bilge/run_tensorlock_anchor.py
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.linalg as sla
from scipy.stats import kurtosis, skew

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "smokes"))
sys.path.insert(0, str(REPO / "smokes" / "tensorlock"))
sys.path.insert(0, str(HERE))

from _fast_lib import read_tensor, register_pids, snapshot_dir, start_peak_sampler, tensor_index  # noqa: E402

PARENT = "Qwen/Qwen3-8B-Base"
CHILD = "EleutherAI/qwen3-8b-djinnsdf-dolci"
N_LAYERS = 36
N_WORKERS = 2
MSA_ROLES = ("q", "k", "v", "o")
FFN_ROLES = ("gate", "up", "down")
ALL_ROLES = MSA_ROLES + FFN_ROLES
ROLE_TENSOR = {
    "q": "model.layers.{l}.self_attn.q_proj.weight",
    "k": "model.layers.{l}.self_attn.k_proj.weight",
    "v": "model.layers.{l}.self_attn.v_proj.weight",
    "o": "model.layers.{l}.self_attn.o_proj.weight",
    "gate": "model.layers.{l}.mlp.gate_proj.weight",
    "up": "model.layers.{l}.mlp.up_proj.weight",
    "down": "model.layers.{l}.mlp.down_proj.weight",
}

_INDEX: dict[str, dict] = {}


def _init_worker(paths: dict[str, str]) -> None:
    global _INDEX
    _INDEX = {repo: tensor_index(Path(p)) for repo, p in paths.items()}


def _t(repo: str, role: str, layer: int) -> np.ndarray:
    return read_tensor(_INDEX[repo][ROLE_TENSOR[role].format(l=layer)])


def _job_msa(job: tuple) -> tuple:
    """Per-layer std / skew / kurtosis of one MSA-role matrix (Eq. 1 features)."""
    repo, role, layer = job
    w = _t(repo, role, layer)
    return (
        repo,
        role,
        layer,
        float(np.std(w)),
        float(skew(w.ravel())),
        float(kurtosis(w.ravel())),
    )


def _spectral_entropy(w: np.ndarray) -> float:
    """H_sigma(W): smoke body verbatim, svdvals instead of full SVD."""
    s = sla.svdvals(w).astype(np.float64)
    total = s.sum()
    if total <= 0:
        return 0.0
    p = s / total
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def _job_role(job: tuple) -> tuple:
    """One (role, layer): entropy for both models + Eq. 6 distance part."""
    role, layer = job
    a = _t(PARENT, role, layer)
    b = _t(CHILD, role, layer)
    d = a.astype(np.float64) - b.astype(np.float64)
    return (
        role,
        layer,
        _spectral_entropy(a),
        _spectral_entropy(b),
        float((d * d).sum()),
    )


def main() -> None:
    import smoke as tl_smoke  # parent-only scoring core (torch via _lib.hub)

    t0 = time.perf_counter()
    peak = start_peak_sampler()
    paths = {PARENT: str(snapshot_dir(PARENT)), CHILD: str(snapshot_dir(CHILD))}

    # Phase A: s_MSA features over MSA roles, streamed, 2 workers.
    feats = {
        repo: {role: {"std": [], "skew": [], "kurtosis": []} for role in MSA_ROLES}
        for repo in (PARENT, CHILD)
    }
    jobs_a = [
        (repo, role, layer)
        for repo in (PARENT, CHILD)
        for role in MSA_ROLES
        for layer in range(N_LAYERS)
    ]
    with Pool(N_WORKERS, initializer=_init_worker, initargs=(paths,)) as pool:
        register_pids([p.pid for p in pool._pool])
        for repo, role, layer, std, sk, ku in pool.imap_unordered(_job_msa, jobs_a):
            f = feats[repo][role]
            f["std"].append((layer, std))
            f["skew"].append((layer, sk))
            f["kurtosis"].append((layer, ku))

    def _feat(repo: str) -> dict:
        return {
            role: {k: np.array([v for _, v in sorted(pairs)]) for k, pairs in cols.items()}
            for role, cols in feats[repo].items()
        }

    sim = tl_smoke.msa_similarity(_feat(PARENT), _feat(CHILD))
    gate_pass = sim["score"] >= tl_smoke.TAU_CONN
    print(f"[anchor] s_MSA={sim['score']:.4f} gate={'pass' if gate_pass else 'fail'}", flush=True)

    entry = {
        "label": "eleuther_ft_vs_qwen3_8b_base",
        "parent": {"repo_id": PARENT, "revision": None},
        "child": {"repo_id": CHILD, "revision": None},
        "relation": "ft",
        "note": "same-lineage anchor: community SFT of Qwen3-8B-Base",
        "s_msa": sim,
        "gate": "pass" if gate_pass else "fail",
        "gate_threshold": tl_smoke.TAU_CONN,
    }

    if gate_pass:
        # Phase B: entropy tables (all 7 roles) + Eq. 6 distance, streamed.
        ent = {repo: {role: [] for role in ALL_ROLES} for repo in (PARENT, CHILD)}
        sq_parts: dict[tuple[int, str], float] = {}
        jobs_b = [(role, layer) for layer in range(N_LAYERS) for role in ALL_ROLES]
        with Pool(N_WORKERS, initializer=_init_worker, initargs=(paths,)) as pool:
            register_pids([p.pid for p in pool._pool])
            done = 0
            for role, layer, h_p, h_c, sq in pool.imap_unordered(_job_role, jobs_b):
                ent[PARENT][role].append((layer, h_p))
                ent[CHILD][role].append((layer, h_c))
                sq_parts[(layer, role)] = sq
                done += 1
                if done % 36 == 0:
                    print(f"[anchor] phase B {done}/{len(jobs_b)}", flush=True)

        tab_p = {r: [v for _, v in sorted(pairs)] for r, pairs in ent[PARENT].items()}
        tab_c = {r: [v for _, v in sorted(pairs)] for r, pairs in ent[CHILD].items()}
        fwd = tl_smoke.ft_direction_score(tab_p, tab_c)
        rev = tl_smoke.ft_direction_score(tab_c, tab_p)

        # Eq. 6 in the smoke's exact accumulation order.
        total = 0.0
        for layer in range(N_LAYERS):
            for group in (MSA_ROLES, FFN_ROLES):
                sq = 0.0
                for role in group:
                    sq += sq_parts[(layer, role)]
                total += float(np.sqrt(sq))
        a_dis = total / (2.0 * N_LAYERS)

        entry["ft_direction"] = {
            "S_parent_to_child": fwd["S"],
            "parent_to_child_valid": fwd["direction_valid"],
            "S_child_to_parent": rev["S"],
            "sign_agrees_effective_rank_form": fwd["sign_agrees_effective_rank_form"],
            "per_role": fwd["per_role"],
        }
        entry["ft_distance"] = {"a_dis": a_dis}
        entry["verdict"] = "correct" if fwd["direction_valid"] else "wrong_direction"
    else:
        entry["verdict"] = "gate_miss"

    entry["compute_seconds"] = round(time.perf_counter() - t0, 1)
    entry["peak_rss_gb"] = round(peak[0], 2)
    entry["optimization"] = {
        "workers": N_WORKERS,
        "spectral_entropy": "scipy.linalg.svdvals (gesvd) replaces np.linalg.svd(compute_uv=False)",
        "io": "per-tensor streaming from local HF cache",
    }
    print(
        f"[anchor] s_MSA={sim['score']:.4f} verdict={entry['verdict']} "
        f"({entry['compute_seconds']}s, peak {entry['peak_rss_gb']}GB)",
        flush=True,
    )

    out = {"smoke": "tensorlock-bilge-ft-anchor", "pairs": [entry]}
    out_path = REPO / ".scratch/bilge/results/tensorlock_anchor.json"
    out_path.write_text(json.dumps(out, indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
