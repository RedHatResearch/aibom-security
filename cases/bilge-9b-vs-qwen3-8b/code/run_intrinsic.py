"""Optimized intrinsic-fingerprint runs (withdrawn arXiv:2507.03014 recipe).

Both pairs share the Qwen/Qwen3-8B-Base parent: its sigma-curve is computed
once and reused (shared-parent optimization). Per-tensor streaming reads +
2-worker pool; the per-layer attention-std Pearson curves are computed with
the smoke's own pearson/zscore functions, so results are numerically
identical to smokes/intrinsic-fingerprint/smoke.compare.

Run: .venv/bin/python .scratch/bilge/run_intrinsic.py
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "smokes"))
sys.path.insert(0, str(REPO / "smokes" / "intrinsic-fingerprint"))
sys.path.insert(0, str(HERE))

from _fast_lib import read_tensor, register_pids, snapshot_dir, start_peak_sampler, tensor_index  # noqa: E402

QWEN3_8B_BASE = "Qwen/Qwen3-8B-Base"
BILGE_9B = "BILGEM-AI/Bilge-9B-base"
ELEUTHER_FT = "EleutherAI/qwen3-8b-djinnsdf-dolci"
N_LAYERS = 36
N_WORKERS = 2
ROLES = ("q", "k", "v", "o")
NAME = "model.layers.{l}.self_attn.{role}_proj.weight"

_INDEX: dict[str, dict] = {}


def _init_worker(paths: dict[str, str]) -> None:
    global _INDEX
    _INDEX = {repo: tensor_index(Path(p)) for repo, p in paths.items()}


def _job_std(job: tuple) -> tuple:
    repo, role, layer = job
    w = read_tensor(_INDEX[repo][NAME.format(l=layer, role=role)])
    return repo, role, layer, float(np.std(w))


def main() -> None:
    import smoke as if_smoke  # parent-only scoring core (torch via _lib.hub)

    t0 = time.perf_counter()
    peak = start_peak_sampler()
    repos = [QWEN3_8B_BASE, BILGE_9B, ELEUTHER_FT]
    paths = {r: str(snapshot_dir(r)) for r in repos}

    curves: dict[str, dict[str, list[tuple[int, float]]]] = {
        r: {role: [] for role in ROLES} for r in repos
    }
    jobs = [(repo, role, layer) for repo in repos for role in ROLES for layer in range(N_LAYERS)]
    with Pool(N_WORKERS, initializer=_init_worker, initargs=(paths,)) as pool:
        register_pids([p.pid for p in pool._pool])
        for repo, role, layer, std in pool.imap_unordered(_job_std, jobs):
            curves[repo][role].append((layer, std))

    cs = {
        repo: {
            role: np.asarray([v for _, v in sorted(pairs)], dtype=np.float64)
            for role, pairs in cols.items()
        }
        for repo, cols in curves.items()
    }

    pairs_out = {}
    for label, child in (
        ("bilge_vs_qwen3_8b_base", BILGE_9B),
        ("eleuther_ft_vs_qwen3_8b_base", ELEUTHER_FT),
    ):
        per_role = {r: if_smoke.pearson(cs[QWEN3_8B_BASE][r], cs[child][r]) for r in ROLES}
        pairs_out[label] = {
            "overall": float(np.mean(list(per_role.values()))),
            "per_role": per_role,
            "layers": (N_LAYERS, N_LAYERS),
        }
        print(f"[intrinsic] {label}: overall={pairs_out[label]['overall']:.4f}", flush=True)

    out = {
        "smoke": "intrinsic-bilge",
        "pairs": pairs_out,
        "compute_seconds": round(time.perf_counter() - t0, 1),
        "peak_rss_gb": round(peak[0], 2),
    }
    out_path = REPO / ".scratch/bilge/results/intrinsic.json"
    out_path.write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(f"[intrinsic] done ({out['compute_seconds']}s, peak {out['peak_rss_gb']}GB)", flush=True)


if __name__ == "__main__":
    main()
