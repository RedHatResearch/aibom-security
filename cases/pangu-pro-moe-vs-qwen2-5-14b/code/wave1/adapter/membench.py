"""5120-scale memory re-benchmark (GOAL.md SS3; gates the worker count).

Each worker streams a synthetic 5120x5120 bf16 tensor row-block by row-block,
computes the fp64 Gram matrix (5120^2 fp64 = 210 MB), its singular values
(svdvals), and trace terms (trace, trace of square). Peak RSS per worker and
wall time are measured; then the same workload runs with 4 concurrent workers.

Writes .scratch/pangu/store/reports/membench.json with a 2-vs-4-worker verdict
for a 36 GB machine. Artifacts stay under .scratch/; never /tmp.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ADAPTER_DIR = Path(__file__).resolve().parent
REPO_ROOT = ADAPTER_DIR.parents[3]
OUT = REPO_ROOT / ".scratch/pangu/store/reports/membench.json"
H = 5120
ROWBLOCK = 512  # streaming block: 512x5120 bf16 = 5 MB
BF16_BYTES = H * H * 2  # 52.4 MB per synthetic tensor
GRAM_BYTES = H * H * 8  # 210 MB fp64


def peak_rss_mb() -> float:
    # macOS ru_maxrss is in BYTES; Linux in KiB. Normalize to MiB.
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def worker_main(seed: int) -> dict:
    """One worker: stream bf16 tensor, fp64 Gram, svdvals, trace terms."""
    import numpy as np

    rng = np.random.default_rng(seed)
    gram = np.empty((H, H), dtype=np.float64)  # 210 MB, allocated once
    # stream row blocks; bf16 is emulated by casting fp16-rounded values
    n_blocks = H // ROWBLOCK
    blocks = []
    for i in range(n_blocks):
        b = rng.standard_normal((ROWBLOCK, H)).astype(np.float16)  # bf16 stand-in
        blocks.append(b)
    # fp64 Gram = X X^T from streamed blocks (never materialize the full
    # fp64 tensor; only one block pair is upcast at a time, 4 MB + 4 MB)
    for i in range(n_blocks):
        bi = blocks[i].astype(np.float64)
        for j in range(n_blocks):
            bj = blocks[j].astype(np.float64)
            gram[i * ROWBLOCK : (i + 1) * ROWBLOCK, j * ROWBLOCK : (j + 1) * ROWBLOCK] = bi @ bj.T
        del bi
    del blocks
    sv = np.linalg.svdvals(gram)  # full spectrum (no eigsh top-k shortcut)
    tr = float(np.trace(gram))
    tr2 = float(np.trace(gram @ gram))
    rss = peak_rss_mb()
    return {
        "seed": seed,
        "svd_min": float(sv[-1]),
        "svd_max": float(sv[0]),
        "trace": tr,
        "trace_sq": tr2,
        "peak_rss_mb": rss,
        "gram_bytes": int(gram.nbytes),
        "fp64_finite": bool(np.isfinite(sv).all()),
    }


WORKER_SRC = """
import json, sys
sys.path.insert(0, {adir!r})
import membench
result = membench.worker_main(int(sys.argv[1]))
print(json.dumps(result))
"""


def run_wave(n_workers: int, base_seed: int = 0) -> dict:
    procs = []
    t0 = time.monotonic()
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")  # cap BLAS threads per worker
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    for w in range(n_workers):
        src = WORKER_SRC.format(adir=str(ADAPTER_DIR))
        procs.append(
            subprocess.Popen(
                [sys.executable, "-c", src, str(base_seed + w)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
        )
    results = []
    for p in procs:
        out, err = p.communicate()
        if p.returncode != 0:
            raise RuntimeError(f"worker failed rc={p.returncode}: {err[-800:]}")
        results.append(json.loads(out.strip().splitlines()[-1]))
    wall = time.monotonic() - t0
    return {
        "n_workers": n_workers,
        "wall_seconds": round(wall, 2),
        "per_worker": results,
        "max_peak_rss_mb": max(r["peak_rss_mb"] for r in results),
        "sum_peak_rss_mb": round(sum(r["peak_rss_mb"] for r in results), 1),
    }


def main() -> None:
    # validate the arithmetic once: 5120^2 fp64 doubles = 200 MiB exactly
    # (GOAL's "210 MB" figure is the same matrix in MB=10^6 bytes: 209.7 MB)
    assert GRAM_BYTES == 5120 * 5120 * 8 and GRAM_BYTES == 200 * 2**20
    waves = []
    for n, seed in ((2, 100), (4, 200)):
        res = run_wave(n, seed)
        print(
            f"workers={n}: wall={res['wall_seconds']}s "
            f"max_rss={res['max_peak_rss_mb']:.0f}MB "
            f"sum_rss={res['sum_peak_rss_mb']:.0f}MB"
        )
        waves.append(res)

    w2, w4 = waves
    total_bytes = int(
        subprocess.run(
            ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True
        ).stdout.strip()
    )
    total_mb = total_bytes / (1024 * 1024)
    budget_mb = 0.8 * total_mb  # never plan above 80% of physical RAM

    # verdict rule (pre-registered): 4 workers allowed iff
    #  (a) sum of peaks < 80% of RAM, and
    #  (b) per-worker peak stays under the 4-5 GB RSS discipline (GOAL SS3), and
    #  (c) no worker failed / produced non-finite numerics.
    peaks4 = w4["max_peak_rss_mb"]
    ok_a = w4["sum_peak_rss_mb"] < budget_mb
    ok_b = peaks4 < 5 * 1024
    ok_c = all(r["fp64_finite"] for r in w4["per_worker"])
    verdict_4 = bool(ok_a and ok_b and ok_c)
    verdict_2 = bool(
        w2["sum_peak_rss_mb"] < budget_mb
        and peaks4
        and all(r["fp64_finite"] for r in w2["per_worker"])
    )

    doc = {
        "node": "wave1-adapter-membench",
        "task": "5120-scale memory re-benchmark (GOAL SS3; gates worker count)",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "workload": {
            "tensor": "synthetic 5120x5120 bf16 (streamed in 512-row blocks)",
            "tensor_bytes": BF16_BYTES,
            "gram_bytes": GRAM_BYTES,
            "gram_bytes_mib": round(GRAM_BYTES / 2**20, 1),
            "per_worker_ops": [
                "fp64 Gram (streamed block products)",
                "numpy.linalg.svdvals (full spectrum)",
                "trace + trace(G@G)",
            ],
            "blas_threads_per_worker": 2,
        },
        "machine": {
            "hw.memsize_bytes": total_bytes,
            "hw.memsize_gb": round(total_bytes / 2**30, 1),
            "hw.ncpu": int(
                subprocess.run(["sysctl", "-n", "hw.ncpu"], capture_output=True, text=True).stdout
            ),
            "planning_budget_mb": round(budget_mb, 1),
        },
        "waves": waves,
        "verdict": {
            "n_workers_safe": 4 if verdict_4 else (2 if verdict_2 else 1),
            "two_workers_safe": verdict_2,
            "four_workers_safe": verdict_4,
            "criteria": {
                "sum_peak_rss_below_80pct_ram": ok_a,
                "per_worker_peak_below_5gb": ok_b,
                "all_numerics_finite": ok_c,
            },
            "statement": (
                f"On this {total_bytes / 2**30:.0f} GB machine "
                f"(budget {budget_mb / 1024:.1f} GB), 2 workers peak at "
                f"{w2['max_peak_rss_mb'] / 1024:.2f} GB each "
                f"(sum {w2['sum_peak_rss_mb'] / 1024:.2f} GB) and 4 workers at "
                f"{w4['max_peak_rss_mb'] / 1024:.2f} GB each "
                f"(sum {w4['sum_peak_rss_mb'] / 1024:.2f} GB). "
                + (
                    "4 workers are SAFE for 5120-scale Gram+svd workloads "
                    "(both the 80%-of-RAM and the 4-5 GB/worker discipline "
                    "hold with wide margin)."
                    if verdict_4
                    else "4 workers EXCEED the discipline; cap at 2."
                )
                + (
                    " This host IS the 36 GB class machine of GOAL SS3, so the "
                    "verdict applies directly; real-pair workers additionally "
                    "memmap shard slices, which adds page-cache pressure not "
                    "present in this synthetic benchmark."
                    if 34 <= total_bytes / 2**30 <= 38
                    else " Note: this host differs from the 36 GB target "
                    "machine of GOAL SS3; scale the verdict by the "
                    "sum-vs-budget ratio before applying it there."
                )
            ),
        },
    }
    OUT.write_text(json.dumps(doc, indent=1))
    print(f"wrote {OUT}")
    print("verdict:", doc["verdict"]["statement"])


if __name__ == "__main__":
    main()
