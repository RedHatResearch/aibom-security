#!/usr/bin/env python3
"""Per-checkpoint feature extraction for the Pangu case (pipelined Wave-1 node).

Implements dag_parallelism.md §2 "Pipelined extraction": as shards land in
.scratch/pangu/store/blobs/, stream each attention/norm/embed tensor and
compute per-tensor features into content-addressed JSONs under
.scratch/pangu/store/features/<org>__<repo>__<rev>/<tensor_hash>.json —
one extraction pass per checkpoint feeding every downstream consumer
(tensorlock attn, witness orientation, fp/bias/lni).

Numerics contract (pinned to the Bilge implementation class, proven at 9B):
- reads: per-tensor memmap views via blobs.py (bf16 native decode, exact
  fp32/fp64 casts at use site); never a whole shard, never a whole model.
- Eq. 1 features: np.std / scipy.stats skew / kurtosis on the fp32 values.
- trace terms: trXX = (x*x).sum() in fp64 — the Bilge
  run_witness_overlap._pair_job convention. Per-tensor, so a pair consumer
  reads trXX from both feature JSONs; trXY = tr((X^T Y)) still needs the
  pair's raw tensors (one O(N) fp64 elementwise product, streamed) and is
  computed by the downstream pair node, not cached per checkpoint.
- spectral entropy (Eq. 7): full singular spectrum via scipy svdvals
  (LAPACK gesvd, values only). NEVER Gram+eigsh top-k — normalized entropy
  needs the whole spectrum (dag_parallelism.md §3 hard rule).
- witness basis: fp64 Gram on the smaller side + scipy eigsh top-256 with
  the Bilge deterministic v0 and full-eigh ARPACK fallback; basis stored as
  V (right singular vectors) per the Bilge right_singular_basis convention
  — valid for witness use, invalid for entropy.

Schema follows the Bilge per-pair JSON conventions (tensorlock_anchor.json /
witness.json keys: std/skew/kurtosis/entropy/trace terms + svdvals) so the
tensorlock/witness ports read them unchanged; each file is one tensor.

CLI: extract_features.py extract <repo> <revision> [--roles q,k,v,o,norm,embed]
                                  [--workers N] [--workers-threads T]
     extract_features.py plan <repo> <revision>   (list extractable tensor
         names + shard completeness, without computing anything)
Memory discipline: 4-5 GB/worker max. A worker holds at most one fp64 Gram
(5120x5120 fp64 = 200 MiB) plus the streamed tensor blocks.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import scipy.linalg as sla
import scipy.sparse.linalg as spla
from scipy.stats import kurtosis, skew

import blobs

REPO_ROOT = Path(__file__).resolve().parents[4]
FEATURE_ROOT = REPO_ROOT / ".scratch/pangu/store/features"
EXTRACT_LEDGER = REPO_ROOT / ".scratch/pangu/store/ledger/extract_ledger.jsonl"

TOP_K = 256  # witness basis size (Bilge K=16 generalized; GOAL §10 sensitivity R∈{128,256})
BLOCK_ROWS = 2048  # streaming block for fp64 Gram accumulation

# tensor-name classes (mirrors sweep.py census roles for the extract scope)
ROLE_PATTERNS = [
    ("q", r"^model\.layers\.\d+\.self_attn\.q_proj\.(weight|bias)$"),
    ("k", r"^model\.layers\.\d+\.self_attn\.k_proj\.(weight|bias)$"),
    ("v", r"^model\.layers\.\d+\.self_attn\.v_proj\.(weight|bias)$"),
    ("o", r"^model\.layers\.\d+\.self_attn\.o_proj\.(weight|bias)$"),
    (
        "norm",
        r"^model\.layers\.\d+\.(input_layernorm|post_attention_layernorm)\.weight$|^model\.norm\.weight$",
    ),
    ("embed", r"^model\.embed_tokens\.weight$|^lm_head\.weight$"),
]

DEFAULT_ROLES = ("q", "k", "v", "o", "norm", "embed")


def classify(name: str) -> str | None:
    for role, pat in ROLE_PATTERNS:
        if re.search(pat, name):
            return role
    return None


def _sha256_f32(a: np.ndarray) -> str:
    return hashlib.sha256(a.tobytes()).hexdigest()


def _spectral_entropy(sv: np.ndarray) -> float:
    """H_sigma(W): smoke body verbatim, svdvals (gesvd) instead of full SVD."""
    s = sv.astype(np.float64)
    total = s.sum()
    if total <= 0:
        return 0.0
    p = s / total
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def _topk_gram_basis(a64: np.ndarray, k: int) -> dict:
    """Gram + eigsh top-k basis on the smaller Gram side (Bilge
    run_witness_overlap._topk_basis convention, deterministic v0, eigh
    fallback). `a64` is the fp64 matrix; Gram is accumulated in row blocks
    so at most one 200 MiB fp64 Gram is resident."""
    m, n = a64.shape
    # stream Gram accumulation on the smaller side
    if n <= m:
        gram = np.zeros((n, n), dtype=np.float64)
        for i in range(0, m, BLOCK_ROWS):
            blk = a64[i : i + BLOCK_ROWS]
            gram += blk.T @ blk
        side = "XtX"
    else:
        gram = np.zeros((m, m), dtype=np.float64)
        for i in range(0, n, BLOCK_ROWS):
            blk = a64[:, i : i + BLOCK_ROWS]
            gram += blk @ blk.T
        side = "XXt"
    kk = max(1, min(k, m, n))
    d = min(m, n)
    v0 = (np.arange(1, d + 1, dtype=np.float64) / np.sqrt(d * 1.0)) * np.sqrt(2.0)
    v0 = v0 / np.linalg.norm(v0)
    try:
        w, vec = spla.eigsh(gram, k=kk, which="LA", v0=v0, tol=0)
    except spla.ArpackError:
        # full-eigh fallback (Bilge convention)
        w, vec = np.linalg.eigh(gram)
        w = w[::-1][:kk]
        vec = vec[:, -kk:][:, ::-1]
    order = np.argsort(w)[::-1]
    vec = vec[:, order]
    if side == "XXt":
        # Bilge right_singular_basis convention: the smaller-side Gram gives
        # U; recover V = QR(X^T U) so the stored basis is always V.
        vec, _ = np.linalg.qr(a64.T @ vec)
    return {
        "side": side,
        "basis_is": "V (right singular vectors, Bilge right_singular_basis convention)",
        "k": kk,
        "eigenvalues": w[order].tolist(),
        "basis_shape": [int(vec.shape[0]), int(vec.shape[1])],
        "basis_b64": _b64_encode(vec),
    }


def _b64_encode(arr: np.ndarray) -> str:
    return base64.b64encode(np.asarray(arr, dtype=np.float64).tobytes()).decode("ascii")


def _b64_decode(s: str, shape: list[int]) -> np.ndarray:
    raw = base64.b64decode(s)
    return np.frombuffer(raw, dtype=np.float64).reshape(shape)


def load_basis(feature: dict) -> np.ndarray:
    """Downstream helper: Gram-eigsh top-k basis as an fp64 array."""
    return _b64_decode(feature["gram_topk"]["basis_b64"], feature["gram_topk"]["basis_shape"])


def tensor_features(name: str, repo: str, revision: str) -> dict:
    """All features for one tensor. Peak RSS: one fp64 Gram (≤200 MiB)."""
    view, meta = blobs.open_tensor(repo, revision, name)
    a32 = blobs.decode_f32(view)  # exact bf16->fp32
    shape = a32.shape
    feat: dict = {
        "tensor": name,
        "role": classify(name),
        "repo": repo,
        "revision": revision,
        "dtype": meta["dtype"],
        "shape": list(shape),
        "nbytes_stored": meta["end"] - meta["begin"],
        "shard": meta["shard"],
        "shard_mode": meta["mode"],
        "sha256_f32bytes": _sha256_f32(a32),
        "stats": {
            "mean": float(a32.mean()),
            "std": float(a32.std()),
            "min": float(a32.min()),
            "max": float(a32.max()),
            "n": int(a32.size),
            "skew": float(skew(a32.ravel())),
            "kurtosis": float(kurtosis(a32.ravel())),
        },
    }

    # fp64 trace terms (Bilge _pair_job convention: elementwise fp64 sums).
    a64 = a32.astype(np.float64)
    feat["trace"] = {"trXX": float((a64 * a64).sum()), "n_elements": int(a64.size)}

    ndim = len(shape)
    if ndim == 1 or int(np.prod(shape)) <= 1:
        # vector-class (bias/norm): no spectrum, no basis
        feat["svdvals"] = None
        feat["gram_topk"] = None
        feat["spectral_entropy"] = None
        return feat

    m, n = shape[0], int(np.prod(shape[1:])) if ndim > 1 else 1
    mat = a32.reshape(m, n)

    # full singular spectrum (gesvd, values only) — Eq. 7 scope.
    # Pangu/Qwen2.5-14B max min-dim is 5120, always direct GESVD.
    sv = sla.svdvals(mat, check_finite=False)
    feat["svdvals"] = sv.tolist()
    feat["spectral_entropy"] = _spectral_entropy(sv)

    # witness basis: Gram+eigsh top-k (valid for bases; NOT for entropy)
    feat["gram_topk"] = _topk_gram_basis(a64, TOP_K)
    return feat


def _feature_path(repo: str, revision: str, tensor_name: str, sha: str) -> Path:
    org = repo.split("/")[0] if "/" in repo else "_"
    short = repo.split("/")[-1]
    return (
        FEATURE_ROOT
        / f"{org}__{short}__{revision}"
        / f"{tensor_name}__{sha}.json".replace("/", "_")
    )


def extract_tensor(job: tuple) -> dict:
    """Worker: one tensor -> feature dict (content-addressed filename)."""
    repo, revision, name = job
    t0 = time.time()
    feat = tensor_features(name, repo, revision)
    sha = feat["sha256_f32bytes"]
    path = _feature_path(repo, revision, name, sha)
    feat["path"] = str(path.relative_to(REPO_ROOT))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(feat) + "\n")
    return {
        "tensor": name,
        "role": feat["role"],
        "sha256_f32bytes": sha,
        "path": feat["path"],
        "seconds": round(time.time() - t0, 2),
        "nbytes": feat["nbytes_stored"],
    }


def _init_worker(threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(threads)


def extractable_tensors(repo: str, revision: str, roles: tuple[str, ...]) -> list[tuple[str, str]]:
    """[(name, role)] for tensors whose role is selected AND whose bytes are
    fully readable now (present in a completed shard; for ranged shards the
    whole tensor span must sit inside a downloaded window)."""
    import re

    bdir = blobs.blob_dir(repo, revision)
    out = []
    for path in sorted(bdir.glob("*.safetensors")):
        header, data_start = blobs.shard_header(path, repo, revision)
        windows = blobs._windows_of(path)
        for name, info in header.items():
            if name == "__metadata__":
                continue
            role = classify(name)
            if role is None or role not in roles:
                continue
            b, e = info["data_offsets"]
            abegin, aend = data_start + b, data_start + e
            if windows is not None and not blobs._span_inside_windows(abegin, aend, windows):
                continue  # sparse hole: not readable yet
            out.append((name, role))
    return out


def cmd_extract(repo: str, revision: str, roles: str, workers: int, threads: int) -> int:
    role_list = tuple(r.strip() for r in roles.split(",") if r.strip())
    unknown = [r for r in role_list if r not in DEFAULT_ROLES]
    if unknown:
        print(f"unknown roles {unknown}; valid: {DEFAULT_ROLES}", file=sys.stderr)
        return 2
    jobs_all = extractable_tensors(repo, revision, role_list)
    # skip tensors whose feature JSON already exists (any content hash)
    bdir_feat = FEATURE_ROOT / (f"{repo.split('/')[0]}__{repo.split('/')[-1]}__{revision}")
    done = set()
    if bdir_feat.is_dir():
        for p in bdir_feat.glob("*.json"):
            stem = p.name.split("__")[0]
            done.add(stem)
    jobs = [(repo, revision, name) for name, _ in jobs_all if name not in done]
    t0 = time.time()
    print(
        f"[extract] {repo}@{revision} roles={role_list}: {len(jobs)} tensors to do "
        f"({len(jobs_all)} readable, {len(jobs_all) - len(jobs)} already extracted)",
        flush=True,
    )
    if not jobs:
        _append_ledger(repo, revision, role_list, 0, 0.0, 0, "complete-noop")
        return 0
    results = []
    if workers <= 1:
        _init_worker(threads)
        for j in jobs:
            results.append(extract_tensor(j))
            print(f"  {results[-1]['tensor']} ({results[-1]['seconds']}s)", flush=True)
    else:
        with Pool(workers, initializer=_init_worker, initargs=(threads,)) as pool:
            for i, res in enumerate(pool.imap_unordered(extract_tensor, jobs, chunksize=1), 1):
                results.append(res)
                print(
                    f"  [{i}/{len(jobs)}] {res['tensor']} ({res['seconds']}s)",
                    flush=True,
                )
    dur = time.time() - t0
    ok = sum(1 for r in results if r)
    _append_ledger(repo, revision, role_list, len(jobs), dur, ok, "complete")
    print(
        f"[extract] {repo}@{revision}: {ok}/{len(jobs)} tensors in {dur:.0f}s "
        f"({len(jobs_all)} total readable, {len(jobs_all) - len(jobs)} cached)",
        flush=True,
    )
    return 0 if ok == len(jobs) else 1


def _append_ledger(repo, revision, role_list, n, dur, ok, status) -> None:
    EXTRACT_LEDGER.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "node": "wave1-extract",
        "repo": repo,
        "revision": revision,
        "roles": list(role_list),
        "n_tensors": n,
        "n_ok": ok,
        "seconds": round(dur, 1),
        "status": status,
        "tool": ".scratch/pangu/wave1/extract/extract_features.py",
    }
    with EXTRACT_LEDGER.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def cmd_plan(repo: str, revision: str, roles: str) -> int:
    role_list = tuple(r.strip() for r in roles.split(",") if r.strip())
    names = extractable_tensors(repo, revision, role_list)
    print(json.dumps({n: r for n, r in names}, indent=1))
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="extract features for one checkpoint")
    e.add_argument("repo")
    e.add_argument("revision")
    e.add_argument("--roles", default=",".join(DEFAULT_ROLES))
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--workers-threads", type=int, default=2)
    p = sub.add_parser("plan", help="list extractable tensors without computing")
    p.add_argument("repo")
    p.add_argument("revision")
    p.add_argument("--roles", default=",".join(DEFAULT_ROLES))
    args = ap.parse_args()
    if args.cmd == "extract":
        sys.exit(
            cmd_extract(args.repo, args.revision, args.roles, args.workers, args.workers_threads)
        )
    else:
        sys.exit(cmd_plan(args.repo, args.revision, args.roles))


if __name__ == "__main__":
    main()
