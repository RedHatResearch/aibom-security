#!/usr/bin/env python3
"""wave2/align — H1p permutation-alignment branch for the Pangu case.

GOAL.md SS1 H1p: if Pangu copied Qwen attention with a hidden-channel or head
permutation, element-aligned statistics read zero. This node fits permutations
per layer and role and scores alignment quality; if it does not converge, the
permutation-invariant branch proceeds and element-aligned statistics are
reclassified (GOAL.md SS10.6, dag_parallelism.md SS1 row 'align').

Method (pre-registered before any subject attention byte was read; the subject
ranged shards were still downloading when this was written):

- Per (layer, role) the subject tensor S and reference tensor R are viewed as
  [heads*head_dim, n_channels] fp64 (o_proj transposed; k/v carry 8 KV heads).
- Head-permutation candidates: identity; direct block-cosine Hungarian;
  Gram-QAP two-opt on head-head Grams (invariant to column-side orthogonal
  transforms, so it survives a hidden-channel permutation); Procrustes-quality
  Hungarian (invariant to row-side orthogonal transforms, so it survives
  within-head channel permutations). Every candidate is completed by two
  alignment orders: (A) channel Hungarian on the head-undone cross-Gram
  X = S^T R~, then per-head orthogonal Procrustes; (B) per-head Procrustes
  first, then channel Hungarian on the rotated cross-Gram. The best pipeline
  per (layer, role) is selected by final aligned trace correlation; all fp64.
- Scores per layer/role: rho_before (element-aligned trace correlation),
  rho_after (after alignment), perm_only, subspace_overlap (mean per-head
  Procrustes nuclear overlap), frac_near_perm, route/order, candidate table.
- Train/eval split (pre-registered): fit on layers 0..23, transfer the
  consensus permutation to held-out layers 24..47. Consensus = Hungarian on
  per-layer vote matrices. Eval layers additionally get an independent refit.
- Calibration anchors run through the identical pipeline: Qwen2.5-14B-Instruct
  vs base (true child level) and base-vs-base with layer shift +1 (unrelated
  floor). Verdicts are anchor-relative: converged iff
  rho_after >= anchor_median - 0.10 AND rho_after >= null_max + 0.05;
  converged_identity iff rho_before >= anchor bar (element-aligned statistics
  already valid, no permutation needed); weakly_converged iff above the null
  bar but below the anchor bar; else not_converged.
- Synthetic validation FIRST (FastAnalysis protocol): injected head+channel
  (+within-head) permutations into real Qwen tensors must be recovered exactly
  (subspace overlap >= 1-1e-12, exact permutations) before any real-pair
  verdict is produced.

Memory discipline (GOAL SS3): fp64 Grams are 210 MB/tensor, streamed per
task; <=4 workers (store/reports/membench.json: 4 safe); never a whole shard
or model; artifacts never in /tmp.
"""

from __future__ import annotations

import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent  # .scratch/pangu/wave2/align
PANGU = HERE.parents[1]  # .scratch/pangu
sys.path.insert(0, str(PANGU / "wave1" / "extract"))
sys.path.insert(0, str(PANGU / "wave1" / "adapter"))

import blobs  # noqa: E402
import name_map as nm  # noqa: E402

REPO_ROOT = HERE.parents[3]  # <repo>: .scratch/pangu/wave2/align -> 3 levels up
REPORTS = REPO_ROOT / ".scratch/pangu/store/reports"
LEDGER = REPO_ROOT / ".scratch/pangu/store/ledger/align_ledger.jsonl"
CODE_VERSION = "pangu-align-1"
SEED = 20261229
TRAIN_LAYERS = list(range(24))  # pre-registered split
EVAL_LAYERS = list(range(24, 48))
ROLES = {
    "q": (nm.NUM_Q_HEADS, nm.HEAD_DIM),
    "k": (nm.NUM_KV_HEADS, nm.HEAD_DIM),
    "v": (nm.NUM_KV_HEADS, nm.HEAD_DIM),
    "o": (nm.NUM_Q_HEADS, nm.HEAD_DIM),
}
ANCHOR_SLACK = 0.10  # converged bar = anchor_median - ANCHOR_SLACK
NULL_MARGIN = 0.05  # floor bar = null_max + NULL_MARGIN
GATE_OVERLAP = 1.0 - 1e-12  # synthetic gate (FastAnalysis protocol)
MAX_QAP_PASSES = 300


# ---------------------------------------------------------------- small utils


def parse_repo_rev(s: str) -> tuple[str, str]:
    repo, _, rev = s.rpartition("/")
    if not repo or not rev:
        raise SystemExit(f"bad <repo/rev> {s!r}: expected <org/name>/<revision>")
    return repo, rev


def parse_layers(s: str | None) -> list[int]:
    if s is None:
        return list(range(nm.NUM_LAYERS))
    out: list[int] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def sha256_f32(view) -> str:
    a = np.asarray(view).astype(np.float32)
    return hashlib.sha256(a.tobytes()).hexdigest()


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def head_rows(sig, hd: int) -> np.ndarray:
    """Row index such that X[rows] has head block h = X[sig[h]] block."""
    sig = np.asarray(sig, dtype=np.int64)
    rows = np.empty(len(sig) * hd, dtype=np.int64)
    for h, g in enumerate(sig):
        rows[h * hd : (h + 1) * hd] = int(g) * hd + np.arange(hd)
    return rows


def hungarian_max(M: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact max-sum assignment. Returns (perm, objective) with perm[h]=col."""
    M = np.asarray(M)
    r, c = linear_sum_assignment(M, maximize=True)
    p = np.empty(M.shape[0], dtype=np.int64)
    p[r] = c
    return p, float(M[r, c].sum())


# ---------------------------------------------------------------- QAP matching


def qap_match(MS: np.ndarray, MR: np.ndarray, extra_inits=()):
    """Two-opt local search for max_P <P MR P^T, MS>_F over head permutations.

    At zero noise MS = P MR P^T exactly (head Grams are invariant to
    column-side orthogonal transforms), so the global optimum is P and the
    objective is sharply peaked (Cauchy-Schwarz equality). Multi-start:
    identity, spectral (|U| |U|^T Hungarian), norm-rank, plus extra inits.
    """
    A = MS / max(float(np.linalg.norm(MS)), 1e-300)
    B = MR / max(float(np.linalg.norm(MR)), 1e-300)
    n = A.shape[0]

    def f(p):
        return float((A * B[np.ix_(p, p)]).sum())

    inits: list[np.ndarray] = [np.arange(n)]
    _, UA = np.linalg.eigh(A)
    _, UB = np.linalg.eigh(B)
    p_spec, _ = hungarian_max(np.abs(UA) @ np.abs(UB).T)
    inits.append(p_spec)
    rankS = np.argsort(np.argsort(np.diag(MS)))
    rankR = np.argsort(np.argsort(np.diag(MR)))
    inits.append(np.argsort(rankR)[rankS])  # match heads by norm rank
    inits.extend(extra_inits)

    best_p, best_f = None, -np.inf
    for p0 in inits:
        p = np.array(p0, dtype=np.int64)
        cur = f(p)
        for _ in range(MAX_QAP_PASSES):
            improved = False
            for i in range(n - 1):
                for j in range(i + 1, n):
                    q = p.copy()
                    q[i], q[j] = q[j], q[i]
                    fq = f(q)
                    if fq > cur + 1e-15:
                        p, cur, improved = q, fq, True
            if not improved:
                break
        if cur > best_f:
            best_p, best_f = p, cur
    return best_p, best_f


# ------------------------------------------------------- within-head Procrustes


def within_head_align(S, Rt, n_heads: int, hd: int):
    """Per-head orthogonal Procrustes O_h = polar(S_h Rt_h^T), row-side.

    Returns (O [n_heads,hd,hd], mean overlap, frac_near_perm, sum of all
    singular values). Overlap_h = sum sv(S_h Rt_h^T) / (||S_h||_F ||Rt_h||_F)
    is 1.0 iff S_h = O R_t,h exactly; it is the per-head subspace overlap.
    """
    n = S.shape[1]
    BS = np.asarray(S).reshape(n_heads, hd, n)
    BR = np.asarray(Rt).reshape(n_heads, hd, n)
    M = np.empty((n_heads, hd, hd), dtype=np.float64)
    for h in range(n_heads):
        M[h] = BS[h] @ BR[h].T
    U, sv, Vt = np.linalg.svd(M)
    O = U @ Vt
    na = np.linalg.norm(BS, axis=(1, 2))
    nb = np.linalg.norm(BR, axis=(1, 2))
    ov = sv.sum(axis=1) / np.maximum(na * nb, 1e-300)
    am = np.abs(O)
    rowmax = am.max(axis=2)
    argm = am.argmax(axis=2)
    near = float(
        np.mean(
            [len(np.unique(argm[h])) == hd and np.all(rowmax[h] > 0.99) for h in range(n_heads)]
        )
    )
    return O, float(ov.mean()), near, float(sv.sum())


def apply_within(S, O, n_heads: int, hd: int) -> np.ndarray:
    """Apply blockdiag(O^T) to the rows of S."""
    n = S.shape[1]
    BS = np.asarray(S).reshape(n_heads, hd, n)
    out = np.empty_like(BS)
    Ot = O.transpose(0, 2, 1)
    for h in range(n_heads):
        out[h] = Ot[h] @ BS[h]
    return out.reshape(n_heads * hd, n)


def extract_tau(O) -> np.ndarray:
    """Within-head channel permutation from a near-permutation Procrustes O."""
    return np.abs(O).argmax(axis=2)  # [n_heads, hd]


# ------------------------------------------------------------- core alignment


def _pipeline(S, R, sig, n_heads, hd, nrmS, nrmR, order: str) -> dict:
    """One (candidate x order) pipeline. Aligns the REFERENCE to the subject."""
    Rt = R[head_rows(sig, hd)]
    if order == "col_then_within":
        X = S.T @ Rt
        pi, obj = hungarian_max(X)
        del X
        Rtt = Rt[:, pi]
        O, ov, near, num = within_head_align(S, Rtt, n_heads, hd)
        del Rtt
    elif order == "within_then_col":
        O, _, near, _ = within_head_align(S, Rt, n_heads, hd)  # pre-column O
        St = apply_within(S, O, n_heads, hd)
        X = St.T @ Rt
        pi, obj = hungarian_max(X)
        Rtt = Rt[:, pi]
        del X
        _, ov, _, num = within_head_align(St, Rtt, n_heads, hd)
        del St, Rtt
    else:
        raise ValueError(order)
    return dict(
        order=order,
        head_perm=np.asarray(sig, dtype=np.int64),
        col_perm=pi,
        within_O=O,
        subspace_overlap=ov,
        frac_near_perm=near,
        final_num=num,
        perm_only_num=obj,
    )


def align_pair(S: np.ndarray, R: np.ndarray, n_heads: int, hd: int, fixed=None) -> dict:
    """Full candidate search (fixed=None) or transfer eval (fixed=(sig,pi)).

    Returns a record with rho_before/rho_after and component statistics; the
    winning pipeline's permutation arrays are under perms.
    """
    t0 = time.time()
    nrmS = float(np.linalg.norm(S))
    nrmR = float(np.linalg.norm(R))
    denom = max(nrmS * nrmR, 1e-300)
    n = S.shape[1]
    assert S.shape == R.shape and S.shape[0] == n_heads * hd
    rho_before = float(np.einsum("ij,ij->", S, R) / denom)
    rec: dict = {"rho_before": rho_before}

    if fixed is not None:
        sig = np.asarray(fixed[0], dtype=np.int64)
        pi = np.asarray(fixed[1], dtype=np.int64)
        Rt = R[head_rows(sig, hd)]
        Rtt = Rt[:, pi]
        O, ov, near, num = within_head_align(S, Rtt, n_heads, hd)
        rec.update(
            mode="transfer",
            route="consensus",
            order="fixed",
            subspace_overlap=ov,
            frac_near_perm=near,
            rho_after=num / denom,
            perm_only=float(np.einsum("ij,ij->", S, Rtt) / denom),
            wall_s=time.time() - t0,
        )
        rec["perms"] = dict(
            head_perm=[int(x) for x in sig],
            col_perm=[int(x) for x in pi],
            within_tau=None if near < 1.0 else extract_tau(O).tolist(),
        )
        return rec

    # ---- head-matching candidates
    BS = S.reshape(n_heads, hd, n)
    BR = R.reshape(n_heads, hd, n)
    dS = BS.reshape(n_heads, -1)
    dR = BR.reshape(n_heads, -1)
    nS = np.linalg.norm(dS, axis=1)
    nR = np.linalg.norm(dR, axis=1)
    D = (dS / np.maximum(nS, 1e-300)[:, None]) @ (dR / np.maximum(nR, 1e-300)[:, None]).T
    sigD, qD = hungarian_max(D)
    MS = dS @ dS.T  # head-head Grams: invariant to column-side orthogonal maps
    MR = dR @ dR.T
    sigG, fG = qap_match(MS, MR, extra_inits=[sigD])
    C = S @ R.T  # block cross-Grams for Procrustes-quality route
    Qm = np.empty((n_heads, n_heads))
    for h in range(n_heads):
        for g in range(n_heads):
            blk = C[h * hd : (h + 1) * hd, g * hd : (g + 1) * hd]
            Qm[h, g] = np.linalg.svd(blk, compute_uv=False).sum()
    Qm /= np.maximum(np.outer(nS, nR), 1e-300)
    del C
    sigQ, qQ = hungarian_max(Qm)

    cands = {
        "identity": (np.arange(n_heads), float(np.diag(D).mean())),
        "direct": (sigD, qD),
        "gram_qap": (sigG, fG),
        "procrustes": (sigQ, qQ),
    }

    best = None
    table = {}
    for name, (sig, proxy) in cands.items():
        entry = {"proxy": float(proxy)}
        for order, key in (("col_then_within", "a"), ("within_then_col", "b")):
            pl = _pipeline(S, R, sig, n_heads, hd, nrmS, nrmR, order)
            pl["route"] = name
            pl["proxy"] = float(proxy)
            pl["rho_after"] = pl["final_num"] / denom
            pl["perm_only"] = pl["perm_only_num"] / denom
            entry[f"rho_after_{key}"] = pl["rho_after"]
            if best is None or pl["rho_after"] > best["rho_after"]:
                best = pl
        table[name] = entry

    O = best.pop("within_O")
    near = best["frac_near_perm"]
    sig_w = best.pop("head_perm")
    pi_w = best.pop("col_perm")
    best.pop("final_num")
    best.pop("perm_only_num")
    rec.update(best)
    rec["mode"] = "fit"
    rec["candidate_table"] = table
    rec["head_perm_is_identity"] = bool(np.array_equal(sig_w, np.arange(n_heads)))
    rec["col_perm_is_identity"] = bool(np.array_equal(pi_w, np.arange(n)))
    rec["wall_s"] = time.time() - t0
    rec["perms"] = dict(
        head_perm=[int(x) for x in sig_w],
        col_perm=[int(x) for x in pi_w],
        within_tau=None if near < 1.0 else extract_tau(O).tolist(),
    )
    return rec


# ------------------------------------------------------------------- loaders


def tensor_name(layer: int, role: str) -> str:
    return f"model.layers.{layer}.self_attn.{role}_proj.weight"


def load_pair(subj, ref, layer: int, role: str, shift: int):
    """fp64 [heads*hd, n_channels] pair (+ fp32-content digests)."""
    n_heads, hd = ROLES[role]
    vs, _ = blobs.open_tensor(subj[0], subj[1], tensor_name(layer, role))
    vr, _ = blobs.open_tensor(ref[0], ref[1], tensor_name(layer + shift, role))
    ds, dr = sha256_f32(vs), sha256_f32(vr)
    S = np.asarray(vs).astype(np.float64)
    R = np.asarray(vr).astype(np.float64)
    if role == "o":  # heads live on the input side: transpose
        S = np.ascontiguousarray(S.T)
        R = np.ascontiguousarray(R.T)
    if S.shape[0] != n_heads * hd or S.shape != R.shape:
        raise RuntimeError(f"shape mismatch for {role}@{layer}: {S.shape} vs {R.shape}")
    return S, R, ds, dr


def available(pair, layer: int, role: str) -> tuple[bool, str]:
    try:
        mm, _ = blobs.open_tensor(pair[0], pair[1], tensor_name(layer, role))
        del mm
        return True, ""
    except FileNotFoundError as e:
        return False, f"missing: {str(e)[:120]}"
    except RuntimeError as e:
        return False, f"unavailable (still downloading): {str(e)[:120]}"


# ------------------------------------------------------------- worker tasks


def _task(t: dict) -> dict:
    kind = t["kind"]
    if kind == "fit":
        S, R, ds, dr = load_pair(t["subj"], t["ref"], t["layer"], t["role"], t["shift"])
        rec = align_pair(S, R, *ROLES[t["role"]])
        del S, R
        rec.update(
            layer=t["layer"],
            role=t["role"],
            ref_layer=t["layer"] + t["shift"],
            digests={"subject": ds, "reference": dr},
            status="ok",
        )
        return rec
    if kind == "transfer":
        S, R, ds, dr = load_pair(t["subj"], t["ref"], t["layer"], t["role"], t["shift"])
        rec = align_pair(S, R, *ROLES[t["role"]], fixed=(t["sig"], t["pi"]))
        del S, R
        rec.update(
            layer=t["layer"],
            role=t["role"],
            ref_layer=t["layer"] + t["shift"],
            digests={"subject": ds, "reference": dr},
            status="ok",
        )
        return rec
    if kind == "fixture":
        rng = np.random.default_rng(t["seed"])
        n_heads, hd = ROLES[t["role"]]
        if t.get("unrelated_layer") is not None:
            R, _, _, _ = load_pair(t["ref"], t["ref"], t["unrelated_layer"], t["role"], 0)
            Sref = R.copy()
            R, _, _, _ = load_pair(t["ref"], t["ref"], t["fixture_layer"], t["role"], 0)
        else:
            R, _, _, _ = load_pair(t["ref"], t["ref"], t["fixture_layer"], t["role"], 0)
            Sref = R
        S, expected = build_fixture(Sref, n_heads, hd, rng, t["inject"])
        rec = align_pair(S, R, n_heads, hd)
        perms = rec.pop("perms")
        sig = np.array(perms["head_perm"])
        pi = np.array(perms["col_perm"])
        tau = np.array(perms["within_tau"]) if perms["within_tau"] else None
        exp_sig = expected.get("head_perm")
        exp_pi = expected.get("col_perm")
        exp_tau = expected.get("within")
        exact_sig = None if exp_sig is None else bool(np.array_equal(sig, exp_sig))
        exact_pi = None if exp_pi is None else bool(np.array_equal(pi, exp_pi))
        exact_tau = None
        if exp_tau is not None:
            exact_tau = (
                tau is not None
                and tau.shape == exp_tau.shape
                and bool(np.array_equal(tau, exp_tau))
            )
        rec.update(
            fixture=t["name"],
            role=t["role"],
            inject=t["inject"],
            exact_sig=exact_sig,
            exact_pi=exact_pi,
            exact_tau=exact_tau,
            recovered_head_is_identity=bool(np.array_equal(sig, np.arange(n_heads))),
            recovered_col_is_identity=bool(np.array_equal(pi, np.arange(S.shape[1]))),
            gate_overlap=bool(rec["subspace_overlap"] >= GATE_OVERLAP),
            wall_s_total=rec["wall_s"],
        )
        return rec
    raise ValueError(kind)


def build_fixture(R64, n_heads: int, hd: int, rng, inject: dict):
    """Synthetic 'Pangu': S = blockdiag(P_tau) Pi_head R Pi_col (+ noise)."""
    S = np.array(R64, dtype=np.float64, copy=True)
    expected: dict = {}
    if "col" in inject:
        cperm = rng.permutation(S.shape[1])
        S = S[:, cperm]
        expected["col_perm"] = cperm
    if "head" in inject:
        hp = rng.permutation(n_heads)
        S = S[head_rows(hp, hd)]
        expected["head_perm"] = hp
    if "within" in inject:
        taus = np.stack([rng.permutation(hd) for _ in range(n_heads)])
        for h in range(n_heads):
            S[h * hd : (h + 1) * hd] = S[h * hd : (h + 1) * hd][taus[h]]
        expected["within"] = taus
    if inject.get("noise", 0):
        eps = inject["noise"] * float(np.linalg.norm(R64)) / np.sqrt(R64.size)
        S = S + rng.normal(0.0, eps, S.shape)
    return np.ascontiguousarray(S), expected


# ------------------------------------------------------------------ selftest

FIXTURES = [
    dict(name="F1_q_head+col", role="q", inject={"head": 1, "col": 1}, gate=True),
    dict(name="F2_q_head", role="q", inject={"head": 1}, gate=True),
    dict(name="F3_q_col", role="q", inject={"col": 1}, gate=True),
    dict(name="F4_q_head+within", role="q", inject={"head": 1, "within": 1}, gate=True),
    dict(name="F5_k_head+col", role="k", inject={"head": 1, "col": 1}, gate=True),
    dict(name="F6_o_head+col", role="o", inject={"head": 1, "col": 1}, gate=True),
    dict(
        name="F7_q_negative_unrelated",
        role="q",
        inject={"head": 1, "col": 1},
        unrelated=True,
        gate=True,
        negative=True,
    ),
    dict(
        name="F8_q_head+col+5pct_noise",
        role="q",
        inject={"head": 1, "col": 1, "noise": 0.05},
        gate=False,
    ),
]


def selftest_main(argv) -> int:
    ap = argparse.ArgumentParser(prog="align.py selftest")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--fixture-layer", type=int, default=0)
    ap.add_argument("--unrelated-layer", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=str(REPORTS / "align_selftest.json"))
    args = ap.parse_args(argv)
    ref = parse_repo_rev(args.reference)
    fl, ul = args.fixture_layer, args.unrelated_layer
    for role in ROLES:
        ok, why = available(ref, fl, role)
        ok2, why2 = available(ref, ul, "q")
        if not ok or not ok2:
            raise SystemExit(f"selftest needs reference layers {fl} and {ul} on disk: {why}{why2}")

    tasks = []
    for i, fx in enumerate(FIXTURES):
        t = dict(
            kind="fixture",
            name=fx["name"],
            role=fx["role"],
            inject=fx["inject"],
            fixture_layer=fl,
            unrelated_layer=ul if fx.get("unrelated") else None,
            seed=SEED + i,
            ref=ref,
        )
        tasks.append((fx, t))

    t0 = time.time()
    workers = max(1, min(4, args.workers))
    with Pool(workers) as pool:
        results = pool.map(_task, [t for _, t in tasks])
    wall = time.time() - t0

    records, passed = [], True
    for (fx, _), rec in zip(tasks, results):
        if fx.get("negative"):
            ok = rec["rho_after"] < 0.5 and rec["rho_before"] < 0.5
            detail = f"negative control rho_after={rec['rho_after']:.4f} < 0.5"
        elif fx["gate"]:
            checks = [rec["exact_sig"], rec["exact_pi"], rec["gate_overlap"]]
            if fx["inject"].get("within"):
                checks.append(rec["exact_tau"])
            ok = all(c is not False for c in checks) and rec["subspace_overlap"] >= GATE_OVERLAP
            detail = (
                f"exact_sig={rec['exact_sig']} exact_pi={rec['exact_pi']} "
                f"exact_tau={rec['exact_tau']} overlap={rec['subspace_overlap']:.15f}"
            )
        else:
            ok = None  # recorded, not gated
            detail = f"noise probe rho_after={rec['rho_after']:.4f} exact_pi={rec['exact_pi']}"
        if ok is False:
            passed = False
        rec["gate_pass"] = ok
        rec["gate_detail"] = detail
        records.append({k: v for k, v in rec.items() if k != "candidate_table"})

    doc = {
        "schema": "pangu-align-selftest-1",
        "node": "wave2-align",
        "generated_utc": utcnow(),
        "code_version": CODE_VERSION,
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "protocol": "FastAnalysis: exact recovery required on real tensors at true shape before any real-pair verdict",
        "gate_overlap": GATE_OVERLAP,
        "reference": {"repo": ref[0], "revision": ref[1]},
        "fixture_layers": {"primary": fl, "unrelated": ul},
        "fixtures": records,
        "passed": bool(passed),
        "wall_s": wall,
        "workers": workers,
        "env": {
            "numpy": np.__version__,
            "scipy": __import__("scipy").__version__,
            "ncpu": os.cpu_count(),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1))
    sidecar = Path(str(out) + ".sha256")
    sidecar.write_text(hashlib.sha256(out.read_bytes()).hexdigest() + "  " + out.name + "\n")
    print(f"[align] selftest {'PASSED' if passed else 'FAILED'} -> {out} ({wall:.0f}s)")
    for rec in records:
        print(f"  {rec['fixture']}: gate={rec['gate_pass']}  {rec['gate_detail']}")
    return 0 if passed else 1


# ------------------------------------------------------------------- run node


def _calibration_numbers(paths: list[Path]) -> dict:
    cal = {}
    for p in paths:
        if not p.exists():
            continue
        doc = json.loads(p.read_text())
        per_role: dict[str, list[float]] = {}
        n_layers = 0
        for entry in doc.get("per_layer", []):
            if entry.get("status") != "ok":
                continue
            n_layers += 1
            for role, rec in entry.get("roles", {}).items():
                per_role.setdefault(role, []).append(rec.get("rho_after", 0.0))
        if "anchor" in p.name:
            kind = "anchor"
        elif "null" in p.name:
            kind = "null"
        else:
            kind = p.stem
        cal[kind] = {
            "path": str(p),
            "rho_after_median": {r: float(np.median(v)) for r, v in per_role.items()},
            "rho_after_max": {r: float(np.max(v)) for r, v in per_role.items()},
            "n_layers": n_layers,
        }
    return cal


def run_main(argv) -> int:
    ap = argparse.ArgumentParser(prog="align.py run")
    ap.add_argument("--subject", required=True, help="<repo>/<revision>")
    ap.add_argument("--reference", required=True, help="<repo>/<revision>")
    ap.add_argument("--layers", default=None, help="e.g. 0,1,2 or 0-47 (default all 48)")
    ap.add_argument("--roles", default="q,k,v,o")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument(
        "--shift",
        type=int,
        default=0,
        help="pair subject layer L with reference layer L+shift (null calibration)",
    )
    ap.add_argument(
        "--label", default="subject", help="subject | anchor | null (artifact metadata)"
    )
    ap.add_argument("--out", default=None)
    ap.add_argument("--perms-out", default=None)
    ap.add_argument("--selftest-report", default=str(REPORTS / "align_selftest.json"))
    ap.add_argument("--calibration", default=None, help="comma-separated anchor/null report paths")
    args = ap.parse_args(argv)

    subj = parse_repo_rev(args.subject)
    ref = parse_repo_rev(args.reference)
    layers = parse_layers(args.layers)
    roles = [r for r in args.roles.split(",") if r]
    label = args.label
    out = Path(args.out) if args.out else REPORTS / f"align_{label}.json"
    perms_out = (
        Path(args.perms_out) if args.perms_out else Path(str(out).replace(".json", "_perms.json"))
    )

    selftest_rep = None
    if Path(args.selftest_report).exists():
        selftest_rep = json.loads(Path(args.selftest_report).read_text())
    gate_ok = bool(selftest_rep and selftest_rep.get("passed"))

    # ---- coverage probe (never block on downloads; skip and record)
    fit_tasks, missing, avail_layers = [], [], set()
    for L in layers:
        for role in roles:
            ok_s, why_s = available(subj, L, role)
            ok_r, why_r = available(ref, L + args.shift, role)
            if ok_s and ok_r:
                fit_tasks.append(
                    dict(kind="fit", subj=subj, ref=ref, layer=L, role=role, shift=args.shift)
                )
                avail_layers.add(L)
            else:
                missing.append({"layer": L, "role": role, "reason": why_s or why_r})
    avail_layers = sorted(avail_layers)
    train_avail = [L for L in avail_layers if L in TRAIN_LAYERS]
    eval_avail = [L for L in avail_layers if L in EVAL_LAYERS]
    coverage = {
        "requested_layers": layers,
        "requested_roles": roles,
        "available_layers": avail_layers,
        "train_layers_available": train_avail,
        "eval_layers_available": eval_avail,
        "missing_count": len(missing),
        "missing": missing,
        "shift": args.shift,
        "status": "complete" if not missing else "incomplete_coverage",
    }
    if not fit_tasks:
        doc = _empty_doc(subj, ref, args, coverage, selftest_rep, label)
        _write_artifacts(doc, out, perms_out, {})
        print(
            f"[align] incomplete coverage: no subject layers available; missing {len(missing)} (layer,role) pairs -> {out}"
        )
        return 0

    # ---- phase 1: independent fits (train + eval layers)
    t0 = time.time()
    workers = max(1, min(4, args.workers))
    with Pool(workers) as pool:
        fit_results = pool.map(_task, fit_tasks)
    fit_by = {(r["layer"], r["role"]): r for r in fit_results}
    print(f"[align] {label}: {len(fit_results)} fit tasks done in {time.time() - t0:.0f}s")

    # ---- phase 2: consensus from train layers + transfer to eval layers
    transfer_results = []
    consensus = {}
    if train_avail and eval_avail:
        for role in roles:
            n_heads, hd = ROLES[role]
            n = nm.HIDDEN
            sigs = [np.array(fit_by[(L, role)]["perms"]["head_perm"]) for L in train_avail]
            pis = [np.array(fit_by[(L, role)]["perms"]["col_perm"]) for L in train_avail]
            Vsig = np.zeros((n_heads, n_heads), dtype=np.int32)
            Vpi = np.zeros((n, n), dtype=np.int32)
            idx = np.arange(n)
            for sg, pi in zip(sigs, pis):
                Vsig[np.arange(n_heads), sg] += 1
                Vpi[idx, pi] += 1
            sig_cons, _ = hungarian_max(Vsig)
            pi_cons, _ = hungarian_max(Vpi)
            sig_consist = float(np.mean([np.mean(s == sig_cons) for s in sigs]))
            pi_consist = float(np.mean([np.mean(p == pi_cons) for p in pis]))
            consensus[role] = {
                "n_train_layers": len(train_avail),
                "sig_consistency": sig_consist,
                "pi_consistency": pi_consist,
                "sig_cons": sig_cons.tolist(),
                "pi_cons": pi_cons.tolist(),
            }
        transfer_tasks = [
            dict(
                kind="transfer",
                subj=subj,
                ref=ref,
                layer=L,
                role=role,
                shift=args.shift,
                sig=consensus[role]["sig_cons"],
                pi=consensus[role]["pi_cons"],
            )
            for L in eval_avail
            for role in roles
        ]
        with Pool(workers) as pool:
            transfer_results = pool.map(_task, transfer_tasks)
        print(f"[align] {label}: {len(transfer_results)} transfer tasks done")

    # ---- calibration + verdicts
    cal_paths = (
        [Path(p) for p in args.calibration.split(",")]
        if args.calibration
        else [REPORTS / "align_anchor.json", REPORTS / "align_null.json"]
    )
    calibration = _calibration_numbers(cal_paths) if label == "subject" else {}
    verdicts = {}
    if label == "subject":
        anchor_med = calibration.get("anchor", {}).get("rho_after_median", {})
        null_max = calibration.get("null", {}).get("rho_after_max", {})
        for (L, role), rec in fit_by.items():
            if not gate_ok:
                v = "blocked_selftest"
            elif role in anchor_med and role in null_max:
                anchor_bar = anchor_med[role] - ANCHOR_SLACK
                null_bar = null_max[role] + NULL_MARGIN
                if rec["rho_before"] >= anchor_bar:
                    v = "converged_identity"
                elif rec["rho_after"] >= anchor_bar and rec["rho_after"] >= null_bar:
                    v = "converged"
                elif rec["rho_after"] >= null_bar:
                    v = "weakly_converged"
                else:
                    v = "not_converged"
                rec["anchor_bar"] = anchor_bar
                rec["null_bar"] = null_bar
            else:
                v = "uncalibrated"
            verdicts[f"{L}.{role}"] = v
            rec["verdict"] = v
        for rec in transfer_results:
            rec["verdict"] = "transfer_evaluation" if gate_ok else "blocked_selftest"
    else:
        for rec in fit_results:
            rec["verdict"] = "calibration"
        for rec in transfer_results:
            rec["verdict"] = "calibration"

    # ---- assemble artifact
    per_layer = []
    perms_doc = {}
    for L in avail_layers:
        entry = {"layer": L, "status": "ok", "roles": {}}
        vlist = []
        for role in roles:
            rec = fit_by[(L, role)]
            perms = rec.pop("perms")
            perms_doc[f"{L}.{role}"] = perms
            rec.pop("candidate_table", None)
            entry["roles"][role] = rec
            vlist.append(rec["verdict"])
        entry["verdict"] = vlist[0] if len(set(vlist)) == 1 else "mixed"
        per_layer.append(entry)
    transfer_by_layer = {}
    for rec in transfer_results:
        transfer_by_layer.setdefault(rec["layer"], {})[rec["role"]] = {
            k: v for k, v in rec.items() if k not in ("perms", "digests")
        }
        p = rec.pop("perms", None)
        if p:
            perms_doc[f"{rec['layer']}.{rec['role']}.transfer"] = p

    inputs_digest = hashlib.sha256(
        json.dumps(
            {
                "subject": subj,
                "reference": ref,
                "shift": args.shift,
                "code_version": CODE_VERSION,
                "tensors": sorted(
                    f"{r['layer']}.{r['role']}:{r['digests']['subject'][:16]}/{r['digests']['reference'][:16]}"
                    for r in fit_results
                ),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()

    converged = [p for p in per_layer if p["verdict"] in ("converged", "converged_identity")]
    convergence_block = None
    if transfer_results:
        tr_by_role: dict[str, list[float]] = {}
        for rec in transfer_results:
            tr_by_role.setdefault(rec["role"], []).append(rec["rho_after"])
        anchor_med = (
            calibration.get("anchor", {}).get("rho_after_median", {}) if calibration else {}
        )
        null_max = calibration.get("null", {}).get("rho_after_max", {}) if calibration else {}
        consistency = {
            r: {k: v for k, v in c.items() if k.endswith("consistency")}
            for r, c in consensus.items()
        }
        reaches_anchor = bool(
            gate_ok
            and anchor_med
            and all(
                float(np.median(tr_by_role.get(r, [0.0]))) >= anchor_med.get(r, 1.0) - ANCHOR_SLACK
                for r in ROLES
            )
        )
        convergence_block = {
            "test": "held-out transfer (pre-registered)",
            "transfer_rho_median": {r: float(np.median(v)) for r, v in tr_by_role.items()},
            "null_rho_after_max": null_max,
            "anchor_rho_after_median": anchor_med,
            "perm_consistency": consistency,
            "alignment_converges": reaches_anchor,
            "note": (
                "A real hidden-channel/head permutation is layer-independent and must "
                "survive the consensus transfer to held-out layers. Per-layer refits can "
                "overfit the free permutation+rotation DOF, so refit-only lifts above the "
                "null do not establish convergence (GOAL SS10.6: if alignment fails to "
                "converge, the permutation-invariant branch proceeds and element-aligned "
                "statistics are reclassified)."
            ),
        }
    doc = {
        "schema": "pangu-align-1",
        "node": "wave2-align",
        "label": label,
        "generated_utc": utcnow(),
        "code_version": CODE_VERSION,
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs_digest": inputs_digest,
        "inputs": {
            "subject": {"repo": subj[0], "revision": subj[1]},
            "reference": {"repo": ref[0], "revision": ref[1]},
            "shift": args.shift,
        },
        "preregistration": {
            "train_layers": TRAIN_LAYERS,
            "eval_layers": EVAL_LAYERS,
            "note": (
                "Split {0..23} train / {24..47} eval pre-registered in the wave2 align "
                "assignment before any subject attention byte was read (subject ranged "
                "shards still downloading at partial-run time). Consensus permutation "
                "fitted on train layers only (Hungarian on per-layer vote matrices), "
                "transferred to held-out layers; eval layers also get an independent "
                "refit as a per-layer-permutation diagnostic."
            ),
            "candidate_routes": ["identity", "direct", "gram_qap", "procrustes"],
            "orders": ["col_then_within", "within_then_col"],
            "selection": "max final aligned trace correlation (fp64)",
            "thresholds": {"anchor_slack": ANCHOR_SLACK, "null_margin": NULL_MARGIN},
            "verdict_defs": {
                "converged_identity": "rho_before >= anchor bar (element-aligned stats valid)",
                "converged": "rho_after >= anchor bar and >= null bar",
                "weakly_converged": "rho_after >= null bar only",
                "not_converged": "below null bar",
            },
        },
        "selftest_gate": {
            "report": str(Path(args.selftest_report)),
            "passed": gate_ok,
        },
        "calibration": calibration,
        "coverage": coverage,
        "per_layer": per_layer,
        "eval_transfer": transfer_by_layer,
        "train_consensus": consensus,
        "perms_file": str(perms_out),
        "summary": {
            "n_layers_available": len(avail_layers),
            "n_layers_converged": len(converged),
            "alignment_converged": (
                convergence_block["alignment_converges"]
                if convergence_block
                else bool(converged) and len(converged) == len(per_layer)
            ),
            "convergence": convergence_block,
            "verdict_counts": _tally(verdicts),
            "wall_s": time.time() - t0,
            "workers": workers,
        },
        "env": {
            "numpy": np.__version__,
            "scipy": __import__("scipy").__version__,
            "ncpu": os.cpu_count(),
        },
    }
    _write_artifacts(doc, out, perms_out, perms_doc)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(
            json.dumps(
                {
                    "ts": utcnow(),
                    "node": "wave2-align",
                    "label": label,
                    "subject": "/".join(subj),
                    "reference": "/".join(ref),
                    "shift": args.shift,
                    "out": str(out),
                    "coverage_status": coverage["status"],
                    "layers_available": len(avail_layers),
                    "wall_s": doc["summary"]["wall_s"],
                }
            )
            + "\n"
        )
    print(f"[align] {label}: coverage={coverage['status']} layers={avail_layers} -> {out}")
    for p in per_layer:
        line = "  ".join(
            f"{r}: {d['rho_before']:.3f}->{d['rho_after']:.3f} [{d['verdict']}]"
            for r, d in p["roles"].items()
        )
        print(f"  L{p['layer']}: {line}")
    return 0


def _tally(verdicts: dict) -> dict:
    out: dict = {}
    for v in verdicts.values():
        out[v] = out.get(v, 0) + 1
    return out


def _empty_doc(subj, ref, args, coverage, selftest_rep, label):
    return {
        "schema": "pangu-align-1",
        "node": "wave2-align",
        "label": label,
        "generated_utc": utcnow(),
        "code_version": CODE_VERSION,
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs": {
            "subject": {"repo": subj[0], "revision": subj[1]},
            "reference": {"repo": ref[0], "revision": ref[1]},
            "shift": args.shift,
        },
        "selftest_gate": {"passed": bool(selftest_rep and selftest_rep.get("passed"))},
        "coverage": coverage,
        "per_layer": [],
        "eval_transfer": {},
        "train_consensus": {},
        "summary": {
            "n_layers_available": 0,
            "alignment_converged": False,
            "verdict_counts": {},
            "status": "incomplete_coverage",
        },
        "note": "no subject layers on disk yet; rerun after the ranged shards land",
    }


def _write_artifacts(doc: dict, out: Path, perms_out: Path, perms_doc: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if perms_doc:
        perms_out.write_text(json.dumps({"for": str(out), "perms": perms_doc}))
        doc["perms_file"] = str(perms_out)
    out.write_text(json.dumps(doc, indent=1))
    Path(str(out) + ".sha256").write_text(
        hashlib.sha256(out.read_bytes()).hexdigest() + "  " + out.name + "\n"
    )


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        return selftest_main(sys.argv[2:])
    return run_main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
