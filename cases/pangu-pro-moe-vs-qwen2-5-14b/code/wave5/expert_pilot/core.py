"""Wave-5 expert-lineage pilot machinery (EXPLORATORY; GOAL SS8).

Shared code for:
  * pilot_run.py  - blinded synthetic Pangu-shaped fixtures (power/specificity)
  * real_run.py   - the 6 available subject layers vs Qwen dense (if powered)

Method (dag_parallelism.md SS3 'Expert subspace'):
  JL-sketch both sides to d=256 (fp32), brute-force sketch matmul for candidate
  shortlists (~top-100 per parent neuron), exact fp64 rescoring of shortlists,
  neuron-triplet (gate-row / up-row / down-column) consistency.

Neuron orientation convention (Pangu / Qwen2 style):
  gate_proj [I, H]  rows = neurons        (I: 13824 dense parent, 1344 routed / 5376 shared child)
  up_proj   [I, H]  rows = neurons
  down_proj [H, I]  columns = neurons
Parent neuron j "copied" into child slot s  <=>  gate[s]==gate[j], up[s]==up[j],
down[:,s]==down[:,j].

FROZEN-code boundary: this file imports blobs.py / name_map.py read-only and
never modifies wave1/wave34 artifacts.

Slot layout on the child side (total 91,392 = 64*1344 routed + 5376 shared):
  slot index = expert_id * 1344 + row      for routed experts 0..63
  slot index = 86016 + row                 for the shared expert
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
WAVE5 = REPO_ROOT / ".scratch/pangu/wave5/expert_pilot"
sys.path.insert(0, str(REPO_ROOT / ".scratch/pangu/wave1/extract"))
sys.path.insert(0, str(REPO_ROOT / ".scratch/pangu/wave1/adapter"))

import blobs  # noqa: E402

H = 5120
I_DENSE = 13824
N_EXP = 64
I_MOE = 1344
I_SHARED = 5376
N_SLOTS = N_EXP * I_MOE + I_SHARED  # 91,392 (86,016 routed-only)
D_SKETCH = 256
TOPK = 100

SUBJ = ("IntervitensInc/pangu-pro-moe-model", "de0cda650ed01675fbe689f9a525b6a8767981d5")
REF = ("Qwen/Qwen2.5-14B", "97e1e76335b7017d8f67c08a19d103c0504298c9")


# ------------------------------------------------------------------ sketching


def jl_sketch_mat(rng, d: int = D_SKETCH, h: int = H, kind: str = "rademacher"):
    """JL sketch matrix S (H x d). Rademacher +-1/sqrt(d) is a valid JL map and
    exactly reproduces the 'sparse Rademacher' family used by prior waves."""
    if kind == "rademacher":
        return rng.choice(np.float32([-1.0, 1.0]), size=(h, d)) / np.float32(np.sqrt(d))
    if kind == "gaussian":
        return (rng.standard_normal((h, d), dtype=np.float32) / np.sqrt(d)).astype(np.float32)
    raise ValueError(kind)


def sketch_rows(rows_f32, S):
    """rows [n, H] fp32 -> sketch [n, d] = rows @ S."""
    return np.asarray(rows_f32, dtype=np.float32) @ S


def shortlist_topk(sk_parent, sk_child, k: int = TOPK, n_batches: int = 64):
    """Brute-force sketch cosine shortlist: for each parent row the k child
    slots with the highest sketch cosine. Memory-batched.

    sk_parent [n_p, d] fp32 (L2-normalized), sk_child [n_c, d] fp32 (normalized)
    Returns idx [n_p, k] int32 (unsorted candidates; order within batch is by
    score descending only approximately - we keep the k largest per row).
    """
    n_p = sk_parent.shape[0]
    idx = np.empty((n_p, k), dtype=np.int32)
    B = (n_p + n_batches - 1) // n_batches
    for b in range(n_batches):
        s = b * B
        e = min(s + B, n_p)
        sims = sk_parent[s:e] @ sk_child.T  # [b, n_c] fp32
        # top-k without full argsort: partition then sort the slice
        if k < sk_child.shape[0]:
            part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
            rows = np.arange(e - s)[:, None]
            ord_ = np.argsort(-sims[rows, part], axis=1)
            idx[s:e] = part[rows, ord_]
        else:
            idx[s:e] = np.argsort(-sims, axis=1)[:, :k]
    return idx


def exact_rescore(parent_rows_f64, child_rows_f64, cand_idx):
    """fp64 exact cosine of each parent row against its candidate slots.

    parent_rows [n_p, H] f64 (normalized), child_rows [n_c, H] f64 (normalized),
    cand_idx [n_p, k]. Returns (best_idx [n_p], best_cos [n_p]).
    """
    n_p, k = cand_idx.shape
    best_idx = np.empty(n_p, dtype=np.int64)
    best_cos = np.empty(n_p, dtype=np.float64)
    B = 512
    for s in range(0, n_p, B):
        e = min(s + B, n_p)
        cand = cand_idx[s:e]  # [b, k]
        cr = child_rows_f64[cand]  # [b, k, H]
        sims = np.einsum("bh,bkh->bk", parent_rows_f64[s:e], cr)
        j = np.argmax(sims, axis=1)
        best_idx[s:e] = cand[np.arange(e - s), j]
        best_cos[s:e] = sims[np.arange(e - s), j]
    return best_idx, best_cos


def l2n(a, axis=1, dtype=np.float64):
    a = np.asarray(a, dtype=dtype)
    n = np.linalg.norm(a, axis=axis, keepdims=True)
    return a / np.maximum(n, 1e-300)


def _cos_at_slots(pn, c_f32, slot_idx, out):
    """pn [n, H] fp64-normalized parent rows; c_f32 [n_slots, H] child rows;
    slot_idx [n] chosen slot per parent. out[i] = cos(pn[i], c[slot_idx[i]]).
    Streams child in blocks; converts each block to fp64 only once."""
    n = pn.shape[0]
    B = 4096
    order = np.argsort(slot_idx, kind="stable")
    ss = slot_idx[order]
    for s in range(0, n, B):
        e = min(s + B, n)
        blk = ss[s:e]
        # contiguous-ish expansion; gather rows then normalize in fp64
        rows = c_f32[blk].astype(np.float64)
        rows /= np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-300)
        out[order[s:e]] = np.einsum("nh,nh->n", pn[order[s:e]], rows)


def _cos_at_slots_cols(pn, c_f32, slot_idx, out):
    """Same, for the down role where child columns are the neurons.
    pn [I, H] fp64-normalized parent columns-as-rows; c_f32 [H, n_slots]."""
    n = pn.shape[0]
    B = 4096
    order = np.argsort(slot_idx, kind="stable")
    ss = slot_idx[order]
    for s in range(0, n, B):
        e = min(s + B, n)
        blk = ss[s:e]
        rows = c_f32[:, blk].T.astype(np.float64)  # [b, H]
        rows /= np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-300)
        out[order[s:e]] = np.einsum("nh,nh->n", pn[order[s:e]], rows)


# ------------------------------------------------- triplet consistency scoring


def triplet_stats(
    best_idx_gate, best_cos_gate, up_cos_at_slot, down_cos_at_slot, gate_thresh=0.999
):
    """Aggregate many-to-one assignment statistics.

    up_cos_at_slot / down_cos_at_slot: per-parent-neuron cosine of the child's
    up row / down column at the SAME slot chosen by the gate match.
    Returns a dict of per-layer headline numbers.
    """
    g = best_cos_gate
    u = up_cos_at_slot
    d = down_cos_at_slot
    n = g.shape[0]
    return {
        "n_parent": int(n),
        "gate_cos_ge_999": int((g >= 0.999).sum()),
        "gate_cos_ge_9999": int((g >= 0.9999).sum()),
        "gate_cos_ge_1m4": int((g >= 1 - 1e-4).sum()),
        "gate_cos_ge_1m6": int((g >= 1 - 1e-6).sum()),
        "gate_cos_median": float(np.median(g)),
        "gate_cos_p99": float(np.quantile(g, 0.99)),
        "gate_cos_p999": float(np.quantile(g, 0.999)),
        "gate_cos_p9999": float(np.quantile(g, 0.9999)),
        "gate_cos_max": float(g.max()),
        "triplet_all_ge_999": int(((g >= 0.999) & (u >= 0.999) & (d >= 0.999)).sum()),
        "triplet_all_ge_9999": int(((g >= 0.9999) & (u >= 0.9999) & (d >= 0.9999)).sum()),
        "triplet_median_min3": float(np.median(np.minimum(np.minimum(g, u), d))),
        "up_cos_at_slot_median": float(np.median(u)),
        "down_cos_at_slot_median": float(np.median(d)),
    }


# ------------------------------------------------------- assignment statistics


def many_to_one_stats(best_idx, best_cos, thresh=0.999):
    """How many child slots are claimed by >=1 parent neuron, how many parent
    neurons map to each claimed slot, uniqueness of the argmax assignment."""
    sel = best_idx[best_cos >= thresh]
    uniq, counts = np.unique(sel, return_counts=True)
    return {
        "n_parent_above_thresh": int((best_cos >= thresh).sum()),
        "n_distinct_child_slots_hit": int(len(uniq)),
        "max_parents_per_slot": int(counts.max()) if len(counts) else 0,
        "mean_parents_per_hit_slot": float(counts.mean()) if len(counts) else 0.0,
        "child_slot_coverage": float(len(uniq) / N_SLOTS),
    }


# -------------------------------------------------------------- child loading


def load_child_slot_matrix(repo, rev, layer: int, role: str):
    """Assemble the full [N_SLOTS, H] (role in gate/up) or [H, N_SLOTS] (down)
    fp32 matrix for one subject layer, streaming expert by expert.

    Returns fp32 array. Row index = global slot id (routed experts 0..63 then
    shared appended at 86016).
    """
    out = np.empty((N_SLOTS, H) if role != "down" else (H, N_SLOTS), dtype=np.float32)
    for e in range(N_EXP):
        nm_ = f"model.layers.{layer}.mlp.experts.{e}.{role}_proj.weight"
        mm, meta = blobs.open_tensor(repo, rev, nm_)
        a = np.asarray(mm, dtype=np.float32)  # copy from memmap
        base = e * I_MOE
        if role == "down":
            out[:, base : base + I_MOE] = a
        else:
            out[base : base + I_MOE] = a
        del mm, a
    nm_ = f"model.layers.{layer}.mlp.shared_expert.{role}_proj.weight"
    mm, meta = blobs.open_tensor(repo, rev, nm_)
    a = np.asarray(mm, dtype=np.float32)
    if role == "down":
        out[:, 86016:] = a
    else:
        out[86016:] = a
    del mm, a
    return out


def load_dense(repo, rev, layer: int, role: str):
    nm_ = f"model.layers.{layer}.mlp.{role}_proj.weight"
    mm, meta = blobs.open_tensor(repo, rev, nm_)
    a = np.asarray(mm, dtype=np.float32)
    del mm
    return a


def run_layer(
    repo_p,
    rev_p,
    repo_c,
    rev_c,
    layer,
    rng,
    d=D_SKETCH,
    topk=TOPK,
    parent_loader=None,
    child_loader=None,
    child_layer=None,
):
    """One full layer comparison. parent = dense Qwen-shaped, child = Pangu-shaped.
    Returns per-role matched stats + triplet + assignment stats.

    Uses role-decoupled matching: gate shortlist->exact, then up/down scored at
    the gate-matched slot (and also independently matched, for diagnosis).
    """
    child_layer = child_layer if child_layer is not None else layer
    if parent_loader is None:
        parent_loader = load_dense
    if child_loader is None:
        child_loader = load_child_slot_matrix

    S = jl_sketch_mat(rng, d)
    res = {"layer": layer, "d": d, "topk": topk}

    # ---- gate role drives the assignment
    pg = parent_loader(repo_p, rev_p, layer, "gate").astype(np.float32)
    cg = child_loader(repo_c, rev_c, child_layer, "gate").astype(np.float32)
    skg_p = l2n(sketch_rows(pg, S), dtype=np.float32)
    skg_c = l2n(sketch_rows(cg, S), dtype=np.float32)
    cand = shortlist_topk(skg_p, skg_c, k=topk)
    del skg_p, skg_c
    pg64 = l2n(pg)
    del pg
    cg64 = l2n(cg)
    del cg
    bidx, bcos = exact_rescore(pg64, cg64, cand)
    del cand, pg64, cg64

    # ---- up and down at the matched slot
    # up/down cosines at matched slots, computed without materializing both
    # full fp64 normalized copies: stream the child in slot-blocks.
    pu = parent_loader(repo_p, rev_p, layer, "up").astype(np.float32)
    pu64n = l2n(pu)
    del pu
    cu = child_loader(repo_c, rev_c, child_layer, "up").astype(np.float32)
    up_cos = np.empty(pu64n.shape[0], dtype=np.float64)
    _cos_at_slots(pu64n, cu, bidx, up_cos)
    del cu

    pd = parent_loader(repo_p, rev_p, layer, "down").astype(np.float32)  # [H, I]
    pdn = l2n(pd.T)  # [I, H] normalized rows = original columns
    del pd
    cd = child_loader(repo_c, rev_c, child_layer, "down").astype(np.float32)  # [H, N_SLOTS]
    dn_cos = np.empty(pdn.shape[0], dtype=np.float64)
    _cos_at_slots_cols(pdn, cd, bidx, dn_cos)
    del cd

    res["gate"] = triplet_stats(bidx, bcos, up_cos, dn_cos)
    res["assignment"] = many_to_one_stats(bidx, bcos)
    res["up_at_slot_median"] = float(np.median(up_cos))
    res["down_at_slot_median"] = float(np.median(dn_cos))

    # ---- independent up/down matching (diagnostic: is signal gate-specific?)
    pu2 = parent_loader(repo_p, rev_p, layer, "up").astype(np.float32)
    cu2 = child_loader(repo_c, rev_c, child_layer, "up").astype(np.float32)
    sku_p = l2n(sketch_rows(pu2, S), dtype=np.float32)
    sku_c = l2n(sketch_rows(cu2, S), dtype=np.float32)
    cand_u = shortlist_topk(sku_p, sku_c, k=topk)
    del sku_p, sku_c
    pu2n = l2n(pu2)
    del pu2
    cu2n = l2n(cu2)
    del cu2
    _, ucos_best = exact_rescore(pu2n, cu2n, cand_u)
    res["up_independent_median"] = float(np.median(ucos_best))
    res["up_independent_ge_999"] = int((ucos_best >= 0.999).sum())
    del cand_u, pu2n, cu2n, ucos_best

    return res
