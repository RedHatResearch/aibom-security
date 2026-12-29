"""Wave-5 pilot round 2: 7 blinded arms, exact Pangu geometry.

Arms:
  exact_copy      13824/13824 parent neurons copied verbatim into random child
                  slots (routed + shared pool); rest filler noise.
  split_repeat    all copied + 1/3 extra repeats + 256 split neurons (2 slots,
                  cos ~ 0.707 each).
  drifted_10      copied + additive noise, ||noise|| = 0.10*||row|| (cos~0.995).
  drifted_30      same at 0.30 (cos~0.958) - near the plausible post-FT edge.
  split_energy    half the parent neurons are REPLACED by 2-slot energy splits
                  (cos 1/sqrt(2) ~ 0.707); no intact copy exists for them.
  sparse_reuse    only 10% of parent neurons copied verbatim; rest filler -
                  pruning-style sparse reuse.
  independent     iid gaussian child (negative control).

Blinding: tags F0..F6 shuffled; key in pilot_key.json; scores joined only at
report time.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core as C  # noqa: E402

SEED = 20261231
FAMILIES = [
    "exact_copy",
    "split_repeat",
    "drifted_10",
    "drifted_30",
    "split_energy",
    "sparse_reuse",
    "independent",
]


def add_drift(rng, target, rows_idx, src, frac):
    """Additive gaussian drift: ||noise|| = frac * ||row|| on target[rows_idx]."""
    H = src.shape[1]
    nrm = np.linalg.norm(src, axis=1, keepdims=True)
    scale = (frac * nrm / np.sqrt(H)).astype(np.float32)
    target[rows_idx] += rng.standard_normal(src.shape).astype(np.float32) * scale


def gen_family(rng, family: str):
    H, I = C.H, C.I_DENSE
    pg = rng.standard_normal((I, H)).astype(np.float32)
    pu = rng.standard_normal((I, H)).astype(np.float32)
    pd = rng.standard_normal((H, I)).astype(np.float32)

    n_slots = C.N_SLOTS
    cg = rng.standard_normal((n_slots, H)).astype(np.float32)
    cu = rng.standard_normal((n_slots, H)).astype(np.float32)
    cd = rng.standard_normal((H, n_slots)).astype(np.float32)

    slot_ids = rng.permutation(n_slots)[:I]
    assign = slot_ids.copy()

    def copy_all():
        cg[assign] = pg
        cu[assign] = pu
        cd[:, assign] = pd

    if family == "exact_copy":
        copy_all()
    elif family == "drifted_10" or family == "drifted_30":
        copy_all()
        frac = 0.10 if family == "drifted_10" else 0.30
        add_drift(rng, cg, assign, pg, frac)
        add_drift(rng, cu, assign, pu, frac)
        # down: drift the columns
        nrm_d = np.linalg.norm(pd, axis=0, keepdims=True)  # [1,I]
        scale_d = (frac * nrm_d / np.sqrt(H)).astype(np.float32)
        cd[:, assign] += rng.standard_normal((H, I)).astype(np.float32) * scale_d
    elif family == "split_repeat":
        copy_all()
        free = np.setdiff1d(np.arange(n_slots), assign)
        rng.shuffle(free)
        ptr = 0
        n_rep = I // 3
        rep_source = rng.choice(I, size=n_rep, replace=False)
        for j in rep_source:
            s2 = free[ptr]
            ptr += 1
            cg[s2] = pg[j]
            cu[s2] = pu[j]
            cd[:, s2] = pd[:, j]
        n_split = 256
        split_src = rng.choice(I, size=n_split, replace=False)
        for j in split_src:
            s1, s2 = free[ptr], free[ptr + 1]
            ptr += 2
            f = np.float32(np.sqrt(0.5))
            cg[s1] = pg[j] * f
            cu[s1] = pu[j] * f
            cd[:, s1] = pd[:, j] * f
            cg[s2] = pg[j] * f
            cu[s2] = pu[j] * f
            cd[:, s2] = pd[:, j] * f
    elif family == "split_energy":
        # half the neurons split into 2 slots (no intact copy), half copied
        copy_all()
        free = np.setdiff1d(np.arange(n_slots), assign)
        rng.shuffle(free)
        ptr = 0
        n_split = I // 2
        split_src = rng.choice(I, size=n_split, replace=False)
        f = np.float32(np.sqrt(0.5))
        for j in split_src:
            s1, s2 = free[ptr], free[ptr + 1]
            ptr += 2
            cg[s1] = pg[j] * f
            cu[s1] = pu[j] * f
            cd[:, s1] = pd[:, j] * f
            cg[s2] = pg[j] * f
            cu[s2] = pu[j] * f
            cd[:, s2] = pd[:, j] * f
            # erase the intact primary copy
            cg[assign[j]] = rng.standard_normal(H).astype(np.float32)
            cu[assign[j]] = rng.standard_normal(H).astype(np.float32)
            cd[:, assign[j]] = rng.standard_normal(H).astype(np.float32)
    elif family == "sparse_reuse":
        n_keep = I // 10
        keep = rng.choice(I, size=n_keep, replace=False)
        for j in keep:
            cg[assign[j]] = pg[j]
            cu[assign[j]] = pu[j]
            cd[:, assign[j]] = pd[:, j]
    elif family == "independent":
        pass
    else:
        raise ValueError(family)

    meta = {"family": family, "n_copied": int(I)}
    return (pg, pu, pd), (cg, cu, cd), meta, assign


def main() -> None:
    rng = np.random.default_rng(SEED)
    fixdir = HERE / "fixtures"
    fixdir.mkdir(exist_ok=True)
    # clear old fixtures of round 1
    for p in fixdir.glob("*.npy"):
        p.unlink()
    key = {}
    tags = [f"F{i}" for i in range(len(FAMILIES))]
    fams = list(FAMILIES)
    rng.shuffle(fams)
    for tag, fam in zip(tags, fams, strict=True):
        (pg, pu, pd), (cg, cu, cd), meta, assign = gen_family(rng, fam)
        np.save(fixdir / f"{tag}_parent_gate.npy", pg)
        np.save(fixdir / f"{tag}_parent_up.npy", pu)
        np.save(fixdir / f"{tag}_parent_down.npy", pd)
        np.save(fixdir / f"{tag}_child_gate.npy", cg)
        np.save(fixdir / f"{tag}_child_up.npy", cu)
        np.save(fixdir / f"{tag}_child_down.npy", cd)
        np.save(fixdir / f"{tag}_assign.npy", assign)
        meta["tag"] = tag
        key[tag] = meta
        print(f"generated {tag} ({fam})")
    (HERE / "pilot_key.json").write_text(json.dumps(key, indent=1))
    print("key written (blind until join)")


if __name__ == "__main__":
    main()
