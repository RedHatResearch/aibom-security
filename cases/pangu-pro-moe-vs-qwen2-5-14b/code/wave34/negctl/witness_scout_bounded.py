#!/usr/bin/env python3
"""Memory-bounded witness orientation for the Scout negative control.

The frozen witness.PairCache caches every raw fp64 tensor for every pair;
at 5120-hidden scale that exceeds the analysis machine's RAM when the
concurrent expert fetch is resident (the unbounded run was OOM-killed after
~11 min). This negctl adapter keeps the scoring algebra EXACTLY identical
(same fp64 values, same order of operations) and only bounds the raw-tensor
cache with a small LRU. The per-name loop touches parent, child, and one
witness tensor, so an LRU of 6 covers the working set; across witnesses the
parent/child tensors are re-read from the memmap-backed blob store (cheap,
sequential, no numeric change).

No frozen wave34 file is modified: the patch is installed at runtime on the
negctl process only.
"""

from __future__ import annotations

import sys
import time
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import core  # noqa: E402
import witness  # noqa: E402
from negctl_common import SCOUT_REPO, SCOUT_REV, install_raw_weight_adapter  # noqa: E402

CACHE_ENTRIES = 6


class BoundedPairCache(witness.PairCache):
    """Same PairCache, but raw fp64 tensors are LRU-bounded."""

    def __init__(self) -> None:
        super().__init__()
        self._lru: OrderedDict[tuple[str, str], object] = OrderedDict()

    def _tensor64(self, ckpt: core.Ckpt, name: str):
        key = (ckpt.key, name)
        if key in self._lru:
            self._lru.move_to_end(key)
            return self._lru[key]
        w32 = core.read_attention_weight(ckpt, name)
        arr = w32.astype("float64")
        self._lru[key] = arr
        self._lru.move_to_end(key)
        while len(self._lru) > CACHE_ENTRIES:
            self._lru.popitem(last=False)
        return arr

    def evict_tensors(self) -> None:
        self._tensors.clear()
        self._lru.clear()


def main() -> int:
    install_raw_weight_adapter()
    # install the bounded cache for this process only
    witness.PairCache = BoundedPairCache

    t0 = time.perf_counter()
    parent = core.Ckpt(core.REF, core.REF_REV)
    scout = core.Ckpt(SCOUT_REPO, SCOUT_REV)
    witnesses = witness.available_witnesses()
    names = witness.common_names(parent, [scout, *[w for w, _ in witnesses]])
    print(f"[negctl-witness-bounded] witnesses={len(witnesses)} tensors={len(names)}", flush=True)
    res = witness.score_triple(parent, scout, witnesses, names)
    out = {
        "node": "wave34-negctl-witness-orientation",
        "triple": "negative control orientation: Qwen2.5-14B (base) -> Llama-4-Scout",
        "parent": {"repo": parent.repo, "revision": parent.revision},
        "child": {"repo": scout.repo, "revision": scout.revision},
        "tensor_count": len(names),
        "k": witness.K,
        "evidence_class": "calibration-anchor (negative control)",
        "memory_adaptation": "LRU-bounded raw fp64 tensor cache (6 entries); scoring algebra and fp64 values identical to the frozen PairCache; unbounded run was OOM-killed under concurrent expert fetch",
        **res,
        "compute_seconds": round(time.perf_counter() - t0, 1),
    }
    p = core.write_report("witness_orientation_negative_control_scout.json", out)
    print(f"[negctl-witness-bounded] wrote {p}")
    print(f"[negctl-witness-bounded] pooled: {out['pooled']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
