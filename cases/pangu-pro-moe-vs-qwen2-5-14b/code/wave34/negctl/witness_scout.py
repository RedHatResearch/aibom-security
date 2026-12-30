#!/usr/bin/env python3
"""Witness orientation with the Scout negative control as subject.

Same frozen witness pool, same Qwen2.5-14B base parent, identical
score_triple algebra. Scout is the child. Expected: Scout falls OUTSIDE the
Qwen-family cluster (no coherent orientation), unlike a true child.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import core  # noqa: E402
import witness  # noqa: E402
from negctl_common import SCOUT_REPO, SCOUT_REV, install_raw_weight_adapter  # noqa: E402


def main() -> int:
    install_raw_weight_adapter()
    t0 = time.perf_counter()
    parent = core.Ckpt(core.REF, core.REF_REV)
    scout = core.Ckpt(SCOUT_REPO, SCOUT_REV)
    witnesses = witness.available_witnesses()
    if len(witnesses) < 2:
        out = {
            "node": "wave34-negctl-witness-orientation",
            "gate": {"status": "abstain", "reason": f"only {len(witnesses)} witnesses"},
        }
        core.write_report("witness_orientation_negative_control_scout.json", out)
        print("[negctl-witness] abstain", out["gate"])
        return 0
    names = witness.common_names(parent, [scout, *[w for w, _ in witnesses]])
    res = witness.score_triple(parent, scout, witnesses, names)
    out = {
        "node": "wave34-negctl-witness-orientation",
        "triple": "negative control orientation: Qwen2.5-14B (base) -> Llama-4-Scout",
        "parent": {"repo": parent.repo, "revision": parent.revision},
        "child": {"repo": scout.repo, "revision": scout.revision},
        "tensor_count": len(names),
        "k": witness.K,
        "evidence_class": "calibration-anchor (negative control)",
        **res,
        "compute_seconds": round(time.perf_counter() - t0, 1),
    }
    p = core.write_report("witness_orientation_negative_control_scout.json", out)
    print(f"[negctl-witness] wrote {p}")
    print(f"[negctl-witness] pooled: {out['pooled']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
