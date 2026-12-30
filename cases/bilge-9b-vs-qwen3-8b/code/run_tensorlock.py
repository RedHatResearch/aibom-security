"""TensorLock s_MSA gate on (Qwen3-8B-Base, Bilge-9B-base) + FT anchor pair.

Lifts the scoring core from smokes/tensorlock without editing repo fixtures.
Run: .venv/bin/python .scratch/bilge/run_tensorlock.py
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "smokes"))
sys.path.insert(0, str(REPO / "smokes" / "tensorlock"))

from config import DensePair  # noqa: E402
import smoke as tl_smoke  # noqa: E402

QWEN3_8B_BASE = "Qwen/Qwen3-8B-Base"
BILGE_9B = "BILGEM-AI/Bilge-9B-base"
ELEUTHER_FT = "EleutherAI/qwen3-8b-djinnsdf-dolci"  # same-lineage anchor

PAIRS = [
    DensePair(
        label="bilge_vs_qwen3_8b_base",
        parent=QWEN3_8B_BASE,
        child=BILGE_9B,
        relation="unrelated",
        note="same-architecture different-family test: claimed independent pretrain",
    ),
    DensePair(
        label="eleuther_ft_vs_qwen3_8b_base",
        parent=QWEN3_8B_BASE,
        child=ELEUTHER_FT,
        relation="ft",
        note="same-lineage anchor: community SFT of Qwen3-8B-Base",
    ),
]

if __name__ == "__main__":
    out = {"smoke": "tensorlock-bilge", "pairs": []}
    for pair in PAIRS:
        out["pairs"].append(tl_smoke.run_dense_pair(pair, None))
    print(json.dumps(out, indent=2, default=float))
