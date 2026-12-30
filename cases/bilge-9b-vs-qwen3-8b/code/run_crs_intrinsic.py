"""CRS + intrinsic-fingerprint corroboration runs on the Bilge critical pair.

Run: .venv/bin/python .scratch/bilge/run_crs_intrinsic.py
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "smokes"))

# CRS: smokes/crs/smoke.py has its own module layout
sys.path.insert(0, str(REPO / "smokes" / "crs"))
import smoke as crs_smoke  # noqa: E402

sys.path.insert(0, str(REPO / "smokes" / "intrinsic-fingerprint"))
import smoke as if_smoke  # noqa: E402

QWEN3_8B_BASE = "Qwen/Qwen3-8B-Base"
BILGE_9B = "BILGEM-AI/Bilge-9B-base"
ELEUTHER_FT = "EleutherAI/qwen3-8b-djinnsdf-dolci"

if __name__ == "__main__":
    out = {"smoke": "crs+intrinsic-bilge"}

    # --- CRS ---
    crs = {}
    for label, pair in [
        ("bilge_vs_qwen3_8b_base", (QWEN3_8B_BASE, BILGE_9B)),
        ("eleuther_ft_vs_qwen3_8b_base", (QWEN3_8B_BASE, ELEUTHER_FT)),
    ]:
        ref = crs_smoke.load_model_crs(pair[0], None)
        sus = crs_smoke.load_model_crs(pair[1], None)
        crs[label] = crs_smoke.compute_lineage(ref, sus)
        print(f"CRS {label}: {json.dumps(crs[label], default=float)[:400]}", file=sys.stderr)

    # --- intrinsic fingerprint (withdrawn 2507.03014 recipe) ---
    intr = {}
    for label, pair in [
        ("bilge_vs_qwen3_8b_base", (QWEN3_8B_BASE, BILGE_9B)),
        ("eleuther_ft_vs_qwen3_8b_base", (QWEN3_8B_BASE, ELEUTHER_FT)),
    ]:
        intr[label] = if_smoke.compare(pair[0], pair[1], None)
        print(f"IF {label}: {json.dumps(intr[label], default=float)[:300]}", file=sys.stderr)

    out["crs"] = crs
    out["intrinsic"] = intr
    print(json.dumps(out, indent=2, default=float))
