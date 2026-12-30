"""Calibration triple for the witness-overlap signature on the Qwen3-8B family.

True-child control: parent=Qwen/Qwen3-8B-Base, child=Qwen/Qwen3-8B (instruct,
documented same-base child), witnesses = the same Qwen3-family witnesses used
in the Bilge run. Establishes what s_A/s_B/rho/eta look like for a TRUE
descendant on this exact tensor set (144 attention tensors), so the Bilge
run's numbers can be read against the right reference — never merged into
the Bilge verdict, calibration only.

Run: .venv/bin/python .scratch/bilge/run_witness_calibration.py
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_witness_overlap as wo  # noqa: E402

if __name__ == "__main__":
    wo.A = "Qwen/Qwen3-8B-Base"
    wo.B = "Qwen/Qwen3-8B"
    wo.WITNESSES = [
        ("EleutherAI/qwen3-8b-djinnsdf-dolci", "fresh"),
        ("SUSTech-NLP/UniRRM-8B", "fresh"),
        ("t-tech/T-lite-it-2.1", "fresh"),
    ]
    wo.main()
