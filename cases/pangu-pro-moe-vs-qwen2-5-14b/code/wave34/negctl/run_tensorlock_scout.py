#!/usr/bin/env python3
"""TensorLock negative-control pair: Qwen2.5-14B base vs Llama-4-Scout.

Runs the unmodified wave34 tensorlock.run_pair with the negctl raw-weight
adapter installed (Scout canonical name mapping). Label:
negative_control_scout.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import core  # noqa: E402
import tensorlock  # noqa: E402
from negctl_common import SCOUT_REPO, SCOUT_REV, install_raw_weight_adapter  # noqa: E402


def main() -> int:
    install_raw_weight_adapter()
    ref = core.Ckpt(core.REF, core.REF_REV)
    scout = core.Ckpt(SCOUT_REPO, SCOUT_REV)
    entry = tensorlock.run_pair(ref, scout, "negative_control_scout", run_qps=True)
    out = {
        "node": "wave34-negctl-tensorlock",
        "method": "tensorlock s_MSA + QPS + Eq.6 + Eq.7 (Bilge-ported); negative control",
        "comparability": "q/k/v/o weights only; Scout canonical model.layers.* names; Llama 4 has no attention bias tensors",
        "control": {
            "repo": SCOUT_REPO,
            "revision": SCOUT_REV,
            "class": "independent from-scratch Meta MoE; Llama 4 Community License (EU restrictions; weights licensed, not open)",
            "license_note": "non-reproducing statistics only; no weight redistribution",
        },
        "pairs": [entry],
    }
    p = core.write_report("tensorlock_negative_control_scout.json", out)
    print(f"[negctl] wrote {p}")
    print(
        f"[negctl] negative_control_scout: s_MSA={entry['s_msa']['score']:.4f} "
        f"gate={entry['gate']} S={entry['ft_direction']['S_a_to_b']:.6g} "
        f"a_dis={entry['ft_distance'].get('a_dis')} "
        f"qps={entry['qps'].get('qps') if isinstance(entry['qps'], dict) else entry['qps']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
