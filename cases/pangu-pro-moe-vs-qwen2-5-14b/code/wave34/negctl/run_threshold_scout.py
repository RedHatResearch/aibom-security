#!/usr/bin/env python3
"""Apply the frozen anchor-relative threshold to the Scout negative control.

Uses the unmodified wave34 threshold.apply_threshold (anchor = the official
FT anchor report; subject = the Scout negative-control report) but writes a
negctl-specific report so the Pangu threshold_subject.json is untouched.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import core  # noqa: E402
import threshold  # noqa: E402


def main() -> int:
    anchor = core.REPORT_ROOT / "tensorlock_ft_anchor.json"
    subject = core.REPORT_ROOT / "tensorlock_negative_control_scout.json"
    out = threshold.apply_threshold(anchor, subject)
    out["node"] = "wave34-negctl-threshold"
    out["role"] = "negative control (calibration-anchor class)"
    p = core.REPORT_ROOT / "threshold_negative_control_scout.json"
    p.write_text(__import__("json").dumps(out, indent=1))
    print(f"[negctl-threshold] wrote {p}")
    for pair in out["pairs"]:
        print(
            f"[negctl-threshold] {pair['label']}: s_MSA={pair['s_msa']} "
            f"tau={pair['tau']:.4f} gate={pair['gate']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
