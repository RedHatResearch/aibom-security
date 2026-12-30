#!/usr/bin/env python3
"""Anchor-relative threshold machinery for the Pangu tensorlock gate.

GOAL §6: "the s_MSA threshold is this anchor's value minus a pre-registered
margin, not an absolute 0.99". This module defines that margin as a
PRE-REGISTERED CONSTANT, recorded here before any subject number is
computed, plus the bootstrap-CI machinery every scalar carries.

Margin derivation (reasoning, frozen pre-run):

- The Bilge-observed bands at 8B (same architecture class, same statistic,
  .scratch/bilge/results/tensorlock_anchor.json + STATUS.md):
    * independent band (Bilge-9B vs Qwen3-8B-Base): s_MSA = 0.310
    * FT band (community SFT of the same base):     s_MSA = 0.981
  The raw gap is 0.981 − 0.310 = 0.671.

- tau is ANCHOR-RELATIVE: tau = s_MSA(anchor pair) − MARGIN. The margin
  must sit comfortably below the anchor (so a true FT of Qwen2.5-14B still
  passes: the Bilge FT anchor cleared 0.98 by 0.38) yet far above the
  independent band (so an independent same-arch pretrain fails by a wide
  margin: 0.310 sits 0.671 below the FT anchor).

- Proposal: MARGIN = HALF the observed band gap, i.e.
      MARGIN = (0.981 − 0.310) / 2 ≈ 0.335,
  rounded DOWN to 0.33 (conservative: pushes tau UP toward the anchor,
  making the gate HARDER to pass, never easier).

- Sanity at both ends (arithmetic only, no subject data):
    * If the Pangu-case anchor behaves like the 8B anchor
      (s_MSA ≈ 0.98), tau ≈ 0.65 — comfortably above the independent
      band 0.310 and comfortably below the FT band 0.98.
    * Even if the Pangu anchor lands lower (say 0.9), tau ≈ 0.57 still
      clears the independent band by 0.26 while leaving the FT band
      0.33 of headroom below the anchor.
    * The paper's absolute tau_conn = 0.6 (TL.TAU_CONN) is retained as a
      secondary, non-decision context number; the gate decision uses the
      anchor-relative tau only.

- Registration: this constant is committed to the repo BEFORE the
  subject's s_MSA is computed. The subject number is produced by
  tensorlock.py, which does not read this file's margin for scoring;
  threshold.py only consumes finished reports.

Bootstrap: 95% percentile CIs, B=1000, seed 20251229 (GOAL §6: B>=1000,
seeded), via core.bootstrap_ci. Every scalar the verdict cites gets
{"point", "lo", "hi", "n", "B", "seed"}.

Usage:
  .venv/bin/python .scratch/pangu/wave34/threshold.py            # summarize
  .venv/bin/python .scratch/pangu/wave34/threshold.py apply <report.json> ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import core  # noqa: E402
from core import TL  # noqa: E402

# ---------------------------------------------------------------------------
# PRE-REGISTERED constants (frozen 2026-12-29, before any subject number)
# ---------------------------------------------------------------------------

BILGE_INDEPENDENT_S_MSA = 0.310  # Bilge-9B vs Qwen3-8B-Base (banked, 8B)
BILGE_FT_S_MSA = 0.9807378807378809  # EleutherFT vs Qwen3-8B-Base (banked, 8B)

# MARGIN = floor(half the band gap, 2 decimals) — see derivation above.
S_MSA_MARGIN = 0.33

# Absolute paper threshold, context only (never the decision threshold).
PAPER_TAU_CONN = TL.TAU_CONN

BOOTSTRAP_B = core.BOOTSTRAP_B  # 1000
BOOTSTRAP_SEED = core.BOOTSTRAP_SEED  # 20251229


def tau_for_anchor(anchor_s_msa: float, margin: float = S_MSA_MARGIN) -> float:
    """Anchor-relative gate threshold: tau = s_MSA(anchor) − margin."""
    return float(anchor_s_msa) - margin


def registration_record() -> dict:
    """The frozen pre-registration block, emitted into every report."""
    return {
        "registered_utc": "2026-12-29",
        "registered_before_subject_scoring": True,
        "s_msa_margin": S_MSA_MARGIN,
        "margin_derivation": {
            "bilge_independent_band_8b": BILGE_INDEPENDENT_S_MSA,
            "bilge_ft_band_8b": BILGE_FT_S_MSA,
            "band_gap": BILGE_FT_S_MSA - BILGE_INDEPENDENT_S_MSA,
            "rule": "margin = half the FT-band vs independent-band gap, rounded down",
            "computed": (BILGE_FT_S_MSA - BILGE_INDEPENDENT_S_MSA) / 2.0,
            "rounded_down_to": S_MSA_MARGIN,
            "sources": [
                ".scratch/bilge/results/STATUS.md",
                ".scratch/bilge/results/tensorlock_anchor.json",
            ],
        },
        "bootstrap": {"B": BOOTSTRAP_B, "seed": BOOTSTRAP_SEED, "level": 0.95},
        "paper_absolute_tau_context_only": PAPER_TAU_CONN,
    }


# ---------------------------------------------------------------------------
# Report consumption
# ---------------------------------------------------------------------------


def anchor_s_msa(report_path: Path) -> float | None:
    """s_MSA.score of the FIRST pair in a tensorlock report (the anchor pair
    when the report is the anchor's)."""
    d = json.loads(Path(report_path).read_text())
    pairs = d.get("pairs") or []
    if not pairs:
        return None
    s = pairs[0].get("s_msa") or {}
    return s.get("score")


def apply_threshold(anchor_report: Path, subject_report: Path) -> dict:
    """tau from the anchor report; gate the subject report's pairs against it.
    Emits the registration record + per-pair gate verdicts + CIs."""
    anchor_val = anchor_s_msa(anchor_report)
    if anchor_val is None:
        raise SystemExit(f"no s_MSA score found in anchor report {anchor_report}")
    tau = tau_for_anchor(anchor_val)

    sub = json.loads(Path(subject_report).read_text())
    pairs_out = []
    for pair in sub.get("pairs", []):
        score = (pair.get("s_msa") or {}).get("score")
        per_role = (pair.get("s_msa") or {}).get("per_role") or {}
        pairs_out.append(
            {
                "label": pair.get("label"),
                "s_msa": score,
                "anchor_s_msa": anchor_val,
                "tau": tau,
                "margin": S_MSA_MARGIN,
                "gate": (None if score is None else ("pass" if score >= tau else "fail")),
                "ci_s_msa_per_role": core.bootstrap_ci(list(per_role.values()))
                if per_role
                else None,
            }
        )
    return {
        "node": "wave34-threshold",
        "registration": registration_record(),
        "anchor_report": str(anchor_report),
        "subject_report": str(subject_report),
        "pairs": pairs_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Anchor-relative s_MSA threshold")
    ap.add_argument("apply_args", nargs="*", help="apply <anchor.json> <subject.json>")
    ap.add_argument("--print-registration", action="store_true")
    args = ap.parse_args()

    if args.print_registration or not args.apply_args:
        print(json.dumps(registration_record(), indent=2))
        return
    if len(args.apply_args) != 3 or args.apply_args[0] != "apply":
        ap.error("usage: threshold.py apply <anchor_report.json> <subject_report.json>")
    out = apply_threshold(Path(args.apply_args[1]), Path(args.apply_args[2]))
    name = "threshold_subject.json"
    p = core.write_report(name, out)
    print(f"[threshold] wrote {p}")
    for pair in out["pairs"]:
        print(
            f"[threshold] {pair['label']}: s_MSA={pair['s_msa']} "
            f"tau={pair['tau']:.4f} (anchor {pair['anchor_s_msa']:.4f} − "
            f"{pair['margin']}) gate={pair['gate']}"
        )


if __name__ == "__main__":
    main()
