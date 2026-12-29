#!/usr/bin/env python3
"""Wave-2 bias probe: full byte-identity over ALL attention bias tensors
(subject 192 = q/k/v/o x 48 layers; reference 144 = q/k/v x 48).

Extends the Wave-0 sweep hash table with (a) fp32 stats, (b) cosine per
name-matched pair, (c) the 48 Pangu-only o_proj.bias tensors with stats, and
(d) per-window sha256 verification of completed ranged shards against their
.windows.json sidecars. Every hash is cross-checked against sweep.json as a
consistency gate (mismatch count must be 0).

Skips tensors whose bytes are not yet on disk (subject download in progress);
re-runnable, for a final full run once the download completes.

Output: .scratch/pangu/store/reports/bias.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

WAVE2 = Path(__file__).resolve().parent
sys.path.insert(0, str(WAVE2))
from probe_common import (  # noqa: E402
    BIAS_ROLES,
    REFERENCE,
    SUBJECT,
    TensorStore,
    build_coverage,
    cosine_pair,
    decode_f32,
    load_sweep,
    ledger_verify,
    log,
    probe_tensors,
    report_header,
    verify_ranged_windows,
)

OUT_PATH = Path(".scratch/pangu/store/reports/bias.json")


def main() -> int:
    sweep = load_sweep()
    sides = {
        "subject": TensorStore(*SUBJECT),
        "reference": TensorStore(*REFERENCE),
    }

    rows, gate, n_ok = probe_tensors(sweep, BIAS_ROLES, sides)

    # ---------- (a)+(c): per-tensor rows and Pangu-only o_proj.bias ----------
    # rows already carry role/shard/dtype/shape/hashes/stats per tensor.

    # ---------- (b): cosine per name-matched pair ----------
    pairs = []
    s_rows, r_rows = rows["subject"], rows["reference"]
    for name in sorted(set(s_rows) & set(r_rows)):
        se, re_ = s_rows[name], r_rows[name]
        if se["status"] != "ok" or re_["status"] != "ok":
            pairs.append(
                {
                    "name": name,
                    "role": se["role"],
                    "status": "skipped",
                    "reason": se.get("reason") or re_.get("reason"),
                }
            )
            continue
        view_s = sides["subject"].read(name, se["shard"])[0]
        view_r = sides["reference"].read(name, re_["shard"])[0]
        cos = cosine_pair(decode_f32(view_s), decode_f32(view_r))
        exact = se["sha256"] == re_["sha256"]
        verdict = (
            "exact-match"
            if exact
            else ("near-match" if cos is not None and cos > 0.99 else "different")
        )
        pairs.append(
            {
                "name": name,
                "role": se["role"],
                "status": "compared",
                "exact_byte_match": exact,
                "sha256_equal": exact,
                "cosine": cos,
                "verdict": verdict,
                "subject_sha256": se["sha256"],
                "reference_sha256": re_["sha256"],
            }
        )
        del view_s, view_r

    # Pangu-only o_proj.bias class (no same-named reference tensor)
    o_only = [
        {
            k: e[k]
            for k in (
                "role",
                "shard",
                "mode",
                "dtype",
                "shape",
                "nbytes",
                "status",
                "sha256",
                "sha256_f32bytes",
                "stats",
                "sweep_gate_pass",
                "reason",
            )
            if k in e
        }
        for name, e in sorted(s_rows.items())
        if e["role"] == "attn_o_bias"
    ]

    # ---------- (d): ranged-shard window verification vs sidecars ----------
    window_verify = {s: verify_ranged_windows(sides[s]) for s in ("subject", "reference")}
    ledger = ledger_verify()
    ledger_recs = {
        s: {
            f"{k[1]}": v
            for k, v in ledger.items()
            if k[0] == (SUBJECT if s == "subject" else REFERENCE)[0]
        }
        for s in ("subject", "reference")
    }

    # ---------- summary ----------
    def count(verdict):
        return sum(1 for p in pairs if p.get("verdict") == verdict)

    n_expected = {"subject": 192, "reference": 144}
    summary = {
        "expected_counts": {
            "subject_attention_biases": n_expected["subject"],
            "reference_attention_biases": n_expected["reference"],
        },
        "subject_tensors_ok": n_ok["subject"],
        "reference_tensors_ok": n_ok["reference"],
        "subject_tensors_unavailable": sum(1 for e in s_rows.values() if e["status"] != "ok"),
        "reference_tensors_unavailable": sum(1 for e in r_rows.values() if e["status"] != "ok"),
        "name_matched_pairs_compared": sum(1 for p in pairs if p["status"] == "compared"),
        "pairs_skipped_unavailable": sum(1 for p in pairs if p["status"] == "skipped"),
        "exact_match": count("exact-match"),
        "near_match_cos_gt_0.99": count("near-match"),
        "different": count("different"),
        "pangu_only_o_proj_bias": len(o_only),
        "sweep_gate": gate,
        "note": "0 exact matches here does NOT reject derivation: per-channel bias cosines are tiny "
        "under continued training (Pangu q-bias std 0.004 vs Qwen 0.74; sweep stats). Cross-check "
        "against the calibration anchors before weighing.",
    }

    report = report_header(
        "wave2-bias", "attention bias byte-identity + cosine (subject vs reference)"
    )
    report.update(
        {
            "roles": list(BIAS_ROLES),
            "coverage": {s: build_coverage(sides[s], rows[s]) for s in ("subject", "reference")},
            "ledger_records": ledger_recs,
            "ranged_window_verification": window_verify,
            "per_tensor": rows,
            "per_pair_cosine": pairs,
            "pangu_only_o_bias": o_only,
            "summary": summary,
        }
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2))
    log(f"wrote {OUT_PATH}")
    log(
        f"summary: subject {n_ok['subject']}/192 ok, reference {n_ok['reference']}/144 ok; "
        f"pairs compared {summary['name_matched_pairs_compared']}, skipped {summary['pairs_skipped_unavailable']}; "
        f"gate: {gate['tensors_compared']} compared, {gate['hash_mismatches']} hash mismatches"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
