#!/usr/bin/env python3
"""Wave-2 LNI probe: (a) LN/norm byte-identity over all 97 subject + 97
reference norm tensors (input_layernorm, post_attention_layernorm x 48 layers
+ final norm), gated against sweep.json; (b) token-STRING-aligned embedding
histograms (subject 153376x5120 vs reference 152064x5120).

Token alignment is on identical token strings, never token-ID: the
vocabularies are unrelated (SentencePiece vs BPE). Subject tokenizer.model is
fetched from the Hub if not yet on disk (sha256-pinned against the fetch plan)
so the probe is complete on the first subject shard alone.

Skips tensors whose bytes are not yet on disk; re-runnable for a final full
run once the subject download completes.

Output: .scratch/pangu/store/reports/lni.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

WAVE2 = Path(__file__).resolve().parent
sys.path.insert(0, str(WAVE2))
from probe_common import (  # noqa: E402
    NORM_ROLES,
    REFERENCE,
    SUBJECT,
    TensorStore,
    aligned_cosines,
    build_coverage,
    cos_summary,
    decode_f32,
    embed_stats,
    ensure_small_file,
    cosine_pair,
    load_json,
    load_sweep,
    log,
    pack_f32,
    pack_u32,
    probe_tensors,
    qwen_token_map,
    WAVE0_INDEX,
    report_header,
    sha256_gather_rows,
    spm_token_map,
)

OUT_PATH = Path(".scratch/pangu/store/reports/lni.json")
EMBED_NAME = "model.embed_tokens.weight"

SUBJECT_TOKENIZER_PIN = {
    # from .scratch/pangu/wave1/plan_subject_ranged_core.json
    "tokenizer.model": "6b16f1558c0cd4ae6ef1a2c605713be0a514f50e1ce2d2c878979ce988c148ec",
}


def norm_pair_cosines(sides, rows):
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
        cos = cosine_pair(
            decode_f32(sides["subject"].read(name, se["shard"])[0]),
            decode_f32(sides["reference"].read(name, re_["shard"])[0]),
        )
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
                "cosine": cos,
                "verdict": verdict,
                "subject_sha256": se["sha256"],
                "reference_sha256": re_["sha256"],
            }
        )
    return pairs


def embedding_probe(sides, sweep, report):
    """(b) token-string-aligned embedding histograms + cosine distribution."""
    out: dict = {"status": "ok"}
    pins = sweep["bias_norm_reads"]["per_tensor"]
    ref_dir = sides["reference"].dir

    def embed_shard(side: str) -> str:
        """embed_tokens is not in the sweep pins; resolve its shard from the
        Wave-0 census index weight_map (subject + reference)."""
        if EMBED_NAME in pins[side]:
            return pins[side][EMBED_NAME]["shard"]
        return load_json(WAVE0_INDEX[side])["weight_map"][EMBED_NAME]

    # ---- token-string maps (never token-ID) ----
    tok_path, how = ensure_small_file(
        SUBJECT[0], SUBJECT[1], "tokenizer.model", SUBJECT_TOKENIZER_PIN["tokenizer.model"]
    )
    s_map, n_pieces, s_dups = spm_token_map(tok_path)
    r_map, r_crosscheck = qwen_token_map(ref_dir)

    subject_cfg_rows = None
    try:
        cfg = load_json(sides["subject"].dir / "config.json")
        subject_cfg_rows = cfg.get("vocab_size")
    except FileNotFoundError:
        pass
    # vocab_size cross-check vs sweep census (config not yet on disk)
    sweep_vs = sweep["tokenizer"]["subject"]["config_vocab_size"]
    if subject_cfg_rows is not None and subject_cfg_rows != sweep_vs:
        raise RuntimeError(
            f"subject config vocab_size {subject_cfg_rows} != sweep census {sweep_vs}"
        )
    out["vocab_size_crosscheck"] = {
        "subject_spm_pieces": n_pieces,
        "subject_spm_duplicate_strings": s_dups,
        "subject_config_vocab_size": subject_cfg_rows if subject_cfg_rows is not None else sweep_vs,
        "subject_config_vocab_size_source": "config.json"
        if subject_cfg_rows is not None
        else "sweep.json census (config.json not yet on disk)",
        "subject_spm_pieces_equal_config_vocab_size": n_pieces == (subject_cfg_rows or sweep_vs),
        "reference_vocab_json_entries": r_crosscheck["vocab_json_entries"],
        "reference_crosscheck": r_crosscheck,
    }

    # ---- aligned token strings ----
    common = sorted(set(s_map) & set(r_map))
    s_ids = np.array([s_map[t] for t in common], dtype=np.int64)
    r_ids = np.array([r_map[t] for t in common], dtype=np.int64)
    out["alignment"] = {
        "subject_total_tokens": len(s_map),
        "reference_total_tokens": len(r_map),
        "intersection_tokens": len(common),
        "subject_only_tokens": len(s_map) - len(common),
        "reference_only_tokens": len(r_map) - len(common),
        "subject_intersection_fraction": len(common) / len(s_map),
        "reference_intersection_fraction": len(common) / len(r_map),
        "tokenizer_model_file": str(tok_path.relative_to(tok_path.parents[5])),
        "tokenizer_model_fetch": how,
    }

    # ---- per-side full-matrix stats + histograms (streamed) ----
    s_view, s_st = sides["subject"].read(EMBED_NAME, embed_shard("subject"))
    r_view, r_st = sides["reference"].read(EMBED_NAME, embed_shard("reference"))
    for side, view, st, _tmap, n_total in (
        ("subject", s_view, s_st, s_map, n_pieces),
        ("reference", r_view, r_st, r_map, r_crosscheck["vocab_json_entries"]),
    ):
        if st["status"] != "ok":
            out[side] = {
                "status": "unavailable",
                "reason": st.get("reason"),
                "shape": st.get("shape"),
            }
            continue
        rows_avail = st["shape"][0]
        if rows_avail < n_total:
            raise RuntimeError(f"{side} embed rows {rows_avail} < tokenizer entries {n_total}")
        st = dict(st)
        st["padding_rows_beyond_tokenizer"] = rows_avail - n_total
        log(f"--- embeddings {side}: streaming {rows_avail} x {st['shape'][1]} ---")
        stats = embed_stats(view, rows_avail)
        out[side] = {
            "status": "ok",
            "shape": st["shape"],
            "dtype": st["dtype"],
            "shard": st["shard"],
            "mode": st["mode"],
            "rows": rows_avail,
            "tokenizer_entries": n_total,
            "padding_rows_beyond_tokenizer": st["padding_rows_beyond_tokenizer"],
            "sha256_raw_bf16_full_matrix": stats["sha256_raw"],
            "per_dim_mean_std": {
                "mean": pack_f32(stats["mean"]),
                "std": pack_f32(stats["std"]),
            },
            "hist_bf16_exponent_sign_per_dim": {
                "bins_per_dim": 512,
                "bin_meaning": "bin = biased_exponent(bf16 bits 14..7) * 2 + sign(bit 15)",
                "counts_packed": pack_u32(stats["hist"]),
            },
            "global_stats": {
                "mean": float(stats["mean"].mean()),
                "std_of_means": float(stats["mean"].std()),
                "mean_of_stds": float(stats["std"].mean()),
            },
        }

    # ---- aligned-subset comparison ----
    if s_st["status"] != "ok" or r_st["status"] != "ok":
        out["aligned_subset"] = {
            "status": "skipped",
            "reason": "embedding matrix unavailable on at least one side",
        }
        return out

    log(f"--- aligned subset: {len(common)} token strings ---")
    cos = aligned_cosines(s_view, r_view, s_ids, r_ids)
    out["aligned_subset"] = {
        "status": "ok",
        "n_tokens": len(common),
        "subject_row_sha256_in_alignment_order": sha256_gather_rows(s_view, s_ids),
        "reference_row_sha256_in_alignment_order": sha256_gather_rows(r_view, r_ids),
        "cosine_summary": cos_summary(cos),
        "cosine_histogram_101_bins": pack_u32(
            np.histogram(cos[np.isfinite(cos)], bins=100, range=(-1, 1))[0].astype(np.uint32)
        ),
    }
    top = np.argsort(np.nan_to_num(cos, nan=-2.0))[::-1][:20]
    out["aligned_subset"]["top20_examples"] = [
        {
            "token": common[i],
            "subject_id": int(s_ids[i]),
            "reference_id": int(r_ids[i]),
            "cosine": float(cos[i]),
        }
        for i in top
    ]
    bot = np.argsort(np.nan_to_num(cos, nan=2.0))[:20]
    out["aligned_subset"]["bottom20_examples"] = [
        {
            "token": common[i],
            "subject_id": int(s_ids[i]),
            "reference_id": int(r_ids[i]),
            "cosine": float(cos[i]),
        }
        for i in bot
    ]
    return out


def main() -> int:
    sweep = load_sweep()
    sides = {
        "subject": TensorStore(*SUBJECT),
        "reference": TensorStore(*REFERENCE),
    }

    # ---- (a) norm byte-identity ----
    rows, gate, n_ok = probe_tensors(sweep, NORM_ROLES, sides)
    pairs = norm_pair_cosines(sides, rows)

    def count(v):
        return sum(1 for p in pairs if p.get("verdict") == v)

    norm_summary = {
        "expected_counts": {"subject": 97, "reference": 97},
        "subject_tensors_ok": n_ok["subject"],
        "reference_tensors_ok": n_ok["reference"],
        "subject_tensors_unavailable": sum(
            1 for e in rows["subject"].values() if e["status"] != "ok"
        ),
        "reference_tensors_unavailable": sum(
            1 for e in rows["reference"].values() if e["status"] != "ok"
        ),
        "name_matched_pairs_compared": sum(1 for p in pairs if p["status"] == "compared"),
        "pairs_skipped_unavailable": sum(1 for p in pairs if p["status"] == "skipped"),
        "exact_match": count("exact-match"),
        "near_match_cos_gt_0.99": count("near-match"),
        "different": count("different"),
        "sweep_gate": gate,
    }

    # ---- (b) embedding histograms, token-string aligned ----
    emb = embedding_probe(sides, sweep, None)

    report = report_header(
        "wave2-lni", "LN/norm byte-identity + token-aligned embedding histograms"
    )
    report.update(
        {
            "roles": list(NORM_ROLES),
            "norm": {
                "coverage": {
                    s: build_coverage(sides[s], rows[s]) for s in ("subject", "reference")
                },
                "per_tensor": rows,
                "per_pair_cosine": pairs,
                "summary": norm_summary,
            },
            "embeddings": emb,
            "notes": [
                "Token alignment is on identical token STRINGS, never token-ID (vocabularies are unrelated: SentencePiece vs BPE).",
                "Embedding rows are checked against tokenizer entry counts on each side; alignment order is sorted token string.",
                "hist_bf16_exponent_sign_per_dim is an exact 512-bin histogram per dimension over raw bf16 bits; packed base64+gzip uint32.",
            ],
        }
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2))
    log(f"wrote {OUT_PATH}")
    log(
        f"norm: subject {n_ok['subject']}/97 ok, reference {n_ok['reference']}/97 ok; "
        f"pairs compared {norm_summary['name_matched_pairs_compared']}, skipped {norm_summary['pairs_skipped_unavailable']}; "
        f"gate: {gate['tensors_compared']} compared, {gate['hash_mismatches']} hash mismatches"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
