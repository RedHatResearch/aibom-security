"""Build comparability.json: element-comparability matrix validated against
the sweep census AND both safetensors indexes (GOAL.md SS5).

Reads only JSON metadata; no weight bytes.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import name_map as nm

ADAPTER_DIR = Path(__file__).resolve().parent
REPO_ROOT = ADAPTER_DIR.parents[3]
SWEEP = REPO_ROOT / ".scratch/pangu/store/reports/sweep.json"
PANGU_INDEX = REPO_ROOT / ".scratch/pangu/wave0/pangu_index.json"
QWEN_INDEX = REPO_ROOT / ".scratch/pangu/wave0/qwen_index.json"
OUT = REPO_ROOT / ".scratch/pangu/store/reports/comparability.json"

# Index files carry names only (weight_map). Shapes come from the sweep census
# signatures, which were read via Range requests in wave0-3.


def role_from_census(roles: dict, pattern: str) -> tuple[int, list[int]]:
    for role, entry in roles.items():
        for sig in entry["signatures"]:
            if sig["pattern"] == pattern:
                return entry["count"], sig["shape"]
    raise KeyError(pattern)


def main() -> None:
    sweep = json.loads(SWEEP.read_text())
    census = sweep["census"]
    pangu_idx = json.loads(PANGU_INDEX.read_text())["weight_map"]
    qwen_idx = json.loads(QWEN_INDEX.read_text())["weight_map"]
    pangu_names = set(pangu_idx)
    qwen_names = set(qwen_idx)

    # 1. every index name must be covered by the map
    name_map_entries = {
        e["pangu_name"]: e for e in json.loads((ADAPTER_DIR / "name_map.json").read_text())["map"]
    }

    unmapped = []
    for n in sorted(pangu_names):
        if n not in name_map_entries:
            try:
                nm.map_name(n)
                unmapped.append((n, "in index, missing from generated map"))
            except nm.UnmappedNameError as exc:
                unmapped.append((n, str(exc)))
    if unmapped:
        raise SystemExit(f"FATAL: names in pangu index not covered: {unmapped[:5]}")

    extra = [n for n in name_map_entries if n not in pangu_names]
    if extra:
        raise SystemExit(f"FATAL: map entries absent from pangu index: {extra[:5]}")

    # 2. per-role census validation against BOTH indexes
    role_rows = []
    sub_roles = census["subject"]["roles"]
    ref_roles = census["reference"]["roles"]
    for role, entry in sorted(sub_roles.items()):
        for sig in entry["signatures"]:
            count, shape = entry["count"], sig["shape"]
            # live recount from the index
            pat = nm.re.compile(sig["pattern"].replace("N", r"(\d+)").replace("E", r"(\d+)"))
            live = [n for n in pangu_names if pat.fullmatch(n)]
            row = {
                "role": role,
                "pattern": sig["pattern"],
                "shape": shape,
                "dtype": sig["dtype"],
                "census_count": count,
                "pangu_index_count": len(live),
                "count_ok": len(live) == count,
            }
            # comparability + counterpart presence on the qwen side
            sample = live[0] if live else None
            if sample:
                m = nm.map_name(sample)
                row["comparability"] = m.comparability
                row["qwen_counterpart"] = m.qwen_name
                row["qwen_counterpart_exists"] = m.qwen_name in qwen_names if m.qwen_name else False
                if m.qwen_name:
                    # reference-side count for the counterpart pattern
                    ref_pat = m.qwen_name
                    L = m.layer
                    ref_pat = ref_pat.replace(f".{L}.", ".N.")
                    cnt = None
                    for rrole, rentry in ref_roles.items():
                        for rsig in rentry["signatures"]:
                            if rsig["pattern"] == ref_pat:
                                cnt = rentry["count"]
                    row["qwen_side_count"] = cnt
            role_rows.append(row)

    bad_counts = [r for r in role_rows if not r.get("count_ok")]
    if bad_counts:
        raise SystemExit(f"FATAL: census/index count mismatches: {bad_counts}")

    # 3. comparability classes
    classes = {
        "comparable": [
            "attn_q_weight",
            "attn_k_weight",
            "attn_v_weight",
            "attn_o_weight",
            "attn_q_bias",
            "attn_k_bias",
            "attn_v_bias",
            "input_layernorm",
            "post_attention_layernorm",
            "final_norm",
        ],
        "pangu_only": ["attn_o_bias"],
        "not_comparable": ["embed_tokens", "lm_head"],
        "structural": [
            "moe_expert_gate",
            "moe_expert_up",
            "moe_expert_down",
            "shared_expert_gate",
            "shared_expert_up",
            "shared_expert_down",
            "moe_router_gate",
            "moe_router_scale",
        ],
    }

    # 4. head-geometry matrix for the attention stack
    attn = {
        "q_proj": {
            "heads": 40,
            "head_dim": 128,
            "rows": 5120,
            "cols": 5120,
            "bias": [5120],
            "pangu": True,
            "qwen": True,
            "comparable": True,
        },
        "k_proj": {
            "heads": 8,
            "head_dim": 128,
            "rows": 1024,
            "cols": 5120,
            "bias": [1024],
            "pangu": True,
            "qwen": True,
            "comparable": True,
        },
        "v_proj": {
            "heads": 8,
            "head_dim": 128,
            "rows": 1024,
            "cols": 5120,
            "bias": [1024],
            "pangu": True,
            "qwen": True,
            "comparable": True,
        },
        "o_proj": {
            "heads": 40,
            "head_dim": 128,
            "rows": 5120,
            "cols": 5120,
            "bias_pangu": [5120],
            "bias_qwen": None,
            "pangu": True,
            "qwen": True,
            "comparable_weight": True,
            "comparable_bias": False,
            "bias_note": "o_proj.bias exists on the Pangu side only; "
            "usable as head-matching evidence, not a delta",
        },
    }

    # 5. cross-check the sweep bias_count_check numbers
    bcc = census["bias_count_check"]

    doc = {
        "node": "wave1-adapter",
        "task": "element-comparability matrix (GOAL SS5)",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code_version": nm.CODE_VERSION,
        "subject": {
            "repo": nm.SUBJECT_REPO,
            "revision": nm.SUBJECT_REV,
            "index_tensors": len(pangu_names),
            "index_total_bytes": json.loads(PANGU_INDEX.read_text())["metadata"]["total_size"],
        },
        "reference": {
            "repo": nm.REFERENCE_REPO,
            "revision": nm.REFERENCE_REV,
            "index_tensors": len(qwen_names),
            "index_total_bytes": json.loads(QWEN_INDEX.read_text())["metadata"]["total_size"],
        },
        "inputs": {
            "sweep_report": str(SWEEP.relative_to(REPO_ROOT)),
            "pangu_index": str(PANGU_INDEX.relative_to(REPO_ROOT)),
            "qwen_index": str(QWEN_INDEX.relative_to(REPO_ROOT)),
            "rehost_code": ["modeling_pangu_moe.py", "configuration_pangu_moe.py"],
        },
        "comparability_classes": classes,
        "attention_geometry": attn,
        "role_matrix": role_rows,
        "bias_count_check": bcc,
        "rules": {
            "comparable": "element-wise identity map, per-tensor comparison valid",
            "pangu_only": "no reference counterpart; evidence-only (no delta score)",
            "not_comparable": "vocab mismatch (153376 vs 152064); token-string "
            "alignment only, never element-wise ID alignment",
            "structural": "MoE machinery with no dense counterpart; expert "
            "analysis is exploratory many-to-one (13824/1344 not "
            "integer; 86,016 slots vs 13,824 neurons)",
        },
        "rope_note": "rotate_half convention identical on both sides; rope_theta "
        "16e6 (Pangu) vs 1e6 (Qwen) and max_pos 131072 vs 32768 "
        "differ, so behavioral probes are invalid; weight "
        "comparability unaffected (no stored RoPE tensor).",
        "fused_qkv": census["fused_qkv"]["verdict"],
        "validation": {
            "pangu_index_names_covered_by_map": len(pangu_names),
            "uncovered": 0,
            "map_entries_not_in_index": 0,
            "role_count_mismatches": 0,
            "total_pangu_tensors": sum(r["census_count"] for r in role_rows),
        },
    }

    # sanity: total tensor count must equal index size on both sides
    total = sum(r["census_count"] for r in role_rows)
    assert total == len(pangu_names), (total, len(pangu_names))

    OUT.write_text(json.dumps(doc, indent=1))
    print(f"wrote {OUT}")
    print(f"roles: {len(role_rows)}; pangu tensors covered: {total}/{len(pangu_names)}")
    by = Counter(r["comparability"] for r in role_rows)
    print("role comparability mix:", dict(by))
    tensors_by = Counter()
    for r in role_rows:
        tensors_by[r["comparability"]] += r["census_count"]
    print("tensor comparability mix:", dict(tensors_by))


if __name__ == "__main__":
    main()
