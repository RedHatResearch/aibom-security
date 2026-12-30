#!/usr/bin/env python3
"""wave0-3 NODE sweep: arch census + bias/norm Range-GET reads for the
Pangu Pro MoE vs Qwen2.5-14B weight-lineage campaign.

Zero full-weight downloads: only safetensors headers + tiny bias/norm tensor
bytes are fetched via HTTP Range-GET. Never executes model repo code.
"""

import hashlib
import json
import os
import re
import struct
import sys
import time
from collections import defaultdict

import numpy as np
import requests

SUBJECT_REPO = "IntervitensInc/pangu-pro-moe-model"
SUBJECT_REV = "de0cda650ed01675fbe689f9a525b6a8767981d5"
REFERENCE_REPO = "Qwen/Qwen2.5-14B"
REFERENCE_REV = "97e1e76335b7017d8f67c08a19d103c0504298c9"  # resolved via Hub API

OUT_PATH = ".scratch/pangu/store/reports/sweep.json"

session = requests.Session()
session.headers["User-Agent"] = "pangu-lineage-sweep/0.1"
BYTES_TRANSFERRED = 0
N_REQUESTS = 0


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve_url(repo, rev, fname):
    return f"https://huggingface.co/{repo}/resolve/{rev}/{fname}"


def http_get(url, start=None, end=None, timeout=120):
    """GET full or a byte range; counts transferred bytes."""
    global BYTES_TRANSFERRED, N_REQUESTS
    headers = {}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end if end is not None else ''}"
    r = session.get(url, headers=headers, timeout=timeout)
    r.raise_for_status()
    if r.status_code == 206 or start is not None:
        BYTES_TRANSFERRED += len(r.content)
    else:
        BYTES_TRANSFERRED += len(r.content)
    N_REQUESTS += 1
    return r.content


def get_json(repo, rev, fname):
    return json.loads(http_get(resolve_url(repo, rev, fname)))


def shard_headers(repo, rev, shards):
    """Parse safetensors headers for each shard: {shard: {tensor: {dtype, shape, start, end}}}."""
    out = {}
    for shard in sorted(shards):
        url = resolve_url(repo, rev, shard)
        raw8 = http_get(url, 0, 7)
        (hlen,) = struct.unpack("<Q", raw8)
        hdr_raw = http_get(url, 8, 8 + hlen - 1)
        hdr = json.loads(hdr_raw)
        meta = hdr.pop("__metadata__", None)
        tensors = {}
        for name, spec in hdr.items():
            s, e = spec["data_offsets"]
            tensors[name] = {
                "dtype": spec["dtype"],
                "shape": spec["shape"],
                "start": s + 8 + hlen,
                "end": e + 8 + hlen,
            }
        out[shard] = {"tensors": tensors, "metadata": meta}
        log(
            f"  {shard}: {len(tensors)} tensors, header {hlen} bytes"
            + (f" meta={meta}" if meta else "")
        )
    return out


# ---------- census classification ----------

ROLE_PATTERNS = [
    ("attn_q_weight", r"\.self_attn\.q_proj\.weight$"),
    ("attn_k_weight", r"\.self_attn\.k_proj\.weight$"),
    ("attn_v_weight", r"\.self_attn\.v_proj\.weight$"),
    ("attn_o_weight", r"\.self_attn\.o_proj\.weight$"),
    ("attn_q_bias", r"\.self_attn\.q_proj\.bias$"),
    ("attn_k_bias", r"\.self_attn\.k_proj\.bias$"),
    ("attn_v_bias", r"\.self_attn\.v_proj\.bias$"),
    ("attn_o_bias", r"\.self_attn\.o_proj\.bias$"),
    ("attn_fused_qkv", r"(qkv|query_key_value|in_proj|c_attn)"),
    ("input_layernorm", r"\.input_layernorm\.weight$"),
    ("post_attention_layernorm", r"\.post_attention_layernorm\.weight$"),
    ("final_norm", r"^model\.norm\.weight$"),
    ("embed_tokens", r"^model\.embed_tokens\.weight$"),
    ("lm_head", r"^lm_head\.weight$"),
    ("moe_router_gate", r"\.mlp\.gate\.weight$"),
    ("moe_router_scale", r"\.mlp\.router_scale$"),
    ("moe_expert_gate", r"\.mlp\.experts\.\d+\.gate_proj\.weight$"),
    ("moe_expert_up", r"\.mlp\.experts\.\d+\.up_proj\.weight$"),
    ("moe_expert_down", r"\.mlp\.experts\.\d+\.down_proj\.weight$"),
    ("shared_expert_gate", r"\.mlp\.shared_expert\.gate_proj\.weight$"),
    ("shared_expert_up", r"\.mlp\.shared_expert\.up_proj\.weight$"),
    ("shared_expert_down", r"\.mlp\.shared_expert\.down_proj\.weight$"),
    ("dense_mlp_gate", r"\.mlp\.gate_proj\.weight$"),
    ("dense_mlp_up", r"\.mlp\.up_proj\.weight$"),
    ("dense_mlp_down", r"\.mlp\.down_proj\.weight$"),
]


def classify(name):
    roles = []
    for role, pat in ROLE_PATTERNS:
        if re.search(pat, name):
            roles.append(role)
    return roles


def abstract_pattern(name):
    p = re.sub(r"layers\.\d+", "layers.N", name)
    p = re.sub(r"experts\.\d+", "experts.E", p)
    return p


def census(index, headers_by_shard):
    tensors = {}
    for shard, info in headers_by_shard.items():
        for name, spec in info["tensors"].items():
            tensors[name] = dict(spec, shard=shard)
    assert set(tensors) == set(index["weight_map"]), "index/header tensor-set mismatch"

    by_role = defaultdict(list)
    for name in tensors:
        for role in classify(name):
            by_role[role].append(name)

    role_summary = {}
    for role, names in sorted(by_role.items()):
        sigs = sorted(
            {(abstract_pattern(n), tuple(tensors[n]["shape"]), tensors[n]["dtype"]) for n in names}
        )
        role_summary[role] = {
            "count": len(names),
            "signatures": [{"pattern": p, "shape": list(s), "dtype": d} for p, s, d in sigs],
            "example": sorted(names)[0],
        }
    return tensors, role_summary


# ---------- tensor byte reads ----------


def read_tensor_bytes(repo, rev, shard, tinfo):
    url = resolve_url(repo, rev, shard)
    return http_get(url, tinfo["start"], tinfo["end"] - 1)


def to_f32(raw, dtype):
    if dtype in ("F32", "FLOAT"):
        return np.frombuffer(raw, dtype="<f4").astype(np.float32)
    if dtype in ("F16", "FLOAT16"):
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if dtype in ("BF16", "BFLOAT16"):
        u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        return (
            (u16 << 16).view(np.float32)
            if False
            else (u16 << 16).astype(np.uint32).view(np.float32)
        )
    if dtype in ("F64", "DOUBLE"):
        return np.frombuffer(raw, dtype="<f8").astype(np.float32)
    raise ValueError(f"unhandled dtype {dtype}")


def fp_stats(arr):
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": int(arr.size),
    }


# ---------- sentencepiece minimal proto parse (tokenizer.model) ----------
# Model proto: field 1 = repeated Piece {1: piece str, 2: score float, 3: type}.
def parse_spm_pieces(raw):
    """Minimal protobuf parse of sentencepiece.ModelProto: field 1 = repeated
    SentencePiece {1: piece=string, 2: score=fixed32, 3: type=enum}."""

    def varint(buf, p):
        shift = 0
        val = 0
        while True:
            b = buf[p]
            p += 1
            val |= (b & 0x7F) << shift
            if not (b & 0x80):
                return val, p
            shift += 7

    pos = 0
    n = len(raw)
    pieces = []
    while pos < n:
        tag, pos = varint(raw, pos)
        field, wire = tag >> 3, tag & 7
        if wire == 2:
            ln, pos = varint(raw, pos)
            payload = raw[pos : pos + ln]
            pos += ln
            if field == 1:  # pieces entry
                p = 0
                piece = {"piece": None, "score": None, "type": None}
                while p < len(payload):
                    t2, p = varint(payload, p)
                    f2, w2 = t2 >> 3, t2 & 7
                    if w2 == 2:
                        l2, p = varint(payload, p)
                        if f2 == 1:
                            piece["piece"] = payload[p : p + l2].decode("utf-8", "replace")
                        p += l2
                    elif w2 == 5 and f2 == 2:  # fixed32 float score
                        piece["score"] = struct.unpack("<f", payload[p : p + 4])[0]
                        p += 4
                    elif w2 == 0 and f2 == 3:  # varint type enum
                        piece["type"], p = varint(payload, p)
                    else:
                        raise ValueError(f"unexpected piece subfield {f2}/{w2}")
                pieces.append(piece)
        elif wire == 0:
            _, pos = varint(raw, pos)
        elif wire == 5:
            pos += 4
        elif wire == 1:
            pos += 8
        else:
            raise ValueError(f"unexpected wire {wire} field {field}")
    return pieces


def main():
    t0 = time.time()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    report = {
        "node": "wave0-3",
        "task": "arch sweep + bias/norm range reads",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inputs": {
            "subject": {"repo": SUBJECT_REPO, "revision": SUBJECT_REV},
            "reference": {"repo": REFERENCE_REPO, "revision": REFERENCE_REV},
        },
        "tool_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "requests": requests.__version__,
        },
        "script_path": ".scratch/pangu/wave0/sweep.py",
        "network": {},
        "census": {},
        "bias_norm_reads": {},
        "byte_identity": [],
        "tokenizer": {},
    }

    sides = {}
    for side, (repo, rev) in {
        "subject": (SUBJECT_REPO, SUBJECT_REV),
        "reference": (REFERENCE_REPO, REFERENCE_REV),
    }.items():
        log(f"=== {side}: {repo}@{rev[:12]} ===")
        index = get_json(repo, rev, "model.safetensors.index.json")
        shards = sorted(set(index["weight_map"].values()))
        headers = shard_headers(repo, rev, shards)
        tensors, roles = census(index, headers)
        sides[side] = {
            "repo": repo,
            "rev": rev,
            "index": index,
            "shards": shards,
            "headers": headers,
            "tensors": tensors,
            "roles": roles,
        }
        report["census"][side] = {
            "n_shards": len(shards),
            "n_tensors": len(tensors),
            "total_size_bytes_declared": index.get("metadata", {}).get("total_size"),
            "roles": roles,
        }

    s, r = sides["subject"], sides["reference"]

    # fused-QKV flag: any tensor matching qkv-ish patterns?
    fused_hits_s = [
        n for n in s["tensors"] if re.search(r"(qkv|query_key_value|in_proj|c_attn)", n)
    ]
    fused_hits_r = [
        n for n in r["tensors"] if re.search(r"(qkv|query_key_value|in_proj|c_attn)", n)
    ]
    report["census"]["fused_qkv"] = {
        "subject_fused_qkv_tensors": fused_hits_s,
        "reference_fused_qkv_tensors": fused_hits_r,
        "verdict": (
            "subject uses separate q/k/v/o projections (no fused QKV)"
            if not fused_hits_s
            else "subject has fused QKV tensors"
        ),
    }

    # headline count checks
    def cnt(side, role):
        return side["roles"].get(role, {}).get("count", 0)

    report["census"]["bias_count_check"] = {
        "subject_attention_biases": {
            "q": cnt(s, "attn_q_bias"),
            "k": cnt(s, "attn_k_bias"),
            "v": cnt(s, "attn_v_bias"),
            "o": cnt(s, "attn_o_bias"),
            "total": cnt(s, "attn_q_bias")
            + cnt(s, "attn_k_bias")
            + cnt(s, "attn_v_bias")
            + cnt(s, "attn_o_bias"),
        },
        "reference_attention_biases": {
            "q": cnt(r, "attn_q_bias"),
            "k": cnt(r, "attn_k_bias"),
            "v": cnt(r, "attn_v_bias"),
            "o": cnt(r, "attn_o_bias"),
            "total": cnt(r, "attn_q_bias")
            + cnt(r, "attn_k_bias")
            + cnt(r, "attn_v_bias")
            + cnt(r, "attn_o_bias"),
        },
        "expected": "subject 192 (incl. o_proj.bias) vs reference 144",
    }

    # ---------- bias + norm byte reads ----------
    TARGET_ROLES = [
        "attn_q_bias",
        "attn_k_bias",
        "attn_v_bias",
        "attn_o_bias",
        "input_layernorm",
        "post_attention_layernorm",
        "final_norm",
    ]

    read_tables = {}
    for side_name, side in (("subject", s), ("reference", r)):
        log(f"--- Range-GET bias/norm tensors: {side_name} ---")
        table = {}
        role_lists = {
            role: sorted(n for n in side["tensors"] if role in classify(n)) for role in TARGET_ROLES
        }
        for role, names in role_lists.items():
            for name in names:
                tinfo = side["tensors"][name]
                raw = read_tensor_bytes(side["repo"], side["rev"], tinfo["shard"], tinfo)
                arr = to_f32(raw, tinfo["dtype"])
                entry = {
                    "role": role,
                    "shard": tinfo["shard"],
                    "dtype": tinfo["dtype"],
                    "shape": tinfo["shape"],
                    "nbytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "sha256_f32bytes": hashlib.sha256(arr.tobytes()).hexdigest(),
                    "stats": fp_stats(arr),
                }
                table[name] = entry
            log(f"  {role}: {len(names)} tensors read")
        read_tables[side_name] = table

    report["bias_norm_reads"]["per_tensor"] = read_tables
    report["bias_norm_reads"]["counts"] = {
        side: {role: sum(1 for v in t.values() if v["role"] == role) for role in TARGET_ROLES}
        for side, t in read_tables.items()
    }

    # ---------- byte identity across the pair ----------
    # 1) name-matched comparison
    byte_identity = []
    ts, tr = read_tables["subject"], read_tables["reference"]
    for name in sorted(ts):
        if name in tr:
            same = ts[name]["sha256"] == tr[name]["sha256"]
            # also compare numerically decoded values in case dtype differs
            byte_identity.append(
                {
                    "subject": name,
                    "reference": name,
                    "verdict": "exact-match" if same else "different",
                    "subject_sha256": ts[name]["sha256"],
                    "reference_sha256": tr[name]["sha256"],
                }
            )
        else:
            byte_identity.append(
                {
                    "subject": name,
                    "reference": None,
                    "verdict": "structurally-inapplicable",
                    "note": "no same-named tensor in reference (Pangu-only tensor class)",
                    "subject_sha256": ts[name]["sha256"],
                }
            )
    # reference-only names (none expected)
    for name in sorted(set(tr) - set(ts)):
        byte_identity.append(
            {
                "subject": None,
                "reference": name,
                "verdict": "structurally-inapplicable",
                "note": "no same-named tensor in subject",
            }
        )
    report["byte_identity"] = byte_identity

    # 2) global hash intersection (any-tensor to any-tensor)
    hash_map = defaultdict(list)
    for side_name, t in read_tables.items():
        for name, e in t.items():
            hash_map[e["sha256"]].append(f"{side_name}:{name}")
    cross_hits = [
        {"sha256": h, "tensors": names}
        for h, names in hash_map.items()
        if {n.split(":")[0] for n in names} == {"subject", "reference"}
    ]
    report["bias_norm_reads"]["cross_side_hash_intersections"] = cross_hits

    n_exact = sum(1 for e in byte_identity if e["verdict"] == "exact-match")
    report["bias_norm_reads"]["summary"] = {
        "name_matched_pairs": sum(1 for e in byte_identity if e["reference"]),
        "exact_byte_matches": n_exact,
        "pangu_only_inapplicable": sum(
            1 for e in byte_identity if e["verdict"] == "structurally-inapplicable" and e["subject"]
        ),
        "cross_side_hash_intersections": len(cross_hits),
    }

    # ---------- tokenizer ----------
    log("--- tokenizer check ---")
    # Subject: SentencePiece tokenizer.model
    spm_raw = http_get(resolve_url(SUBJECT_REPO, SUBJECT_REV, "tokenizer.model"))
    pieces = parse_spm_pieces(spm_raw)
    type_names = {
        1: "normal",
        2: "unknown",
        3: "control",
        4: "user_defined",
        5: "unused",
        6: "byte",
    }
    type_counts = defaultdict(int)
    for p in pieces:
        type_counts[type_names.get(p["type"], str(p["type"]))] += 1
    tok_cfg_s = get_json(SUBJECT_REPO, SUBJECT_REV, "tokenizer_config.json")
    cfg_s = get_json(SUBJECT_REPO, SUBJECT_REV, "config.json")
    report["tokenizer"]["subject"] = {
        "tokenizer_file": "tokenizer.model",
        "first_bytes_hex": spm_raw[:16].hex(),
        "format": "SentencePiece protobuf model",
        "sentencepiece_piece_count": len(pieces),
        "piece_type_counts": dict(type_counts),
        "tokenizer_class": tok_cfg_s.get("tokenizer_class"),
        "config_vocab_size": cfg_s.get("vocab_size"),
        "examples_first5": [p["piece"] for p in pieces[:5]],
    }

    # Reference: BPE via tokenizer.json / vocab.json
    vocab_raw = http_get(resolve_url(REFERENCE_REPO, REFERENCE_REV, "vocab.json"))
    vocab = json.loads(vocab_raw)
    tok_cfg_r = get_json(REFERENCE_REPO, REFERENCE_REV, "tokenizer_config.json")
    cfg_r = get_json(REFERENCE_REPO, REFERENCE_REV, "config.json")
    tok_json_head = http_get(
        resolve_url(REFERENCE_REPO, REFERENCE_REV, "tokenizer.json"), 0, 2047
    ).decode("utf-8", "replace")
    report["tokenizer"]["reference"] = {
        "tokenizer_files": ["tokenizer.json", "vocab.json", "merges.txt"],
        "format": "BPE (fast tokenizer / GPT-style vocab.json+merges.txt)",
        "tokenizer_json_head": tok_json_head[:400],
        "vocab_size": len(vocab),
        "tokenizer_class": tok_cfg_r.get("tokenizer_class"),
        "config_vocab_size": cfg_r.get("vocab_size"),
    }

    # ---------- network ledger ----------
    report["network"] = {
        "bytes_transferred": BYTES_TRANSFERRED,
        "bytes_transferred_mib": round(BYTES_TRANSFERRED / 2**20, 2),
        "http_requests": N_REQUESTS,
        "wall_seconds": round(time.time() - t0, 1),
        "budget_mib": 1024,
    }

    with open(OUT_PATH, "w") as f:
        json.dump(report, f, indent=2, sort_keys=False)
    log(
        f"wrote {OUT_PATH} ({os.path.getsize(OUT_PATH)} bytes); "
        f"transferred {report['network']['bytes_transferred_mib']} MiB in "
        f"{N_REQUESTS} requests, {report['network']['wall_seconds']}s"
    )


if __name__ == "__main__":
    main()
