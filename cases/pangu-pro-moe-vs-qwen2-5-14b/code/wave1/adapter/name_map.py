"""Pangu Pro MoE -> canonical (Qwen2) tensor name map and comparability contract.

Static white-box adapter (GOAL.md SS5). Built from:
  * rehost code  : rehost_code/modeling_pangu_moe.py + configuration_pangu_moe.py
                   (IntervitensInc/pangu-pro-moe-model @ de0cda650ed01675fbe689f9a525b6a8767981d5)
  * shape census : .scratch/pangu/store/reports/sweep.json (wave0-3)
  * indexes      : .scratch/pangu/wave0/pangu_index.json / qwen_index.json

Never executes rehost code; every structural claim below cites the line of the
file it comes from. No weight bytes are read by this module.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

ADAPTER_DIR = Path(__file__).resolve().parent
REPO_ROOT = ADAPTER_DIR.parents[3]

# Pinned inputs (content of the map is derived from these).
SUBJECT_REPO = "IntervitensInc/pangu-pro-moe-model"
SUBJECT_REV = "de0cda650ed01675fbe689f9a525b6a8767981d5"
REFERENCE_REPO = "Qwen/Qwen2.5-14B"
REFERENCE_REV = "97e1e76335b7017d8f67c08a19d103c0504298c9"
CODE_VERSION = "pangu-adapter-1"

# ---------------------------------------------------------------- structural facts
# hidden 5120, 48 layers, 40 Q heads, 8 KV heads: configuration_pangu_moe.py
# defaults (lines 34-39) AND both config.json extracts in the manifests; the
# attention class derives head_dim = hidden // num_heads = 128
# (modeling_pangu_moe.py:288-292).
HIDDEN = 5120
NUM_LAYERS = 48
NUM_Q_HEADS = 40
NUM_KV_HEADS = 8
HEAD_DIM = HIDDEN // NUM_Q_HEADS  # 128
NUM_QKV_GROUPS = NUM_Q_HEADS // NUM_KV_HEADS  # 5
PANGU_VOCAB = 153376
QWEN_VOCAB = 152064
PANGU_ROPE_THETA = 16_000_000.0
QWEN_ROPE_THETA = 1_000_000.0
PANGU_MOE_INTER = 1344
PANGU_SHARED_INTER = 5376
QWEN_DENSE_INTER = 13824
NUM_EXPERTS = 64
EXPERT_SLOTS = NUM_EXPERTS * PANGU_MOE_INTER + PANGU_SHARED_INTER  # 86,016


# ---------------------------------------------------------------- name map

_LAYER = r"model\.layers\.(\d+)\."

# (pattern, canonical role, qwen counterpart template, comparability class)
# Comparability classes (GOAL SS5 / this adapter's contract):
#   comparable   -- element-wise comparison valid after the identity map
#   pangu_only   -- tensor exists on the Pangu side only (o_proj.bias); usable
#                   as head-matching evidence, never as a delta
#   not_comparable -- name maps but elements are NOT comparable
#                   (vocab or width mismatch); token-string alignment only
#   structural   -- no Qwen counterpart at all (MoE machinery)
_NAME_RULES: tuple[tuple[re.Pattern[str], str, str, str], ...] = (
    (
        re.compile(_LAYER + r"self_attn\.q_proj\.weight$"),
        "attn_q_weight",
        "model.layers.{L}.self_attn.q_proj.weight",
        "comparable",
    ),
    (
        re.compile(_LAYER + r"self_attn\.k_proj\.weight$"),
        "attn_k_weight",
        "model.layers.{L}.self_attn.k_proj.weight",
        "comparable",
    ),
    (
        re.compile(_LAYER + r"self_attn\.v_proj\.weight$"),
        "attn_v_weight",
        "model.layers.{L}.self_attn.v_proj.weight",
        "comparable",
    ),
    (
        re.compile(_LAYER + r"self_attn\.o_proj\.weight$"),
        "attn_o_weight",
        "model.layers.{L}.self_attn.o_proj.weight",
        "comparable",
    ),
    (
        re.compile(_LAYER + r"self_attn\.q_proj\.bias$"),
        "attn_q_bias",
        "model.layers.{L}.self_attn.q_proj.bias",
        "comparable",
    ),
    (
        re.compile(_LAYER + r"self_attn\.k_proj\.bias$"),
        "attn_k_bias",
        "model.layers.{L}.self_attn.k_proj.bias",
        "comparable",
    ),
    (
        re.compile(_LAYER + r"self_attn\.v_proj\.bias$"),
        "attn_v_bias",
        "model.layers.{L}.self_attn.v_proj.bias",
        "comparable",
    ),
    (re.compile(_LAYER + r"self_attn\.o_proj\.bias$"), "attn_o_bias", None, "pangu_only"),
    (
        re.compile(_LAYER + r"input_layernorm\.weight$"),
        "input_layernorm",
        "model.layers.{L}.input_layernorm.weight",
        "comparable",
    ),
    (
        re.compile(_LAYER + r"post_attention_layernorm\.weight$"),
        "post_attention_layernorm",
        "model.layers.{L}.post_attention_layernorm.weight",
        "comparable",
    ),
    (re.compile(r"^model\.norm\.weight$"), "final_norm", "model.norm.weight", "comparable"),
    (
        re.compile(r"^model\.embed_tokens\.weight$"),
        "embed_tokens",
        "model.embed_tokens.weight",
        "not_comparable",
    ),
    (re.compile(r"^lm_head\.weight$"), "lm_head", "lm_head.weight", "not_comparable"),
    # MoE machinery: map to the dense MLP name for reporting only.
    (
        re.compile(_LAYER + r"mlp\.experts\.(\d+)\.gate_proj\.weight$"),
        "moe_expert_gate",
        "model.layers.{L}.mlp.gate_proj.weight",
        "structural",
    ),
    (
        re.compile(_LAYER + r"mlp\.experts\.(\d+)\.up_proj\.weight$"),
        "moe_expert_up",
        "model.layers.{L}.mlp.up_proj.weight",
        "structural",
    ),
    (
        re.compile(_LAYER + r"mlp\.experts\.(\d+)\.down_proj\.weight$"),
        "moe_expert_down",
        "model.layers.{L}.mlp.down_proj.weight",
        "structural",
    ),
    (
        re.compile(_LAYER + r"mlp\.shared_expert\.gate_proj\.weight$"),
        "shared_expert_gate",
        "model.layers.{L}.mlp.gate_proj.weight",
        "structural",
    ),
    (
        re.compile(_LAYER + r"mlp\.shared_expert\.up_proj\.weight$"),
        "shared_expert_up",
        "model.layers.{L}.mlp.up_proj.weight",
        "structural",
    ),
    (
        re.compile(_LAYER + r"mlp\.shared_expert\.down_proj\.weight$"),
        "shared_expert_down",
        "model.layers.{L}.mlp.down_proj.weight",
        "structural",
    ),
    (re.compile(_LAYER + r"mlp\.gate\.weight$"), "moe_router_gate", None, "structural"),
    (re.compile(_LAYER + r"mlp\.router_scale$"), "moe_router_scale", None, "structural"),
)


class AdapterError(Exception):
    """Base class for adapter rejections."""


class UnmappedNameError(AdapterError):
    pass


class ShapeMismatchError(AdapterError):
    pass


class VocabMismatchError(AdapterError):
    pass


@dataclass(frozen=True)
class Mapping:
    pangu_name: str
    role: str
    qwen_name: str | None  # None => Pangu-only / no counterpart
    comparability: str  # comparable | pangu_only | not_comparable | structural
    layer: int | None
    expert: int | None


def map_name(pangu_name: str) -> Mapping:
    """Map one Pangu tensor name to its canonical (Qwen2) counterpart.

    Identity for every comparable tensor: identical path on both sides.
    Raises UnmappedNameError for names matching no rule (typo guard).
    """
    for pattern, role, qwen_template, comp in _NAME_RULES:
        m = pattern.match(pangu_name)
        if not m:
            continue
        layer = int(m.group(1)) if m.lastindex and m.group(1) else None
        expert = int(m.group(2)) if m.lastindex and m.lastindex >= 2 else None
        qwen_name = None
        if qwen_template is not None:
            qwen_name = qwen_template.format(L=layer if layer is not None else 0)
        return Mapping(pangu_name, role, qwen_name, comp, layer, expert)
    raise UnmappedNameError(f"unmapped Pangu tensor name: {pangu_name!r}")


# ------------------------------------------------------- shape checking

# Canonical (Qwen-side) shapes per role; layer templates use N for the layer
# index, E for the expert index. Shapes are [out, in] as stored.
_ROLE_SHAPES: dict[str, tuple[int, ...]] = {
    "attn_q_weight": (NUM_Q_HEADS * HEAD_DIM, HIDDEN),  # (5120, 5120)
    "attn_k_weight": (NUM_KV_HEADS * HEAD_DIM, HIDDEN),  # (1024, 5120)
    "attn_v_weight": (NUM_KV_HEADS * HEAD_DIM, HIDDEN),
    "attn_o_weight": (HIDDEN, NUM_Q_HEADS * HEAD_DIM),  # (5120, 5120)
    "attn_q_bias": (NUM_Q_HEADS * HEAD_DIM,),  # (5120,)
    "attn_k_bias": (NUM_KV_HEADS * HEAD_DIM,),  # (1024,)
    "attn_v_bias": (NUM_KV_HEADS * HEAD_DIM,),
    "attn_o_bias": (HIDDEN,),
    "input_layernorm": (HIDDEN,),
    "post_attention_layernorm": (HIDDEN,),
    "final_norm": (HIDDEN,),
    "embed_tokens": (PANGU_VOCAB, HIDDEN),
    "lm_head": (PANGU_VOCAB, HIDDEN),
    "moe_expert_gate": (PANGU_MOE_INTER, HIDDEN),  # (1344, 5120)
    "moe_expert_up": (PANGU_MOE_INTER, HIDDEN),
    "moe_expert_down": (HIDDEN, PANGU_MOE_INTER),  # (5120, 1344)
    "shared_expert_gate": (PANGU_SHARED_INTER, HIDDEN),  # (5376, 5120)
    "shared_expert_up": (PANGU_SHARED_INTER, HIDDEN),
    "shared_expert_down": (HIDDEN, PANGU_SHARED_INTER),  # (5120, 5376)
    "moe_router_gate": (NUM_EXPERTS, HIDDEN),  # (64, 5120)
    "moe_router_scale": (1, NUM_EXPERTS),  # (1, 64)
}

# Qwen-side shapes for roles that have a counterpart (comparable + not_comparable).
_QWEN_SHAPES: dict[str, tuple[int, ...]] = {
    "attn_q_weight": (5120, 5120),
    "attn_k_weight": (1024, 5120),
    "attn_v_weight": (1024, 5120),
    "attn_o_weight": (5120, 5120),
    "attn_q_bias": (5120,),
    "attn_k_bias": (1024,),
    "attn_v_bias": (1024,),
    "input_layernorm": (5120,),
    "post_attention_layernorm": (5120,),
    "final_norm": (5120,),
    "embed_tokens": (QWEN_VOCAB, 5120),
    "lm_head": (QWEN_VOCAB, 5120),
    "moe_expert_gate": (QWEN_DENSE_INTER, 5120),  # dense mlp.gate_proj
    "moe_expert_up": (QWEN_DENSE_INTER, 5120),
    "moe_expert_down": (5120, QWEN_DENSE_INTER),
    "shared_expert_gate": (QWEN_DENSE_INTER, 5120),
    "shared_expert_up": (QWEN_DENSE_INTER, 5120),
    "shared_expert_down": (5120, QWEN_DENSE_INTER),
}


def check_shape(mapping: Mapping, shape: tuple[int, ...], side: str = "pangu") -> tuple[int, ...]:
    """Validate a tensor shape against the canonical role shape.

    side='pangu' checks the Pangu-side shape; side='qwen' the reference side.
    Returns the canonical shape; raises ShapeMismatchError on mismatch.
    """
    expected = (_QWEN_SHAPES if side == "qwen" else _ROLE_SHAPES).get(mapping.role)
    if expected is None:
        raise UnmappedNameError(f"no shape rule for role {mapping.role!r}")
    if tuple(shape) != expected:
        raise ShapeMismatchError(
            f"{mapping.pangu_name} ({side} side): shape {tuple(shape)} != expected {expected}"
        )
    return expected


def check_pairable(
    mapping: Mapping, pangu_shape: tuple[int, ...], qwen_shape: tuple[int, ...]
) -> None:
    """Cross-side pairability check used before any element comparison.

    comparable roles: shapes must match exactly.
    not_comparable (embed/lm_head): the vocab dimension must DIFFER between
    the sides; equality would mean element-wise comparison silently runs and
    the not_comparable label is stale, so it raises VocabMismatchError. This
    guard runs BEFORE the canonical shape checks (a canonical check cannot
    express "these must differ").
    """
    if mapping.comparability == "not_comparable":
        if pangu_shape[0] == qwen_shape[0]:
            raise VocabMismatchError(
                f"{mapping.role}: vocab dimension unexpectedly equal "
                f"({pangu_shape[0]}); element comparison is not the contract"
            )
    check_shape(mapping, pangu_shape, "pangu")
    if mapping.comparability in ("comparable", "not_comparable") and mapping.qwen_name:
        check_shape(mapping, qwen_shape, "qwen")


# ------------------------------------------------------- permutation recovery
# H1p branch: hidden-channel (input-column) permutation of q_proj/k_proj/v_proj
# and head permutation (row blocks of head_dim for q; kv head blocks for k/v).


def head_block_index(num_heads: int, head_dim: int, head_perm) -> list[int]:
    """Row indices realizing a head permutation: row order = head order."""
    rows: list[int] = []
    for h in head_perm:
        base = int(h) * head_dim
        rows.extend(range(base, base + head_dim))
    return rows


def recover_hidden_permutation(w_pangu, w_qwen) -> tuple[list[int], float]:
    """Recover an input-channel (column) permutation between two weight matrices.

    Greedy column matching by cosine similarity on the fp64 Gram cross-products
    (columns normalized). Returns (permutation, mean residual cosine). Exact on
    synthetic fixtures; on real pairs the residual diagnoses whether a
    permutation exists at all.
    """
    import numpy as np

    a = np.asarray(w_pangu, dtype=np.float64)
    b = np.asarray(w_qwen, dtype=np.float64)
    if a.shape != b.shape:
        raise ShapeMismatchError(f"shape mismatch in permutation recovery: {a.shape} vs {b.shape}")
    an = a / np.linalg.norm(a, axis=0, keepdims=True)
    bn = b / np.linalg.norm(b, axis=0, keepdims=True)
    sims = an.T @ bn  # [in_pangu, in_qwen]
    perm = np.argmax(sims, axis=1)
    mean_cos = float(np.mean(sims[np.arange(len(perm)), perm]))
    return [int(p) for p in perm], mean_cos


def recover_head_permutation(
    w_pangu, w_qwen, num_heads: int = NUM_Q_HEADS, head_dim: int = HEAD_DIM
) -> tuple[list[int], float]:
    """Recover a head permutation from row-block structure.

    Builds one descriptor per head (vectorized rows, L2-normalized), matches
    greedily by cosine. Returns (head_perm, mean head-descriptor cosine).
    """
    import numpy as np

    a = np.asarray(w_pangu, dtype=np.float64)
    b = np.asarray(w_qwen, dtype=np.float64)
    if a.shape != b.shape:
        raise ShapeMismatchError(f"shape mismatch in head recovery: {a.shape} vs {b.shape}")
    if a.shape[0] != num_heads * head_dim:
        raise ShapeMismatchError(f"rows {a.shape[0]} != {num_heads} heads x {head_dim}")

    def descriptors(w):
        blocks = w.reshape(num_heads, head_dim, -1)
        d = blocks.reshape(num_heads, -1)
        n = np.linalg.norm(d, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return d / n

    sims = descriptors(a) @ descriptors(b).T  # [pangu_head, qwen_head]
    perm = np.argmax(sims, axis=1)
    mean_cos = float(np.mean(sims[np.arange(len(perm)), perm]))
    return [int(p) for p in perm], mean_cos


def apply_hidden_permutation(w, perm):
    """Apply an input-channel permutation: out[:, perm] maps canonical -> permuted."""
    import numpy as np

    a = np.asarray(w)
    return a[:, list(perm)]


def apply_head_permutation(w, head_perm, num_heads: int = NUM_Q_HEADS, head_dim: int = HEAD_DIM):
    """Apply a head permutation to the ROWS of a [heads*head_dim, in] matrix."""
    import numpy as np

    a = np.asarray(w)
    out = np.empty_like(a)
    for new_pos, old_head in enumerate(head_perm):
        out[new_pos * head_dim : (new_pos + 1) * head_dim] = a[
            int(old_head) * head_dim : (int(old_head) + 1) * head_dim
        ]
    return out


# ------------------------------------------------------- neuron-triplet check
# Synthetic upcycle contract (GOAL SS5): for a dense parent neuron j
#   gate_row[j, :] -> routed expert gate rows, up_row[j, :] -> routed up rows,
#   down_column[:, j] -> routed down columns.
# Under a correct map, for each parent neuron j there is a (expert e, slot s)
# whose (gate row s, up row s, down column s) equal the parent's
# (gate row j, up row j, down column j) up to copy noise.


def neuron_triplet_consistency(
    parent_gate,
    parent_up,
    parent_down,
    child_gate,
    child_up,
    child_down,
    moe_inter: int = PANGU_MOE_INTER,
    atol: float = 1e-9,
) -> dict:
    """Check gate-row / up-row / down-column preservation under the upcycle map.

    parent_* : dense [I_parent, H], [I_parent, H], [H, I_parent]
    child_*  : routed expert tensors [E*moe_inter, H], [E*moe_inter, H], [H, E*moe_inter]
    Returns a dict with matched-neuron fraction and max deviation. Matching is
    done on the gate row (fp64 cosine >= 0.9999 shortlist, exact argmax), then
    verified against the up row and down column of the SAME slot.
    """
    import numpy as np

    pg = np.asarray(parent_gate, dtype=np.float64)
    pu = np.asarray(parent_up, dtype=np.float64)
    pd = np.asarray(parent_down, dtype=np.float64)
    cg = np.asarray(child_gate, dtype=np.float64)
    cu = np.asarray(child_up, dtype=np.float64)
    cd = np.asarray(child_down, dtype=np.float64)
    n_parent = pg.shape[0]
    n_child = cg.shape[0]
    if cd.shape[1] != n_child or pu.shape[0] != n_parent or pd.shape[1] != n_parent:
        raise ShapeMismatchError("neuron-triplet input shapes inconsistent")

    pgn = pg / np.maximum(np.linalg.norm(pg, axis=1, keepdims=True), 1e-300)
    cgn = cg / np.maximum(np.linalg.norm(cg, axis=1, keepdims=True), 1e-300)
    sims = pgn @ cgn.T  # [parent_neuron, child_slot]
    best = np.argmax(sims, axis=1)
    best_cos = sims[np.arange(n_parent), best]

    # verify up row and down column at the matched slot
    slot = best
    up_dev = np.max(np.abs(pu - cu[slot]), axis=1)  # per parent neuron
    down_dev = np.max(np.abs(pd - cd[:, slot]), axis=0)  # reduce over hidden dim
    matched = (best_cos >= 1 - 1e-9) & (up_dev <= atol) & (down_dev <= atol)
    return {
        "n_parent": int(n_parent),
        "n_child": int(n_child),
        "matched": int(matched.sum()),
        "match_fraction": float(matched.mean()),
        "max_gate_cos_dev": float(np.max(1 - best_cos)),
        "max_up_dev": float(up_dev.max()),
        "max_down_dev": float(down_dev.max()),
        "ok": bool(matched.all()),
    }


# ------------------------------------------------------- map export


def build_map(names=None) -> list[dict]:
    """Build the serializable name map. names=None -> full synthetic census
    (all 48 layers, 64 experts) mirroring the sweep census roles."""
    if names is None:
        names = default_pangu_names()
    out = []
    for n in sorted(names):
        m = map_name(n)
        out.append(
            {
                "pangu_name": m.pangu_name,
                "role": m.role,
                "qwen_name": m.qwen_name,
                "comparability": m.comparability,
                "layer": m.layer,
                "expert": m.expert,
                "pangu_shape": list(_ROLE_SHAPES[m.role]),
                "qwen_shape": list(_QWEN_SHAPES[m.role]) if m.role in _QWEN_SHAPES else None,
            }
        )
    return out


def default_pangu_names() -> list[str]:
    names: list[str] = [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
    ]
    for L in range(NUM_LAYERS):
        p = f"model.layers.{L}."
        names += [
            p + "input_layernorm.weight",
            p + "post_attention_layernorm.weight",
            p + "self_attn.q_proj.weight",
            p + "self_attn.k_proj.weight",
            p + "self_attn.v_proj.weight",
            p + "self_attn.o_proj.weight",
            p + "self_attn.q_proj.bias",
            p + "self_attn.k_proj.bias",
            p + "self_attn.v_proj.bias",
            p + "self_attn.o_proj.bias",
            p + "mlp.gate.weight",
            p + "mlp.router_scale",
            p + "mlp.shared_expert.gate_proj.weight",
            p + "mlp.shared_expert.up_proj.weight",
            p + "mlp.shared_expert.down_proj.weight",
        ]
        for e in range(NUM_EXPERTS):
            names += [
                p + f"mlp.experts.{e}.gate_proj.weight",
                p + f"mlp.experts.{e}.up_proj.weight",
                p + f"mlp.experts.{e}.down_proj.weight",
            ]
    return names


def main() -> None:
    mapping = build_map()
    doc = {
        "node": "wave1-adapter",
        "code_version": CODE_VERSION,
        "subject": {"repo": SUBJECT_REPO, "revision": SUBJECT_REV},
        "reference": {"repo": REFERENCE_REPO, "revision": REFERENCE_REV},
        "structural_facts": {
            "hidden_size": HIDDEN,
            "num_layers": NUM_LAYERS,
            "num_q_heads": NUM_Q_HEADS,
            "num_kv_heads": NUM_KV_HEADS,
            "head_dim": HEAD_DIM,
            "qkv_groups": NUM_QKV_GROUPS,
            "pangu_vocab": PANGU_VOCAB,
            "qwen_vocab": QWEN_VOCAB,
            "pangu_rope_theta": PANGU_ROPE_THETA,
            "qwen_rope_theta": QWEN_ROPE_THETA,
            "pangu_moe_intermediate": PANGU_MOE_INTER,
            "pangu_shared_intermediate": PANGU_SHARED_INTER,
            "qwen_dense_intermediate": QWEN_DENSE_INTER,
            "num_experts": NUM_EXPERTS,
            "expert_slots": EXPERT_SLOTS,
        },
        "code_findings": [
            "head_dim = hidden_size // num_attention_heads = 128; q_proj is "
            "Linear(5120, 40*128=5120, bias=True), k/v_proj Linear(5120, 8*128=1024, "
            "bias=True), o_proj Linear(40*128=5120, 5120, bias=True) "
            "(modeling_pangu_moe.py:303-306): SAME head counts and head_dim as "
            "Qwen2.5-14B, but o_proj carries a bias while Qwen2 o_proj is "
            "bias=False (Pangu-only 5120-vector).",
            "q/k/v biases exist on BOTH sides and are comparable; Pangu adds "
            "o_proj.bias (48 tensors, sweep bias_count_check subject 192 vs "
            "reference 144 attention biases).",
            "Rotary: Pangu uses the GPT-NeoX-style 'rotate_half' convention "
            "(cos/sin cache = cat(freqs, freqs), rotate_half pairing "
            "(modeling_pangu_moe.py:190-240)), which is the SAME convention as "
            "Qwen2's apply_rotary_pos_emb; the pairing is compatible. BUT "
            "rope_theta differs: Pangu 16,000,000 vs Qwen2.5-14B 1,000,000, and "
            "max_position_embeddings 131072 vs Qwen 32768. RoPE is a runtime "
            "transform, not a stored tensor, so theta does not block weight "
            "comparability; it does block any behavioral probe and MUST be "
            "reported (a theta change alone would change behavior with "
            "identical weights).",
            "RMSNorm: same fp32-upcast mean(-1) formulation as Qwen2 "
            "(modeling_pangu_moe.py:174-185), eps 1e-5 both configs; "
            "input_layernorm/post_attention_layernorm/norm weights are "
            "element-comparable.",
            "MoE: 64 routed experts of width 1344 (PanguProMoEMLP with "
            "gate/up/down, bias=False, SiLU) plus one shared expert of width "
            "5376, a router Linear(5120, 64, bias=False) named mlp.gate, and a "
            "router_scale Parameter(1, 64) (modeling_pangu_moe.py:388-449). "
            "Routing is per-group top-1 over 8 groups of 8 experts "
            "(num_experts_per_tok=8 acts as top-1-per-group), NOT top-k softmax "
            "mixing; router tensors have no dense counterpart and are "
            "structurally non-comparable. Total expert width 64*1344+5376 = "
            "86,016 vs Qwen dense 13,824: 13824/1344 is not an integer, so no "
            "disjoint carve exists; any upcycling story is many-to-one.",
            "Qwen name paths are IDENTICAL for attention and norms "
            "(model.layers.N.self_attn.{q,k,v,o}_proj.{weight,bias}, "
            "model.layers.N.{input_layernorm,post_attention_layernorm}.weight, "
            "model.norm.weight); the map is the identity on those names.",
            "Embeddings/lm_head: vocab 153,376 (Pangu) vs 152,064 (Qwen), so "
            "element-wise comparison is invalid; only token-string-aligned "
            "statistics are allowed (sweep tokenizer section: the subject "
            "tokenizer extends the Qwen one). lm_head is untied on both sides.",
            "No fused QKV on either side (sweep fused_qkv verdict): the rehost "
            "keeps separate q/k/v/o projections, so per-projection tensors are "
            "directly comparable without de-interleaving.",
        ],
        "n_entries": len(mapping),
        "map": mapping,
    }
    out_path = ADAPTER_DIR / "name_map.json"
    out_path.write_text(json.dumps(doc, indent=1))
    print(f"wrote {out_path} ({len(mapping)} entries)")


if __name__ == "__main__":
    main()
