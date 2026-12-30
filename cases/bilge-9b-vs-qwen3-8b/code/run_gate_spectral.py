"""GATE spectral CKA on (Qwen3-8B-Base, Bilge-9B-base) + FT anchor pair.

Lifts the scoring core from smokes/gate-spectral without editing pairs.yaml.
Streams gate tensors via Hub reads (works before full snapshots finish).
Run: .venv/bin/python .scratch/bilge/run_gate_spectral.py
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "smokes" / "gate-spectral"))

import smoke as gs_smoke  # noqa: E402
import tensors as gs_tensors  # noqa: E402

# Force local-cache reads: weights are fully downloaded; Range-GETs over the
# ~5 MB/s pipe are the bottleneck, not compute.
_orig_load = gs_tensors.load_gate_tensors


def _local_load_gate_tensors(repo_id, revision=None, cache_dir=None, range_read=True, **kw):
    return _orig_load(repo_id, revision, cache_dir=cache_dir, range_read=False, **kw)


gs_tensors.load_gate_tensors = _local_load_gate_tensors


@dataclass(frozen=True)
class PairSpec:
    pair_id: str
    kind: str = "dense"
    stack: str = "qwen3"
    subject: str = ""
    subject_rev: str | None = None
    reference: str = ""
    reference_rev: str | None = None


PAIRS = [
    (
        PairSpec(
            pair_id="bilge_vs_qwen3_8b_base",
            subject="BILGEM-AI/Bilge-9B-base",
            reference="Qwen/Qwen3-8B-Base",
        ),
        "unrelated",
        "abstain_or_unrelated",
    ),
    (
        PairSpec(
            pair_id="eleuther_ft_vs_qwen3_8b_base",
            subject="EleutherAI/qwen3-8b-djinnsdf-dolci",
            reference="Qwen/Qwen3-8B-Base",
        ),
        "ft",
        "related",
    ),
]

if __name__ == "__main__":
    out = {"smoke": "gate-spectral-bilge", "pairs": []}
    for spec, role, expected in PAIRS:
        out["pairs"].append(gs_smoke.run_pair(spec, role, expected, None))
    print(json.dumps(out, indent=2, default=float))
