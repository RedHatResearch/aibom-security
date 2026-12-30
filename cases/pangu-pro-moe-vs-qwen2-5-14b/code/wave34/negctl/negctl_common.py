"""Negative-control adapters for Llama-4-Scout (negctl).

Scout stores language tensors under `language_model.model.layers...` (the
Llama4ForConditionalGeneration wrapper). The frozen wave34 core expects the
canonical `model.layers...` namespace. These adapters live in negctl/ so the
frozen wave1/wave34 scoring code is never modified:

- extraction rewrites feature `tensor`/path to the canonical name while
  reading bytes via the real (prefixed) name;
- a monkeypatch of core.read_attention_weight maps canonical -> real name for
  Scout only, so tensorlock/witness raw-weight paths work unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WAVE34 = HERE.parent
ROOT = WAVE34.parents[2]
# WAVE34 = <repo>/.scratch/pangu/wave34 -> parents[2] is the repo root.
# Insert the PARENT of wave34 so `import wave34.core` works, and wave34 itself
# so `import core` (the frozen scripts' own convention) works.
sys.path.insert(0, str(WAVE34.parent))
sys.path.insert(0, str(WAVE34))

import core  # noqa: E402

SCOUT_REPO = "meta-llama/Llama-4-Scout-17B-16E"
SCOUT_REV = "14d516bdff6ac06cec40678529222f193386189c"
SCOUT_PREFIX = "language_model."


def canonical(name: str) -> str:
    return name[len(SCOUT_PREFIX) :] if name.startswith(SCOUT_PREFIX) else name


def scout_name(canonical_name: str) -> str:
    if canonical_name.startswith(SCOUT_PREFIX):
        return canonical_name
    return SCOUT_PREFIX + canonical_name


def install_raw_weight_adapter() -> None:
    """Map canonical names to Scout's prefixed names in raw-weight reads.

    Idempotent. Only affects the Scout repo; every other checkpoint keeps the
    frozen behavior.
    """
    if getattr(core.read_attention_weight, "_negctl_patched", False):
        return
    orig = core.read_attention_weight

    def patched(ckpt, name):
        real = scout_name(name) if ckpt.repo == SCOUT_REPO else name
        return orig(ckpt, real)

    patched._negctl_patched = True  # type: ignore[attr-defined]
    core.read_attention_weight = patched


def feature_extract_jobs(repo: str, revision: str, roles=("q", "k", "v", "o", "norm")):
    """(real_name, canonical_name, role) for Scout tensors whose bytes are
    readable now, using the frozen extract node's readability logic."""
    import blobs
    import extract_features as ef

    out = []
    bdir = blobs.blob_dir(repo, revision)
    for path in sorted(bdir.glob("*.safetensors")):
        header, data_start = blobs.shard_header(path, repo, revision)
        windows = blobs._windows_of(path)
        for name, info in header.items():
            if name == "__metadata__":
                continue
            role = ef.classify(canonical(name))
            if role is None or role not in roles:
                continue
            b, e = info["data_offsets"]
            abegin, aend = data_start + b, data_start + e
            if windows is not None and not blobs._span_inside_windows(abegin, aend, windows):
                continue
            out.append((name, canonical(name), role))
    return out
