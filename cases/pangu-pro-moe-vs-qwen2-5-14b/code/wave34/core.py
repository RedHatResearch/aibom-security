"""Wave-3/4 shared core for the Pangu ports (.scratch/pangu/wave34/).

Adapts the proven Bilge I/O + scoring to the Pangu case:

- blob store: .scratch/pangu/store/blobs/<org>__<short>__<rev>/ via blobs.py
  (wave1/extract/ — read-only import; we NEVER modify wave1).
- feature store: .scratch/pangu/store/features/<org>__<short>__<rev>/
  <tensor>__<sha>.json — one JSON per tensor, schema frozen by the extract
  node (keys: stats.std/skew/kurtosis, trace.trXX, svdvals,
  spectral_entropy, gram_topk.basis_b64/basis_shape, sha256_f32bytes).
- reports: .scratch/pangu/store/reports/tensorlock_<pair>.json etc.

Numerics: the scoring cores are the smokes/ pure functions VERBATIM
(smokes/tensorlock/smoke.py msa_similarity / qps_score / ft_distance /
ft_direction_score / spectral_entropy; smokes/witness-overlap/smoke.py
frobenius_cosine / right_singular_basis / svd_subspace_overlap / rho_eta /
aggregation). This module contains ONLY I/O adaptation; no rearrangement,
no re-derivation — nothing to fixture-verify. Pair-tensor cosine from
stored fp64 trace terms reuses the exact algebra the Bilge
run_witness_overlap.py already verified at 1e-16 (documented below).

Checkpoint identity: each blob-store directory name encodes
(repo, revision). Features are located by tensor name + sha (glob) so the
scorers stay content-addressed even if a re-extract changes the sha.
"""

from __future__ import annotations

import glob
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]  # .scratch/pangu/wave34 -> repo root
STORE = REPO_ROOT / ".scratch/pangu/store"
BLOB_ROOT = STORE / "blobs"
FEATURE_ROOT = STORE / "features"
REPORT_ROOT = STORE / "reports"
EXTRACT_DIR = REPO_ROOT / ".scratch/pangu/wave1/extract"

sys.path.insert(0, str(EXTRACT_DIR))
sys.path.insert(0, str(REPO_ROOT / "smokes"))
sys.path.insert(0, str(REPO_ROOT / "smokes" / "tensorlock"))
sys.path.insert(0, str(REPO_ROOT / "smokes" / "witness-overlap"))

import blobs  # noqa: E402  (wave1/extract — read-only)

# Both smokes are named `smoke.py`; load each core explicitly from its file
# so the two modules coexist regardless of sys.path order.
import importlib.util as _ilu


def _load_smoke(mod_name: str, sub: str):
    # Each smoke does `from config import ...` and `from _lib.hub import ...`
    # against its own directory; make its dir the FIRST sys.path entry while
    # it executes, then restore the path.
    d = str(REPO_ROOT / "smokes" / sub)
    sys.path.insert(0, d)
    try:
        cfg_spec = _ilu.spec_from_file_location(f"{mod_name}_config", str(Path(d) / "config.py"))
        cfg_mod = _ilu.module_from_spec(cfg_spec)
        sys.modules[f"{mod_name}_config"] = cfg_mod  # real name (dataclasses need it)
        sys.modules["config"] = cfg_mod
        cfg_spec.loader.exec_module(cfg_mod)
        spec = _ilu.spec_from_file_location(mod_name, REPO_ROOT / "smokes" / sub / "smoke.py")
        mod = _ilu.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop("config", None)  # each smoke owns its own config
        sys.path.remove(d)
    return mod


TL = _load_smoke("pangu_tl_smoke", "tensorlock")
WO = _load_smoke("pangu_wo_smoke", "witness-overlap")


# ---------------------------------------------------------------------------
# Case pins (GOAL.md §1/§7; revisions verified against the blob store)
# ---------------------------------------------------------------------------

REF = "Qwen/Qwen2.5-14B"
REF_REV = "97e1e76335b7017d8f67c08a19d103c0504298c9"
ANCHOR = "Qwen/Qwen2.5-14B-Instruct"  # official FT anchor (true child of REF)
ANCHOR_REV = "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"
SUBJECT = "IntervitensInc/pangu-pro-moe-model"
SUBJECT_REV = "de0cda650ed01675fbe689f9a525b6a8767981d5"

# Frozen witness pool (witness_vetting.md recommendation; kinds follow the
# Bilge runner's convention). None revision = not yet pinned/downloaded;
# wave34 resolves what exists in the blob store at run time.
WITNESS_POOL: list[tuple[str, str, str]] = [
    ("deepcogito/cogito-v1-preview-qwen-14B", "b5a6c9ab8fc8e5bc786ae88f66af479096367566", "fresh"),
    ("nvidia/OpenMath-Nemotron-14B-Kaggle", "735d7fa01ed91486891fa10e27bdfe1085040071", "fresh"),
    ("legmlai/legml-v0.1", "8ede36da64eb65c83518ec396ba99520aefc6398", "fresh"),
    ("arcee-ai/Virtuoso-Small-v2", "b1e0c424683cae4032aed31f43aa0cbda5255efb", "fresh"),
]

N_LAYERS = 48
MSA_ROLES = ("q", "k", "v", "o")


def ckpt_dir(repo: str, revision: str) -> Path:
    return FEATURE_ROOT / blobs.blob_dir(repo, revision).name


# ---------------------------------------------------------------------------
# Feature-store access
# ---------------------------------------------------------------------------

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.")


@dataclass(frozen=True)
class Ckpt:
    repo: str
    revision: str

    @property
    def dir(self) -> Path:
        return ckpt_dir(self.repo, self.revision)

    @property
    def key(self) -> str:
        return f"{self.repo}@{self.revision[:12]}"

    def feature(self, tensor: str) -> dict:
        d = self.dir
        hits = sorted(glob.glob(str(d / f"{tensor}__*.json")))
        if not hits:
            raise FileNotFoundError(f"no feature JSON for {tensor} in {d}")
        # content-addressed: newest sha sorts last; if ever multiple shas
        # exist, the store is inconsistent — take the deterministic first.
        return json.loads(Path(hits[0]).read_text())


def load_attention_weight_names(ckpt: Ckpt, roles=MSA_ROLES) -> list[str]:
    """Sorted per-layer attention weight names present in the feature store.
    Layer-major order (l0 q,k,v,o; l1 ...) — the fixed aggregation order."""
    out = []
    for layer in range(N_LAYERS):
        for role in roles:
            name = f"model.layers.{layer}.self_attn.{role}_proj.weight"
            if glob.glob(str(ckpt.dir / f"{name}__*.json")):
                out.append(name)
    return out


def tensor_layer_role(name: str) -> tuple[int, str]:
    m = _LAYER_RE.match(name)
    role = name.split(".self_attn.")[1].split("_proj.")[0]
    return int(m.group(1)), role


def msa_role_curves(ckpt: Ckpt, names: list[str]) -> dict[str, dict[str, np.ndarray]]:
    """Eq. 1 per-role per-feature vectors over layers, from stored stats
    (the extract node computed them with the identical np.std / scipy
    skew / kurtosis calls the smoke uses — same values, no recompute)."""
    per: dict[str, dict[str, list[float]]] = {
        r: {"std": [], "skew": [], "kurtosis": []} for r in MSA_ROLES
    }
    for name in names:
        _l, role = tensor_layer_role(name)
        f = ckpt.feature(name)
        st = f["stats"]
        per[role]["std"].append(float(st["std"]))
        per[role]["skew"].append(float(st["skew"]))
        per[role]["kurtosis"].append(float(st["kurtosis"]))
    return {
        role: {feat: np.asarray(vals, dtype=np.float64) for feat, vals in d.items()}
        for role, d in per.items()
        if d["std"]
    }


def svdvals_from_feature(f: dict) -> np.ndarray:
    return np.asarray(f["svdvals"], dtype=np.float64)


def gram_basis_from_feature(f: dict) -> np.ndarray | None:
    """Witness basis: the extract node's gram_topk (Gram+eigsh top-256,
    Bilge deterministic-v0 convention) — valid for subspace-overlap bases,
    NEVER for Eq. 7 entropy (which uses the stored full svdvals)."""
    g = f.get("gram_topk")
    if g is None:
        return None
    import base64

    raw = base64.b64decode(g["basis_b64"])
    return np.frombuffer(raw, dtype=np.float64).reshape(g["basis_shape"])


def trace_from_feature(f: dict) -> float:
    """fp64 tr(X^T X) = sum(x*x) over the fp64 cast of the fp32 decode —
    the exact Bilge _pair_job convention, computed once at extract time."""
    return float(f["trace"]["trXX"])


def read_attention_weight(ckpt: Ckpt, name: str) -> np.ndarray:
    """Raw weight bytes from the blob store (fp32 decode). Only used by the
    dry-run / fixture checks; scorers prefer the feature store."""
    view, _meta = blobs.open_tensor(ckpt.repo, ckpt.revision, name)
    return blobs.decode_f32(view)


# ---------------------------------------------------------------------------
# Pair-tensor cosine from stored fp64 trace terms (Bilge-verified algebra)
# ---------------------------------------------------------------------------


# NOTE: pair-tensor cosine / rho / eta live in witness.py (PairCache +
# score_triple), implemented directly against the Bilge
# run_witness_overlap.py main() loop algebra, where per-tensor trace terms
# are in scope. They are fixture-verified in verify_fixtures.py check A
# (port-vs-Bilge formula deviation: exactly 0.0).


# ---------------------------------------------------------------------------
# Bootstrap CI (GOAL §6: B >= 1000, seeded)
# ---------------------------------------------------------------------------

BOOTSTRAP_B = 1000
BOOTSTRAP_SEED = 20251229


def bootstrap_ci(
    values: list[float],
    stat_fn=np.mean,
    b: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Percentile bootstrap 95% CI on stat_fn(values). Deterministic seed."""
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if arr.size == 0:
        return {"point": None, "lo": None, "hi": None, "n": 0, "B": b, "seed": seed}
    rng = np.random.default_rng(seed)
    point = float(stat_fn(arr))
    if arr.size == 1:
        return {"point": point, "lo": point, "hi": point, "n": 1, "B": b, "seed": seed}
    idx = rng.integers(0, arr.size, size=(b, arr.size))
    samples = stat_fn(arr[idx], axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {
        "point": point,
        "lo": float(lo),
        "hi": float(hi),
        "n": int(arr.size),
        "B": b,
        "seed": seed,
    }


def write_report(name: str, payload: dict) -> Path:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    p = REPORT_ROOT / name
    p.write_text(json.dumps(payload, indent=2, default=float) + "\n")
    return p
