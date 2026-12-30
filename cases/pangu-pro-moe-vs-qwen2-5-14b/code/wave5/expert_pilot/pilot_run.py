"""Wave-5 pilot runner: score each blinded fixture tag with the full pipeline
(JL sketch d=256 -> top-100 shortlist -> exact fp64 rescore -> triplet stats),
writing blind scores to pilot_scores_blind.json. No labels read here.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core as C  # noqa: E402

SEED = 20261230


class NpyLoader:
    """Parent/child loaders backed by the fixture .npy files of one tag."""

    def __init__(self, tag: str):
        self.tag = tag
        self.fixdir = HERE / "fixtures"

    def _path(self, side: str, role: str) -> Path:
        # roles: gate/up -> [*, H] rows; down -> [H, *] columns
        return self.fixdir / f"{self.tag}_{side}_{role}.npy"

    def parent(self, repo, rev, layer, role):
        return np.load(self._path("parent", role))

    def child(self, repo, rev, layer, role):
        return np.load(self._path("child", role))


def main() -> None:
    tags = [f"F{i}" for i in range(7)]
    out = {}
    for tag in tags:
        ld = NpyLoader(tag)
        rng = np.random.default_rng(SEED)
        t0 = time.time()
        res = C.run_layer(
            None,
            None,
            None,
            None,
            0,
            rng,
            parent_loader=ld.parent,
            child_loader=ld.child,
        )
        res["tag"] = tag
        res["wall_s"] = round(time.time() - t0, 1)
        out[tag] = res
        print(
            tag,
            "gate_med=%.4f trip999=%d upmed=%.4f (%.0fs)"
            % (
                res["gate"]["gate_cos_median"],
                res["gate"]["triplet_all_ge_999"],
                res["up_at_slot_median"],
                res["wall_s"],
            ),
        )
        sys.stdout.flush()
    (HERE / "pilot_scores_blind.json").write_text(json.dumps(out, indent=1))
    print("blind scores written")


if __name__ == "__main__":
    main()
