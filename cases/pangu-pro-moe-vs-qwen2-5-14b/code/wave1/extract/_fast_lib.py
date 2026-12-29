"""Streaming safetensors + worker plumbing for the optimized Bilge runners.

Numerics contract: tensors are read from the local HF cache as raw bytes,
decoded to their native dtype (ml_dtypes bfloat16 for BF16), and cast to
fp32 — exactly what smokes/_lib/hub.load_tensors does via torch
``.to(dtype=torch.float32)``; bf16->fp32 and fp16->fp32 casts are exact, so
every downstream statistic is unchanged. Only I/O and linear algebra are
optimized; scoring math stays in the smokes.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import threading
import time
from pathlib import Path

import ml_dtypes
import numpy as np

_DTYPES = {
    "BF16": ml_dtypes.bfloat16,
    "F16": np.float16,
    "F32": np.float32,
    "F64": np.float64,
    "F8_E4M3": ml_dtypes.float8_e4m3fn,
    "F8_E5M2": ml_dtypes.float8_e5m2,
}


def snapshot_dir(repo_id: str) -> Path:
    """Local snapshot path (downloads/resumes *.safetensors + index only)."""
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(repo_id, allow_patterns=["*.safetensors", "model.safetensors.index.json"])
    )


def _read_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    return header, 8 + n


def tensor_index(snap: Path) -> dict:
    """name -> (path, dtype, shape, byte_begin, byte_end) across all shards."""
    out: dict[str, tuple] = {}
    for p in sorted(snap.glob("*.safetensors")):
        header, data_start = _read_header(p)
        for name, info in header.items():
            if name == "__metadata__":
                continue
            b, e = info["data_offsets"]
            out[name] = (
                p,
                _DTYPES[info["dtype"]],
                tuple(info["shape"]),
                data_start + b,
                data_start + e,
            )
    return out


def read_tensor(entry: tuple) -> np.ndarray:
    """One tensor as fp32 (native decode, then exact cast), never a full model."""
    path, dtype, shape, begin, end = entry
    with open(path, "rb") as f:
        f.seek(begin)
        raw = f.read(end - begin)
    return np.frombuffer(raw, dtype=dtype).reshape(shape).astype(np.float32)


# --- peak-RSS sampler (parent process; sums RSS of the process set) -------

_current_pids: list[int] = [os.getpid()]


def register_pids(pids: list[int]) -> None:
    _current_pids.extend(pids)


def start_peak_sampler() -> list[float]:
    """Start a daemon thread sampling total RSS (GB) of the tracked pids."""
    peak = [0.0]

    def loop() -> None:
        while True:
            time.sleep(1.0)
            pids = [str(p) for p in dict.fromkeys(_current_pids)]
            if not pids:
                continue
            try:
                out = subprocess.run(
                    ["ps", "-o", "rss=", "-p", ",".join(pids)],
                    capture_output=True,
                    text=True,
                ).stdout
                vals = [int(x) for x in out.split()]
                if vals:
                    peak[0] = max(peak[0], sum(vals) / 1048576.0)
            except Exception:
                pass

    threading.Thread(target=loop, daemon=True).start()
    return peak
