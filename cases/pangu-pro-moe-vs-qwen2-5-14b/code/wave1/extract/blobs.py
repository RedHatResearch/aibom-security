"""Reader for the Pangu case blob store (.scratch/pangu/store/blobs/).

Given (repo, revision, tensor name) this opens the right safetensors file —
full or sparse-with-windows — and returns a memmap-backed numpy view of the
tensor. bf16 stays in its native dtype (ml_dtypes.bfloat16); the fp32/fp64
cast happens at the use site, exactly like the Bilge `_fast_lib.read_tensor`
contract (native decode, then exact cast; bf16->fp32 is exact so every
downstream statistic is unchanged).

Layout per .scratch/pangu/wave1/fetch_tool.py:
- blobs/<org>__<short>__<rev>/<file>            full or sparse-ranged safetensors
- blobs/<org>__<short>__<rev>/<file>.windows.json  sidecar for ranged files:
  {"size", "windows": [{"start","end","sha256","bytes"}]}
- <file>.incomplete / <file>.chunks.journal     still downloading — NOT readable

Sparse-ranged files are ftruncate-preallocated: byte ranges outside the
downloaded windows read as zeros and must NEVER be surfaced as tensor data.
Every tensor is validated against its shard header offsets AND against the
windows sidecar — a tensor whose byte span is not fully inside a downloaded
window is refused, not zero-filled.

Ranged shards start their first window at the data region (the safetensors
header itself is a sparse hole — wave1 ranged plans start windows at
`8 + header_len`), so their headers cannot be read from the file. Headers
for such shards are fetched once via two tiny Range-GETs (same convention as
wave0 sweep / wave1 build_plan) and cached persistently next to the shard as
<file>.header.json — never /tmp.

Self-test: `python blobs.py selftest` re-derives sha256(decoded fp32 bytes)
for tensors whose hashes are pinned in .scratch/pangu/store/reports/sweep.json
(bias/norm roles read over HTTP by wave0-3 with the identical decode).
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

import ml_dtypes
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
BLOB_ROOT = REPO_ROOT / ".scratch/pangu/store/blobs"
SWEEP_PATH = REPO_ROOT / ".scratch/pangu/store/reports/sweep.json"

_DTYPES = {
    "BF16": ml_dtypes.bfloat16,
    "F16": np.float16,
    "F32": np.float32,
    "F64": np.float64,
    "F8_E4M3": ml_dtypes.float8_e4m3fn,
    "F8_E5M2": ml_dtypes.float8_e5m2,
}


def blob_dir(repo: str, revision: str) -> Path:
    """blobs/<org>__<short>__<rev> — matches fetch_tool.dest_path()."""
    org = repo.split("/")[0] if "/" in repo else "_"
    short = repo.split("/")[-1]
    return BLOB_ROOT / f"{org}__{short}__{revision}"


def repo_of(dirname: str) -> tuple[str, str]:
    """Inverse of blob_dir(): dirname -> (repo, revision)."""
    org, short, rev = dirname.split("__", 2)
    repo = short if org == "_" else f"{org}/{short}"
    return repo, rev


def _read_header_bytes(f, start: int) -> tuple[dict, int]:
    """Parse a safetensors header located at byte offset `start` of file f."""
    f.seek(start)
    (n,) = struct.unpack("<Q", f.read(8))
    if n <= 0 or n > 100 * 2**20:
        raise ValueError(f"implausible safetensors header length {n}")
    header = json.loads(f.read(n))
    return header, start + 8 + n


def _hf_token() -> str:
    return os.environ.get("HF_TOKEN") or (Path.home() / ".hf_token").read_text().strip()


def _fetch_header_http(repo: str, revision: str, shard: str) -> tuple[dict, int]:
    """Two Range-GETs: 8-byte length prefix, then the header JSON."""
    import requests

    url = f"https://huggingface.co/{repo}/resolve/{revision}/{shard}"
    sess = requests.Session()
    sess.headers["Authorization"] = f"Bearer {_hf_token()}"
    sess.headers["User-Agent"] = "pangu-lineage-extract/1.0"
    with sess.get(url, headers={"Range": "bytes=0-7"}, timeout=(30, 120)) as r:
        r.raise_for_status()
        (n,) = struct.unpack("<Q", r.content)
    with sess.get(url, headers={"Range": f"bytes=8-{8 + n - 1}"}, timeout=(30, 120)) as r:
        r.raise_for_status()
        header = json.loads(r.content)
    return header, 8 + n


def shard_header(path: Path, repo: str, revision: str) -> tuple[dict, int]:
    """(header_dict, data_start) for one shard file.

    Full shards: parsed straight from the file. Ranged (sparse) shards: the
    header bytes are a hole, so serve from the persistent cache
    `<file>.header.json`, fetching via Range-GET on first need."""
    try:
        with open(path, "rb") as f:
            return _read_header_bytes(f, 0)
    except (ValueError, json.JSONDecodeError, struct.error, KeyError):
        pass  # sparse hole (zeros) or truncated header -> ranged shard
    cache = Path(str(path) + ".header.json")
    if cache.exists():
        doc = json.loads(cache.read_text())
        if doc.get("revision") == revision:
            return doc["header"], doc["data_start"]
    header, data_start = _fetch_header_http(repo, revision, path.name)
    cache.write_text(
        json.dumps(
            {
                "repo": repo,
                "revision": revision,
                "file": path.name,
                "data_start": data_start,
                "fetched_utc": datetime.now(timezone.utc).isoformat(),
                "note": "safetensors header fetched via Range-GET; on-disk bytes are a sparse hole for ranged shards",
                "header": header,
            }
        )
    )
    return header, data_start


def _windows_of(path: Path) -> list[tuple[int, int]] | None:
    sidecar = Path(str(path) + ".windows.json")
    if not sidecar.exists():
        return None
    meta = json.loads(sidecar.read_text())
    return [(w["start"], w["end"]) for w in meta["windows"]]


def _span_inside_windows(begin: int, end: int, windows) -> bool:
    return any(s <= begin and end <= t for s, t in windows)


def open_tensor(repo: str, revision: str, tensor_name: str) -> tuple[np.ndarray, dict]:
    """Return (memmap-backed native-dtype view, meta) for one tensor.

    meta = {"path", "shard", "dtype" (str), "shape", "begin", "end", "mode",
            "windows" (list, ranged files only)}.

    Raises FileNotFoundError if the tensor is missing, or RuntimeError if the
    tensor's bytes fall outside the downloaded windows of a ranged (sparse)
    file — data outside windows is unreadable, not zero.
    """
    bdir = blob_dir(repo, revision)
    if not bdir.is_dir():
        raise FileNotFoundError(f"no blob dir for {repo}@{revision}: {bdir}")

    target = None
    for p in sorted(bdir.glob("*.safetensors")):
        header, data_start = shard_header(p, repo, revision)
        if tensor_name in header:
            target = (p, header, data_start)
            break
    if target is None:
        raise FileNotFoundError(f"tensor {tensor_name!r} not in any complete shard of {bdir}")
    path, header, data_start = target
    info = header[tensor_name]
    dtype = _DTYPES[info["dtype"]]
    shape = tuple(info["shape"])
    b, e = info["data_offsets"]
    abs_begin, abs_end = data_start + b, data_start + e
    nbytes = abs_end - abs_begin
    if nbytes != int(np.prod(shape)) * np.dtype(dtype).itemsize:
        raise RuntimeError(f"{tensor_name}: byte span {nbytes} != shape/dtype size")

    windows = _windows_of(path)
    if windows is not None and not _span_inside_windows(abs_begin, abs_end, windows):
        raise RuntimeError(
            f"{tensor_name}: span [{abs_begin},{abs_end}) outside downloaded "
            f"windows of ranged file {path.name} — sparse hole, refusing to read"
        )

    mm = np.memmap(path, dtype=dtype, mode="r", offset=abs_begin, shape=shape)
    out_meta = {
        "path": str(path.relative_to(REPO_ROOT)),
        "shard": path.name,
        "dtype": info["dtype"],
        "shape": list(shape),
        "begin": abs_begin,
        "end": abs_end,
        "mode": "ranged" if windows else "full",
    }
    if windows:
        out_meta["windows"] = windows
    return mm, out_meta


def tensor_names(repo: str, revision: str) -> list[str]:
    """All tensor names across the completed shards of one checkpoint."""
    bdir = blob_dir(repo, revision)
    names: list[str] = []
    for p in sorted(bdir.glob("*.safetensors")):
        header, _ = shard_header(p, repo, revision)
        names.extend(n for n in header if n != "__metadata__")
    return names


def decode_f32(view: np.ndarray) -> np.ndarray:
    """Native-dtype view -> fp32 array (exact for bf16/fp16/fp32)."""
    return np.asarray(view).astype(np.float32)


def sha256_f32(view: np.ndarray) -> str:
    """sha256 over the decoded fp32 little-endian bytes (sweep.json convention)."""
    a = decode_f32(view)
    return hashlib.sha256(a.tobytes()).hexdigest()


# ---------------- self-test against sweep.json pins ----------------

SELFTEST_TENSORS = [
    # (side key in sweep bias_norm_reads.per_tensor, tensor name)
    ("reference", "model.layers.0.self_attn.q_proj.bias"),
    ("reference", "model.layers.2.self_attn.k_proj.bias"),
    ("reference", "model.layers.3.post_attention_layernorm.weight"),
]


def selftest() -> int:
    sweep = json.loads(SWEEP_PATH.read_text())
    pins = sweep["bias_norm_reads"]["per_tensor"]
    qwen_repo = "Qwen/Qwen2.5-14B"
    qwen_rev = "97e1e76335b7017d8f67c08a19d103c0504298c9"
    n_ok = 0
    for side, name in SELFTEST_TENSORS:
        expected = pins[side][name]["sha256_f32bytes"]
        view, meta = open_tensor(qwen_repo, qwen_rev, name)
        actual = sha256_f32(view)
        ok = actual == expected
        n_ok += ok
        print(
            f"[{'OK' if ok else 'FAIL'}] {name}: {actual} "
            f"(expected {expected}) mode={meta['mode']} dtype={meta['dtype']}"
        )
    print(f"selftest: {n_ok}/{len(SELFTEST_TENSORS)} hashes match sweep.json")
    return 0 if n_ok == len(SELFTEST_TENSORS) else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        sys.exit(selftest())
    print("usage: blobs.py selftest")
