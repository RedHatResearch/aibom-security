"""Shared machinery for the Wave-2 light probes (Pangu case).

Reuses the wave1/extract/blobs.py reader (owned by the extract node; imported
read-only) for safetensors header parsing and memmap tensor access, and adds:

  * availability tracking for the still-downloading subject — sparse extents
    via SEEK_DATA/SEEK_HOLE for in-progress ranged shards, .windows.json
    sidecars for completed ranged shards (never treat holes as zero data),
  * a consistency gate against the Wave-0 sweep.json Range-GET hash table,
  * per-window sha256 verification of completed ranged shards against their
    sidecars,
  * token-string (never token-ID) embedding-alignment helpers, including a
    minimal SentencePiece proto parser (copied verbatim from wave0/sweep.py),
  * a compact exact bf16 exponent/sign histogram.

Probes must be re-runnable: nothing here caches derived results across runs
(header fetches are cached by blobs.py in <shard>.header.json, keyed by
revision, which is safe).
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import struct
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

WAVE2_DIR = Path(__file__).resolve().parent
REPO_ROOT = WAVE2_DIR.parents[2]
STORE = REPO_ROOT / ".scratch/pangu/store"
BLOB_ROOT = STORE / "blobs"
SWEEP_PATH = STORE / "reports/sweep.json"
LEDGER_PATH = STORE / "ledger/fetch_ledger.jsonl"
PLAN_CORE_PATH = REPO_ROOT / ".scratch/pangu/wave1/plan_subject_ranged_core.json"
WAVE0_INDEX = {
    "subject": REPO_ROOT / ".scratch/pangu/wave0/pangu_index.json",
    "reference": REPO_ROOT / ".scratch/pangu/wave0/qwen_index.json",
}

sys.path.insert(0, str(REPO_ROOT / ".scratch/pangu/wave1/extract"))
import blobs  # noqa: E402  (wave1 reader; owned by the extract node, reused read-only)

SUBJECT = ("IntervitensInc/pangu-pro-moe-model", "de0cda650ed01675fbe689f9a525b6a8767981d5")
REFERENCE = ("Qwen/Qwen2.5-14B", "97e1e76335b7017d8f67c08a19d103c0504298c9")

BIAS_ROLES = ("attn_q_bias", "attn_k_bias", "attn_v_bias", "attn_o_bias")
NORM_ROLES = ("input_layernorm", "post_attention_layernorm", "final_norm")

# Safety margin subtracted from the last sparse extent of an in-progress ranged
# shard: pwrite granularity is ~1 MiB but the FS may round the data frontier up
# to a block boundary, and bytes just below the frontier must never be read as
# hole-zeros. 64 KiB is conservative and only delays availability by seconds.
IN_PROGRESS_TAIL_MARGIN = 65536

CODE_VERSION = "wave2-probe-1"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_json(path: Path):
    return json.loads(Path(path).read_text())


def load_sweep() -> dict:
    return load_json(SWEEP_PATH)


# ---------------- availability of (possibly sparse) shards ----------------


def sparse_extents(path: Path) -> list[tuple[int, int]]:
    """Readable data extents of a sparse file via SEEK_DATA/SEEK_HOLE."""
    size = os.path.getsize(path)
    out: list[tuple[int, int]] = []
    fd = os.open(str(path), os.O_RDONLY)
    try:
        pos = 0
        while pos < size:
            try:
                d = os.lseek(fd, pos, os.SEEK_DATA)
            except OSError:
                break  # no more data
            if d >= size:
                break
            h = os.lseek(fd, d, os.SEEK_HOLE)
            if h <= d:
                h = size
            out.append((d, min(h, size)))
            pos = out[-1][1]
    finally:
        os.close(fd)
    return out


_declared_windows: dict[str, list[tuple[int, int]]] | None = None


def declared_windows(shard_name: str) -> list[tuple[int, int]] | None:
    """Byte windows the fetch plan intends to download for one subject shard
    (from plan_subject_ranged_core.json). None when unknown."""
    global _declared_windows
    if _declared_windows is None:
        _declared_windows = {}
        try:
            plan = load_json(PLAN_CORE_PATH)[0]
            for f in plan.get("files", []):
                if f.get("ranges"):
                    _declared_windows[f["name"]] = [(int(s), int(e)) for s, e in f["ranges"]]
        except Exception:
            pass
    return _declared_windows.get(shard_name)


def _intersect(spans, wins):
    out = []
    for s, t in spans:
        for ws, we in wins:
            a, b = max(s, ws), min(t, we)
            if b > a:
                out.append((a, b))
    return out


def shard_state(path: Path) -> tuple[str, list[tuple[int, int]]]:
    """(mode, raw_spans) for one shard file.

    Modes: 'full' (complete file, header at offset 0), 'ranged-complete'
    (.windows.json sidecar present), 'ranged-inprogress' (sparse, sidecar not
    yet written), 'absent'. Raw spans are trustworthy data regions (no tail
    margin); use effective_spans() for coverage decisions.
    """
    if not path.exists():
        return "absent", []
    side = Path(str(path) + ".windows.json")
    if side.exists():
        meta = json.loads(side.read_text())
        return "ranged-complete", [(int(w["start"]), int(w["end"])) for w in meta["windows"]]
    try:
        with open(path, "rb") as f:
            blobs._read_header_bytes(f, 0)
        return "full", [(0, os.path.getsize(path))]
    except Exception:
        # zero-filled header region => ranged shard (header bytes are never
        # downloaded; the fetch window starts past them). APFS merges the
        # header hole into the first data extent, so intersect the FS extents
        # with the plan's declared windows: hole bytes must never read as data.
        ext = sparse_extents(path)
        wins = declared_windows(path.name)
        if wins:
            ext = _intersect(ext, wins)
        return "ranged-inprogress", ext


def effective_spans(mode: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if mode == "ranged-inprogress" and spans:
        return [(s, max(s, t - IN_PROGRESS_TAIL_MARGIN)) for s, t in spans]
    return spans


def span_covered(spans, begin: int, end: int) -> bool:
    return any(s <= begin and end <= t for s, t in spans)


def covered_row_prefix(mode: str, spans, begin: int, row_bytes: int, n_rows: int) -> int:
    """Max K such that rows [0, K) are readable (contiguous coverage from the
    tensor's start). Embeddings are contiguous within one window, so a prefix
    check is exact for them."""
    eff = effective_spans(mode, spans)
    for s, t in eff:
        if s <= begin < t:
            return max(0, min(n_rows, (t - begin) // row_bytes))
    return 0


class TensorStore:
    """Memmap tensor access over one checkpoint's blob dir, with availability
    tracking. Never loads a whole shard; one tensor is materialized at a time."""

    def __init__(self, repo: str, revision: str):
        self.repo, self.rev = repo, revision
        self.dir = blobs.blob_dir(repo, revision)
        self._shards: dict[str, dict] = {}

    def shard_info(self, shard: str) -> dict:
        if shard in self._shards:
            return self._shards[shard]
        path = self.dir / shard
        mode, spans = shard_state(path)
        info = {"mode": mode, "spans": spans, "path": path, "header": None, "data_start": None}
        if mode != "absent":
            try:
                header, data_start = blobs.shard_header(path, self.repo, self.rev)
                info["header"], info["data_start"] = header, data_start
            except Exception as e:  # network failure fetching a ranged header
                info["header_error"] = f"{type(e).__name__}: {e}"
        self._shards[shard] = info
        return info

    def _locate(self, name: str, shard_hint: str | None):
        candidates = [shard_hint] if shard_hint else []
        candidates += sorted(p.name for p in self.dir.glob("*.safetensors"))
        seen = set()
        for shard in candidates:
            if not shard or shard in seen:
                continue
            seen.add(shard)
            info = self.shard_info(shard)
            if info["header"] and name in info["header"]:
                e = info["header"][name]
                b, en = e["data_offsets"]
                return shard, info, info["data_start"] + b, info["data_start"] + en, e
        raise KeyError(name)

    def read(self, name: str, shard_hint: str | None = None):
        """(memmap view | None, status dict). Status 'ok' means the tensor's
        full byte span is on disk; otherwise it is skipped as unavailable."""
        hint = self.shard_info(shard_hint) if shard_hint else None
        if hint and hint["mode"] == "absent":
            return None, {
                "status": "unavailable",
                "reason": f"shard {shard_hint} not on disk yet (download pending)",
            }
        if hint and hint.get("header_error"):
            return None, {
                "status": "unavailable",
                "reason": f"shard {shard_hint} header unavailable: {hint['header_error']}",
            }
        try:
            shard, info, ab, ae, e = self._locate(name, shard_hint)
        except KeyError:
            return None, {
                "status": "unavailable",
                "reason": "tensor not found in any on-disk shard header",
            }
        if not span_covered(effective_spans(info["mode"], info["spans"]), ab, ae):
            return None, {
                "status": "unavailable",
                "reason": "bytes not yet on disk (sparse hole / outside downloaded windows)",
                "shard": shard,
                "mode": info["mode"],
            }
        dtype = blobs._DTYPES[e["dtype"]]
        view = np.memmap(info["path"], dtype=dtype, mode="r", offset=ab, shape=tuple(e["shape"]))
        st = {
            "status": "ok",
            "shard": shard,
            "mode": info["mode"],
            "dtype": e["dtype"],
            "shape": list(e["shape"]),
            "begin": ab,
            "end": ae,
            "nbytes": ae - ab,
        }
        return view, st


# ---------------- numeric helpers (sweep.json conventions) ----------------


def decode_f32(view) -> np.ndarray:
    return blobs.decode_f32(view)


def fp_stats(arr: np.ndarray) -> dict:
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": int(arr.size),
    }


def sha256_raw(view) -> str:
    return hashlib.sha256(np.ascontiguousarray(view).tobytes()).hexdigest()


def sha256_f32(view) -> str:
    return blobs.sha256_f32(view)


def gate_against_sweep(pin: dict, entry: dict) -> dict:
    """Consistency gate vs the Wave-0 Range-GET hash table: exact for hashes,
    1e-9 relative for recomputed stats (same bytes => identical hashes; stats
    drift only via float summation order)."""
    out = {
        "sha256": pin["sha256"] == entry["sha256"],
        "sha256_f32bytes": pin["sha256_f32bytes"] == entry["sha256_f32bytes"],
    }
    stats_ok = True
    for k in ("mean", "std", "min", "max"):
        a, b = entry["stats"][k], pin["stats"][k]
        if abs(a - b) > 1e-9 * max(1.0, abs(b)):
            stats_ok = False
            break
    out["stats_close"] = stats_ok
    out["pass"] = bool(out["sha256"] and out["sha256_f32bytes"] and stats_ok)
    return out


def cosine_rows(a32: np.ndarray, b32: np.ndarray):
    """Rowwise cosine in fp64; None where either row has zero norm."""
    a = a32.astype(np.float64)
    b = b32.astype(np.float64)
    num = np.einsum("ij,ij->i", a, b)
    na = np.sqrt(np.einsum("ij,ij->i", a, a))
    nb = np.sqrt(np.einsum("ij,ij->i", b, b))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where((na > 0) & (nb > 0), num / (na * nb), np.nan)
    return out


def cosine_pair(a32: np.ndarray, b32: np.ndarray):
    a = a32.astype(np.float64).ravel()
    b = b32.astype(np.float64).ravel()
    na, nb = float(np.dot(a, a)), float(np.dot(b, b))
    if na == 0.0 or nb == 0.0:
        return None
    return float(np.dot(a, b)) / (na**0.5 * nb**0.5)


# ---------------- ranged-shard window verification ----------------


def verify_ranged_windows(store: TensorStore) -> dict:
    """For every ranged-complete shard: recompute each window's sha256 from
    disk and compare with the .windows.json sidecar (full-file sha256 is not
    computable on a sparse copy)."""
    out: dict[str, dict] = {}
    for path in sorted(store.dir.glob("*.safetensors")):
        side = Path(str(path) + ".windows.json")
        if not side.exists():
            continue
        meta = json.loads(side.read_text())
        rec = {
            "size": meta.get("size"),
            "n_windows": len(meta.get("windows", [])),
            "windows": [],
            "all_match": True,
        }
        for w in meta.get("windows", []):
            h = hashlib.sha256()
            got = 0
            with open(path, "rb") as f:
                f.seek(w["start"])
                remaining = w["end"] - w["start"]
                while remaining > 0:
                    chunk = f.read(min(1 << 23, remaining))
                    if not chunk:
                        break
                    h.update(chunk)
                    got += len(chunk)
                    remaining -= len(chunk)
            ok = got == w["end"] - w["start"] and h.hexdigest() == w["sha256"]
            rec["windows"].append(
                {
                    "start": w["start"],
                    "end": w["end"],
                    "bytes": w.get("bytes"),
                    "sha256_match": bool(ok),
                }
            )
            rec["all_match"] = rec["all_match"] and ok
        out[path.name] = rec
    return out


def ledger_verify() -> dict:
    """{(repo, file): {verify, sha256_ok, mode}} from the fetch ledger."""
    out: dict = {}
    if not LEDGER_PATH.exists():
        return out
    for line in LEDGER_PATH.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[(d.get("repo"), d.get("file"))] = {
            "verify": d.get("verify"),
            "sha256_ok": d.get("sha256_ok"),
            "mode": d.get("mode"),
        }
    return out


# ---------------- small-file fetch (tokenizer etc.) ----------------


def hf_get_bytes(repo: str, rev: str, name: str, timeout=(30, 300)) -> bytes:
    import requests

    url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
    headers = {"User-Agent": "pangu-wave2-probe/1.0"}
    try:
        headers["Authorization"] = f"Bearer {blobs._hf_token()}"
    except Exception:
        pass
    with requests.get(url, headers=headers, timeout=timeout, allow_redirects=True) as r:
        r.raise_for_status()
        return r.content


def ensure_small_file(
    repo: str, rev: str, name: str, expected_sha256: str | None = None
) -> tuple[Path, str]:
    """Return (path, how). Downloads + sha256-verifies the file into the blob
    dir if not present (the fetch chain will later skip and re-verify it)."""
    dest = blobs.blob_dir(repo, rev) / name
    if dest.exists() and dest.stat().st_size > 0:
        return dest, "already-present"
    data = hf_get_bytes(repo, rev, name)
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise RuntimeError(f"{name}: fetched sha256 {digest} != plan pin {expected_sha256}")
    dest.write_bytes(data)
    return dest, "fetched"


# ---------------- tokenizers (token-string alignment, never token-ID) ----------------


# Minimal protobuf parse of sentencepiece.ModelProto — copied verbatim from
# wave0/sweep.py (field 1 = repeated SentencePiece {1: piece str, 2: score
# fixed32, 3: type enum}).
def parse_spm_pieces(raw: bytes) -> list[dict]:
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


def spm_token_map(model_path: Path) -> tuple[dict, int, int]:
    """{piece string: row id} with piece order = id (SentencePiece convention;
    config_vocab_size == piece count == embed rows is cross-checked by the
    caller). Returns (map, n_pieces, n_duplicate_strings)."""
    pieces = parse_spm_pieces(Path(model_path).read_bytes())
    m: dict[str, int] = {}
    dups = 0
    for i, p in enumerate(pieces):
        if p["piece"] in m:
            dups += 1
            continue
        m[p["piece"]] = i
    return m, len(pieces), dups


def qwen_token_map(ref_dir: Path) -> tuple[dict, dict]:
    """{token string: row id} from tokenizer.json (BPE vocab + added_tokens),
    cross-checked against vocab.json. Returns (map, crosscheck)."""
    tok = json.loads((ref_dir / "tokenizer.json").read_text())
    vocab = tok["model"]["vocab"]
    if isinstance(vocab, list):  # defensive: pair-list form
        vocab = {s: i for s, i in vocab}
    m = dict(vocab)
    added = 0
    for t in tok.get("added_tokens", []):
        if t["content"] in m:
            continue
        m[t["content"]] = t["id"]
        added += 1
    vj = json.loads((ref_dir / "vocab.json").read_text())
    crosscheck = {
        "vocab_json_entries": len(vj),
        "tokenizer_json_bpe_vocab_entries": len(vocab),
        "added_tokens_appended": added,
        "vocab_json_keys_subset_of_map": set(vj) <= set(m),
        "map_ids_match_vocab_json": all(m.get(k) == v for k, v in vj.items()),
    }
    return m, crosscheck


# ---------------- exact bf16 histogram + packing ----------------


def hist_block(u16: np.ndarray) -> np.ndarray:
    """(rows, dims) uint16 view of bf16 -> (dims, 512) counts of
    bin = biased_exponent(bits 14..7) * 2 + sign(bit 15). Exact, no decode."""
    exp = (u16 >> np.uint16(7)) & np.uint16(0xFF)
    sign = (u16 >> np.uint16(15)) & np.uint16(1)
    idx = (exp * np.uint16(2) + sign).astype(np.uint32)
    dims = u16.shape[1]
    off = (np.arange(dims, dtype=np.uint32) * np.uint32(512)).reshape(1, dims)
    flat = (idx + off).reshape(-1)
    return np.bincount(flat, minlength=dims * 512).reshape(dims, 512).astype(np.uint64)


def embed_stats(view, rows: int, block_rows: int = 1024) -> dict:
    """Stream rows [0, rows): exact bf16 exponent/sign histogram per dim
    (512 bins/dim) + per-dim mean/std accumulated in fp64 + full-matrix
    sha256 over raw little-endian bytes. Memmap block reads; never
    whole-matrix."""
    dims = int(view.shape[1])
    hist = np.zeros((dims, 512), dtype=np.uint64)
    total = np.zeros(dims, dtype=np.float64)
    total_sq = np.zeros(dims, dtype=np.float64)
    hsh = hashlib.sha256()
    for r0 in range(0, rows, block_rows):
        r1 = min(r0 + block_rows, rows)
        raw = np.ascontiguousarray(view[r0:r1])
        hsh.update(raw.tobytes())
        u16 = raw.view(np.uint16)
        hist += hist_block(u16)
        b64 = raw.astype(np.float32).astype(np.float64)
        total += b64.sum(axis=0)
        total_sq += np.einsum("ij,ij->j", b64, b64)
    n = max(rows, 1)
    mean = total / n
    var = np.maximum(total_sq / n - mean * mean, 0.0)
    return {
        "hist": hist,
        "mean": mean,
        "std": np.sqrt(var),
        "n": rows,
        "sha256_raw": hsh.hexdigest(),
    }


def sha256_gather_rows(view, row_ids: np.ndarray, block: int = 1024) -> str:
    """sha256 over raw bf16 bytes of the given rows, in the given order."""
    h = hashlib.sha256()
    for r0 in range(0, len(row_ids), block):
        h.update(np.ascontiguousarray(view[row_ids[r0 : r0 + block]]).tobytes())
    return h.hexdigest()


def aligned_cosines(
    view_s, view_r, s_ids: np.ndarray, r_ids: np.ndarray, block: int = 1024
) -> np.ndarray:
    """Rowwise cosine over aligned token-string pairs, streamed in blocks."""
    out = np.empty(len(s_ids), dtype=np.float64)
    for i0 in range(0, len(s_ids), block):
        i1 = min(i0 + block, len(s_ids))
        a = view_s[s_ids[i0:i1]].astype(np.float32).astype(np.float64)
        b = view_r[r_ids[i0:i1]].astype(np.float32).astype(np.float64)
        num = np.einsum("ij,ij->i", a, b)
        na = np.sqrt(np.einsum("ij,ij->i", a, a))
        nb = np.sqrt(np.einsum("ij,ij->i", b, b))
        with np.errstate(divide="ignore", invalid="ignore"):
            out[i0:i1] = np.where((na > 0) & (nb > 0), num / (na * nb), np.nan)
    return out


def cos_summary(cos: np.ndarray) -> dict:
    c = cos[np.isfinite(cos)]
    if c.size == 0:
        return {"n": 0}
    return {
        "n": int(c.size),
        "min": float(c.min()),
        "p1": float(np.quantile(c, 0.01)),
        "median": float(np.median(c)),
        "p99": float(np.quantile(c, 0.99)),
        "max": float(c.max()),
        "mean": float(c.mean()),
        "n_gt_0.99": int((c > 0.99).sum()),
        "n_gt_0.9": int((c > 0.9).sum()),
        "n_gt_0.5": int((c > 0.5).sum()),
    }


def pack_u32(a) -> str:
    return base64.b64encode(
        gzip.compress(np.ascontiguousarray(np.asarray(a, dtype="<u4")).tobytes(), 6)
    ).decode("ascii")


def pack_f32(a) -> str:
    return base64.b64encode(
        gzip.compress(np.ascontiguousarray(np.asarray(a, dtype="<f4")).tobytes(), 6)
    ).decode("ascii")


# ---------------- report scaffolding ----------------


def layer_of(name: str):
    import re

    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def build_coverage(store: TensorStore, rows: dict) -> dict:
    """Which shards/layers are on disk for one side, from probed rows."""
    shards = {}
    for shard, info in sorted(store._shards.items()):
        rec = {"mode": info["mode"], "path": str(info["path"].relative_to(REPO_ROOT))}
        if info["mode"] != "absent":
            rec["size"] = os.path.getsize(info["path"])
            rec["data_bytes_on_disk"] = sum(t - s for s, t in info["spans"])
            if info["mode"] == "ranged-inprogress":
                rec["tail_margin_bytes"] = IN_PROGRESS_TAIL_MARGIN
        if "header_error" in info:
            rec["header_error"] = info["header_error"]
        shards[shard] = rec
    per_layer: dict[int, dict] = defaultdict(lambda: {"ok": 0, "unavailable": 0})
    nonlayered = {}
    for name, e in rows.items():
        L = layer_of(name)
        if L is None:
            nonlayered[name] = e["status"]
        else:
            per_layer[L]["ok" if e["status"] == "ok" else "unavailable"] += 1
    return {
        "shards": shards,
        "layers_all_ok": sorted(L for L, c in per_layer.items() if c["unavailable"] == 0),
        "layers_partial": sorted(L for L, c in per_layer.items() if c["unavailable"] and c["ok"]),
        "layers_absent": sorted(L for L, c in per_layer.items() if c["ok"] == 0),
        "nonlayered_tensors": nonlayered,
    }


def report_header(node: str, task: str) -> dict:
    return {
        "node": node,
        "task": task,
        "generated_utc": utcnow(),
        "code_version": CODE_VERSION,
        "inputs": {
            "subject": {"repo": SUBJECT[0], "revision": SUBJECT[1]},
            "reference": {"repo": REFERENCE[0], "revision": REFERENCE[1]},
            "sweep_report": ".scratch/pangu/store/reports/sweep.json",
            "blob_reader": ".scratch/pangu/wave1/extract/blobs.py (owned by wave1 extract node; reused read-only)",
            "scripts": [
                ".scratch/pangu/wave2/probe_common.py",
                f".scratch/pangu/wave2/{Path(__file__).name}",
            ],
        },
        "tool_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
    }


def probe_tensors(
    sweep: dict, roles: tuple, sides: dict[str, TensorStore]
) -> tuple[dict, dict, dict]:
    """Read every pinned tensor of `roles` on both sides, gate against sweep.

    Returns (rows, gate_summary, per_side_available)."""
    pins = sweep["bias_norm_reads"]["per_tensor"]
    rows = {"subject": {}, "reference": {}}
    gate = {"tensors_compared": 0, "hash_mismatches": 0, "stats_mismatches": 0}
    for side in ("subject", "reference"):
        store = sides[side]
        log(
            f"--- {side}: probing {sum(1 for p in pins[side].values() if p['role'] in roles)} tensors ---"
        )
        for name in sorted(pins[side]):
            pin = pins[side][name]
            if pin["role"] not in roles:
                continue
            entry = {
                "role": pin["role"],
                "shard": pin["shard"],
                "dtype": pin["dtype"],
                "shape": pin["shape"],
                "nbytes": pin["nbytes"],
            }
            view, st = store.read(name, pin["shard"])
            entry["status"] = st["status"]
            if st["status"] == "ok":
                for k in ("shard", "mode"):
                    entry[k] = st[k]
                arr = decode_f32(view)
                entry["sha256"] = sha256_raw(view)
                entry["sha256_f32bytes"] = hashlib.sha256(arr.tobytes()).hexdigest()
                entry["stats"] = fp_stats(arr)
                g = gate_against_sweep(pin, entry)
                entry["sweep_gate_pass"] = g["pass"]
                gate["tensors_compared"] += 1
                if not (g["sha256"] and g["sha256_f32bytes"]):
                    gate["hash_mismatches"] += 1
                    entry["status"] = "failed-consistency-gate"
                    entry["sweep_gate"] = g
                    log(f"  GATE FAIL {name}: hashes disagree with sweep.json")
                elif not g["stats_close"]:
                    gate["stats_mismatches"] += 1
                    entry["sweep_gate"] = g
            else:
                entry["reason"] = st.get("reason")
            rows[side][name] = entry
            del view
    return rows, gate, {s: sum(1 for e in rows[s].values() if e["status"] == "ok") for s in rows}
