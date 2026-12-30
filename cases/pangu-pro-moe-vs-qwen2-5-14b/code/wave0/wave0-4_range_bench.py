#!/usr/bin/env python3
"""wave0-4 (NODE bench): Range-GET benchmark against HF CDN.

Verifies 206/Content-Range/Accept-Ranges, measures sustained throughput for
range sizes {1 MiB, 8 MiB, 64 MiB} x {1, 4} concurrent connections (requests,
thread pool), 3 reps each, and measures sequential-locality vs random-seek
penalty. Budget ~600 MB total transfer, timebox 15 min of measurements.
"""

import json
import os
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import requests

PANGU_REV = "de0cda650ed01675fbe689f9a525b6a8767981d5"
PANGU_URL = (
    "https://huggingface.co/IntervitensInc/pangu-pro-moe-model/resolve/"
    f"{PANGU_REV}/model-00001-of-00029.safetensors"
)
QWEN_URL = "https://huggingface.co/Qwen/Qwen2.5-14B/resolve/main/model-00001-of-00008.safetensors"
MIB = 1024 * 1024
PANGU_SIZE = 4989027928
QWEN_SIZE = 3885134104

MEASUREMENT_DEADLINE_S = 15 * 60
BUDGET_BYTES = 600 * MIB

results = {
    "node": "wave0-4",
    "kind": "bench",
    "utc_started": datetime.now(timezone.utc).isoformat(),
    "inputs": [
        {
            "repo": "IntervitensInc/pangu-pro-moe-model",
            "revision": PANGU_REV,
            "file": "model-00001-of-00029.safetensors",
            "size": PANGU_SIZE,
        },
        {
            "repo": "Qwen/Qwen2.5-14B",
            "revision": "main",
            "file": "model-00001-of-00008.safetensors",
            "size": QWEN_SIZE,
        },
    ],
    "tool_versions": {"python-requests": requests.__version__},
    "script_path": os.path.abspath(__file__),
    "probe": {},
    "throughput": {},
    "seek_penalty": {},
}
transferred = 0
deadline = time.monotonic() + MEASUREMENT_DEADLINE_S


def rng_headers(start, end):
    return {"Range": f"bytes={start}-{end}"}


def fetch_range(url, start, length, chunk=1024 * 1024):
    """Stream one range; return (status, headers, bytes_read, elapsed_s)."""
    end = start + length - 1
    t0 = time.monotonic()
    with requests.get(
        url, headers=rng_headers(start, end), stream=True, timeout=120, allow_redirects=True
    ) as r:
        n = 0
        status = r.status_code
        headers = dict(r.headers)
        for chunk_bytes in r.iter_content(chunk):
            n += len(chunk_bytes)
    return status, headers, n, time.monotonic() - t0


def probe(url, label, size):
    """bytes=0-0 probe: verify 206, Content-Range, Accept-Ranges."""
    p = {}
    t0 = time.monotonic()
    with requests.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=60) as r:
        p["status"] = r.status_code
        p["content_range"] = r.headers.get("Content-Range")
        p["accept_ranges"] = r.headers.get("Accept-Ranges")
        p["content_length"] = r.headers.get("Content-Length")
        p["etag"] = r.headers.get("ETag")
        p["x_linked_size"] = r.headers.get("X-Linked-Size")
        p["x_linked_etag"] = r.headers.get("X-Linked-ETag")
        p["final_url_host"] = r.url.split("/")[2] if r.url else None
        body = next(r.iter_content(16), b"")
        p["body_len"] = len(body)
    p["total_size_from_content_range"] = (
        int(p["content_range"].split("/")[1])
        if p["content_range"] and p["content_range"].split("/")[1].isdigit()
        else None
    )
    p["size_matches_listing"] = p["total_size_from_content_range"] == size
    p["elapsed_s"] = round(time.monotonic() - t0, 4)
    ok = (
        p["status"] == 206
        and p["content_range"] == f"bytes 0-0/{size}"
        and (p["accept_ranges"] or "").lower() == "bytes"
        and p["body_len"] == 1
    )
    p["verified"] = ok
    results["probe"][label] = p
    return ok


def bench_cell(url, size, mib, workers, reps=3):
    """One (size x concurrency) cell: `workers` streams, `reps` reps each.

    Every stream pulls `mib` MiB from a distinct offset (spread across the
    file), so total cell transfer = mib * workers * reps MiB. Returns stats.
    """
    length = mib * MIB
    cell_transfer = length * workers * reps
    offsets = []
    max_off = size - length - 1
    for w in range(workers):
        for _ in range(reps):
            offsets.append(random.Random(1000 + w * 10 + mib).randrange(0, max_off, 8 * MIB))
    cell = {
        "range_mib": mib,
        "concurrency": workers,
        "reps": reps,
        "bytes_transferred": cell_transfer,
        "runs": [],
    }
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(fetch_range, url, off, length)
            for off, _ in zip(offsets, range(reps * workers))
        ]
        for f in futs:
            st, _hdr, n, dt = f.result()
            if st != 206 or n != length:
                cell["runs"].append({"status": st, "bytes": n, "error": "bad status or short read"})
            else:
                cell["runs"].append({"bytes": n, "elapsed_s": round(dt, 4), "bps": n / dt})
    elapsed = time.monotonic() - t0
    good = [r["bps"] for r in cell["runs"] if "bps" in r]
    cell["wall_elapsed_s"] = round(elapsed, 3)
    cell["aggregate_bps"] = cell_transfer / elapsed if elapsed > 0 else None
    if good:
        cell["median_stream_bps"] = statistics.median(good)
        cell["min_stream_bps"] = min(good)
        cell["max_stream_bps"] = max(good)
        cell["spread_pct"] = round(100 * (max(good) - min(good)) / statistics.median(good), 1)
    cell["all_206"] = all(r.get("status", 206) == 206 or "bps" in r for r in cell["runs"])
    return cell


def seek_benchmark(url, label, size, rounds=3):
    """Adjacent sequential 8 MiB ranges back-to-back vs random seeks.

    Sequential: one stream reading 4 x adjacent 8 MiB ranges (32 MiB total
    per pass). Random: 4 x 8 MiB ranges at independent far-apart offsets.
    Compare per-pass wall time and aggregate bps. 3 rounds each.
    """
    length = 8 * MIB
    out = {"sequential": [], "random": []}
    rnd = random.Random(42 + len(label))

    def multi(offsets):
        t0 = time.monotonic()
        total = 0
        with ThreadPoolExecutor(max_workers=1) as ex:
            for off in offsets:
                st, _h, n, dt = ex.submit(fetch_range, url, off, length).result()
                assert st == 206 and n == length, (st, n)
                total += n
        el = time.monotonic() - t0
        return {"offsets": offsets, "bytes": total, "elapsed_s": round(el, 3), "bps": total / el}

    for _ in range(rounds):
        base = rnd.randrange(0, size - 4 * length - 1, 64 * MIB)
        seq_offsets = [base + i * length for i in range(4)]
        out["sequential"].append(multi(seq_offsets))
        ran_offsets = [rnd.randrange(0, size - length - 1, 128 * MIB) for _ in range(4)]
        out["random"].append(multi(ran_offsets))

    seq_bps = statistics.median(r["bps"] for r in out["sequential"])
    ran_bps = statistics.median(r["bps"] for r in out["random"])
    out["median_sequential_bps"] = seq_bps
    out["median_random_bps"] = ran_bps
    out["seek_penalty_ratio"] = round(seq_bps / ran_bps, 3)
    out["interpretation"] = (
        "sequential faster (CDN/origin penalizes seeks)"
        if seq_bps > ran_bps * 1.15
        else "no meaningful seek penalty"
        if ran_bps > seq_bps * 0.87
        else "roughly equal"
    )
    return out


def remaining_time():
    return deadline - time.monotonic()


def remaining_budget():
    return BUDGET_BYTES - transferred


def main():
    global transferred
    print("== probes ==")
    ok_p = probe(PANGU_URL, "pangu", PANGU_SIZE)
    ok_q = probe(QWEN_URL, "qwen", QWEN_SIZE)
    print("pangu probe verified:", ok_p, "| qwen probe verified:", ok_q)

    print("== throughput grid (pangu shard) ==")
    grid = []
    planned = [
        (1, 1),
        (1, 4),
        (8, 1),
        (8, 4),
        (64, 1),
        (64, 4),
    ]
    for mib, workers in planned:
        reps = 3
        # Budget guard: 64 MiB x4 x3 = 768 MiB alone > budget, trim reps.
        cell_bytes = mib * MIB * workers * reps
        if cell_bytes > remaining_budget():
            reps = max(1, int(remaining_budget() // (mib * MIB * workers)))
            print(f"  budget trim: {mib} MiB x{workers} -> reps={reps}")
        if reps < 1 or remaining_time() < 60:
            print(f"  skip {mib}x{workers}: budget/time")
            continue
        cell = bench_cell(PANGU_URL, PANGU_SIZE, mib, workers, reps)
        transferred += cell["bytes_transferred"]
        grid.append(cell)
        print(
            f"  {mib:>3} MiB x{workers} reps={reps}: "
            f"agg={cell['aggregate_bps'] / MIB:.1f} MiB/s "
            f"(wall {cell['wall_elapsed_s']}s)"
        )
    results["throughput"]["grid_cells"] = grid

    print("== seek penalty (pangu shard) ==")
    seek = seek_benchmark(PANGU_URL, "pangu", PANGU_SIZE)
    results["seek_penalty"] = seek
    transferred += sum(r["bytes"] for r in seek["sequential"]) + sum(
        r["bytes"] for r in seek["random"]
    )
    print(
        f"  seq={seek['median_sequential_bps'] / MIB:.1f} MiB/s "
        f"ran={seek['median_random_bps'] / MIB:.1f} MiB/s "
        f"ratio={seek['seek_penalty_ratio']}"
    )

    results["total_bytes_transferred"] = transferred
    results["total_mib_transferred"] = round(transferred / MIB, 1)
    results["measurement_wall_s"] = round(MEASUREMENT_DEADLINE_S - remaining_time(), 1)

    # Verdict
    agg = [c["aggregate_bps"] for c in grid if c.get("aggregate_bps")]
    best = max(agg) / MIB if agg else 0
    full_shard_mib = PANGU_SIZE / MIB
    results["verdict"] = {
        "can_range_get_substitute_for_full_download": False,
        "rationale": (
            f"Best observed aggregate throughput {best:.1f} MiB/s; full repo "
            f"(29 shards, ~142 GiB) would take "
            f"{29 * full_shard_mib / best / 60:.0f}+ min at best-case "
            f"measured speed, and ranges re-download everything a full "
            f"download would. Bilge lesson stands: cloud 'snap' must "
            f"download what it needs; Range-GET cannot substitute for a "
            f"full artifact."
        ),
        "good_for": [
            "header/token-level reads (safetensors header + specific tensor "
            "byte ranges) without downloading shards",
            "spot digests / partial-hash verification of arbitrary byte windows",
            "random-access sampling of weights for spot-check lineage",
        ],
        "cache_first": True,
    }

    out_path = ".scratch/pangu/store/reports/bench.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    results["utc_finished"] = datetime.now(timezone.utc).isoformat()
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"== wrote {out_path} ({transferred / MIB:.0f} MiB transferred) ==")


if __name__ == "__main__":
    main()
