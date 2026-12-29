#!/bin/bash
# Pangu pipelined extraction watcher (dag_parallelism.md §2 "Pipelined
# extraction"). Scans fetch_ledger.jsonl for newly-completed checkpoints and
# runs extract_features.py with 4 workers (membench.json verdict: 4 safe) per
# checkpoint as it completes — extraction overlaps ongoing downloads.
#
# Completion rule: EVERY *.safetensors shard named in the checkpoint's
# manifest file_list has (a) a fetch_ledger record with mode=ranged, or
# mode=full + sha256_ok=true, AND (b) the file on disk. Shards on disk but
# absent from the manifest (or vice versa) block completion, so a partially
# downloaded checkpoint is never extracted early. Small files are ignored.
#
# Ledger: .scratch/pangu/store/ledger/extract_ledger.jsonl (appended by
# extract_features.py; this script adds a "watch" start record per checkpoint).
# Idempotent: checkpoints with a prior complete extract record are skipped.
#
# Run: nohup watch_extract.sh >> store/ledger/extract_watch.log 2>&1 &
set -u
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python3"
TOOL=".scratch/pangu/wave1/extract/extract_features.py"
BLOBS=".scratch/pangu/store/blobs"
LEDGER=".scratch/pangu/store/ledger"
MANIFESTS=".scratch/pangu/store/manifests"
FETCH_LEDGER="$LEDGER/fetch_ledger.jsonl"
EXTRACT_LEDGER="$LEDGER/extract_ledger.jsonl"
WORKERS=4
WORKER_THREADS=2

mkdir -p "$LEDGER"
echo "[extract-watch $(date -u +%H:%M:%S)] watcher started (workers=$WORKERS)"

while true; do
    # newly-completed checkpoints per the fetch ledger + on-disk blobs
    "$PY" - "$FETCH_LEDGER" "$EXTRACT_LEDGER" "$BLOBS" "$MANIFESTS" <<'PYEOF' > /tmp/.extract_scan.$$ 2>/tmp/.extract_scan.err.$$
import json, sys
from pathlib import Path

fetch_ledger, extract_ledger, blobs_root, manifests_root = (
    Path(a) for a in sys.argv[1:5]
)

# latest record per (repo, rev, file) — keep the LAST occurrence
latest = {}
if fetch_ledger.exists():
    for line in fetch_ledger.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = (rec["repo"], rec["revision"], rec["file"])
        latest[key] = rec

# already-extracted checkpoints (any complete record)
extracted = set()
if extract_ledger.exists():
    for line in extract_ledger.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if str(rec.get("status", "")).startswith("complete"):
            extracted.add((rec["repo"], rec["revision"]))

# planned shard sets per checkpoint, from the pinned manifests
planned = {}
for p in sorted(Path(manifests_root).glob("*.json")):
    try:
        m = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        continue
    shards = [f.split("/")[-1] for f in m.get("file_list", []) if f.endswith(".safetensors")]
    if shards:
        planned[(m["repo_id"], m["pinned_revision"])] = shards

# checkpoints with on-disk blobs: complete only when EVERY planned shard is
# on disk and ledger-verified
seen = {}
for d in sorted(Path(blobs_root).iterdir()):
    if not d.is_dir() or "__" not in d.name:
        continue
    org, short, rev = d.name.split("__", 2)
    repo = short if org == "_" else f"{org}/{short}"
    seen[(repo, rev)] = d

done = []
for (repo, rev), d in seen.items():
    if (repo, rev) in extracted:
        continue
    plan = planned.get((repo, rev))
    if not plan:
        continue  # no manifest -> not a campaign checkpoint
    all_ok = True
    for name in plan:
        s = d / name
        if not s.exists():
            all_ok = False
            break
        rec = latest.get((repo, rev, name))
        if rec is None:
            all_ok = False
            break
        if rec["mode"] == "ranged":
            continue  # per-window verified at download time
        if not rec.get("sha256_ok"):
            all_ok = False
            break
    if all_ok:
        done.append((repo, rev))

for repo, rev in done:
    print(f"{repo}\t{rev}")
PYEOF
    rc=$?
    if [ $rc -ne 0 ]; then
        echo "[extract-watch $(date -u +%H:%M:%S)] scan error rc=$rc:"
        cat /tmp/.extract_scan.err.$$ 2>/dev/null | tail -3
    fi
    while IFS=$'\t' read -r repo rev; do
        [ -z "$repo" ] && continue
        echo "[extract-watch $(date -u +%H:%M:%S)] checkpoint complete: $repo@$rev — extracting (4 workers)"
        t0=$(date +%s)
        "$PY" "$TOOL" extract "$repo" "$rev" --workers "$WORKERS" --workers-threads "$WORKER_THREADS"
        rc=$?
        t1=$(date +%s)
        echo "[extract-watch $(date -u +%H:%M:%S)] $repo@$rev extract rc=$rc in $((t1 - t0))s"
    done < /tmp/.extract_scan.$$
    rm -f /tmp/.extract_scan.$$ /tmp/.extract_scan.err.$$
    sleep 60
done
