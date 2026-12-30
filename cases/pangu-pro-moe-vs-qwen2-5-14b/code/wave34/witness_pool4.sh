#!/usr/bin/env bash
# Wait for legml feature extraction to land in the extract ledger (watcher
# is running it), then re-run the witness node (calibration + orientation)
# over the frozen 4-witness pool, per the final-scoring assignment.
# Artifacts land in .scratch/pangu/store/reports/, never /tmp.
set -u
cd "$(cd "$(dirname "$0")/../../.." && pwd)"
LEDGER=".scratch/pangu/store/ledger/extract_ledger.jsonl"
LOG=".scratch/pangu/store/ledger/witness_run_pool4.log"

for i in $(seq 1 120); do   # up to 2h
  if grep -q '"repo": "legmlai' "$LEDGER"; then
    echo "[pool4] legml extraction complete:"
    grep '"repo": "legmlai' "$LEDGER" | tail -1
    .venv/bin/python .scratch/pangu/wave34/witness.py all >> "$LOG" 2>&1
    rc=$?
    echo "[pool4] witness.py all rc=$rc"
    exit $rc
  fi
  sleep 60
done
echo "[pool4] timeout waiting for legml features"
exit 1
