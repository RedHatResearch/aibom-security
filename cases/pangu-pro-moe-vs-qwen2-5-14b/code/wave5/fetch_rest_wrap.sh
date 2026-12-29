#!/bin/bash
# Wave-5 experts-rest fetch: routed experts of the 42 layers missing on disk
# (~103.36 GiB per plan_subject_experts_rest.json). Robust to parent death:
# launched via setsid + nohup; supervised via o2ctl adoption.
# Runs fetch_tool inside fetch_rest_cwd so the staged sparse blobs land under
# store/blobs_wave5_rest (symlink) and ledger records append to the real
# ledger (symlink). After fetch completes, merges the verified windows into
# the main sparse shards and runs the coverage verification.
cd /Users/aalsoreh/aibom-security/.scratch/pangu/wave5/fetch_rest_cwd
export HF_TOKEN=$(cat ~/.hf_token)
export HF_HUB_DISABLE_XET=1
ROOT=/Users/aalsoreh/aibom-security
LOG=$ROOT/.scratch/pangu/store/ledger/fetch_experts_rest.log
PY="uv run --no-project --with requests --with numpy --with ml_dtypes python"

echo "[experts-rest $(date +%H:%M:%S)] starting experts-rest fetch (42 layers, 103.36 GiB)" >> "$LOG"
while true; do
  $PY $ROOT/.scratch/pangu/wave1/fetch_tool.py fetch $ROOT/.scratch/pangu/wave5/plan_subject_experts_rest.json >> "$LOG" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    echo "[experts-rest $(date +%H:%M:%S)] fetch complete rc=0; merging into main store" >> "$LOG"
    break
  fi
  echo "[experts-rest $(date +%H:%M:%S)] fetch exited rc=$rc; retrying in 30s (resume is safe)" >> "$LOG"
  sleep 30
done

$PY $ROOT/.scratch/pangu/wave5/merge_rest.py >> "$LOG" 2>&1
rc=$?
echo "[experts-rest $(date +%H:%M:%S)] merge rc=$rc; wrapper done" >> "$LOG"
exit $rc
