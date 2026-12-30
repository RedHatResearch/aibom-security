#!/bin/bash
# PLAN A remainder + chain: anchor -> witnesses -> legml -> upcycle fixture.
# Robust to parent death: launched via setsid + nohup; supervised via o2ctl adoption.
cd /Users/aalsoreh/aibom-security
export HF_TOKEN=$(cat ~/.hf_token)
export HF_HUB_DISABLE_XET=1
LOG=.scratch/pangu/store/ledger/fetch_plan_a.log
CHAINLOG=.scratch/pangu/store/ledger/fetch_chain.log

echo "[plan-a-wrap $(date +%H:%M:%S)] starting PLAN A remainder" >> "$LOG"
while true; do
  uv run --with requests python .scratch/pangu/wave1/fetch_tool.py fetch .scratch/pangu/wave1/plan_full.json >> "$LOG" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    echo "[plan-a-wrap $(date +%H:%M:%S)] PLAN A complete (rc=0)" >> "$LOG"
    break
  fi
  echo "[plan-a-wrap $(date +%H:%M:%S)] PLAN A exited rc=$rc; retrying in 30s (resume is safe)" >> "$LOG"
  sleep 30
done

# wait for PLAN S (ranged subject) to finish if still running, then upcycle fixture
while pgrep -f "plan_subject_ranged_core.json" >/dev/null 2>&1; do
  sleep 60
done
echo "[plan-a-wrap $(date +%H:%M:%S)] PLAN S done; fetching upcycle fixture" >> "$CHAINLOG"
uv run --with requests python .scratch/pangu/wave1/fetch_tool.py fetch .scratch/pangu/wave1/plan_upcycle_fixture.json >> "$CHAINLOG" 2>&1
echo "[plan-a-wrap $(date +%H:%M:%S)] upcycle fixture done" >> "$CHAINLOG"
