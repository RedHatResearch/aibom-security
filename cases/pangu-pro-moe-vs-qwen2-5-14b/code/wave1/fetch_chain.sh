#!/bin/bash
# Pangu fetch chain: after PLAN A (pid from $1) exits, run the core ranged plan
# then the upcycle fixture plan. Same tool as PLAN A; ledger is appended by
# fetch_tool.py itself (store/ledger/fetch_ledger.jsonl); each stage gets its
# own log under store/ledger/.
set -u
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python3"
TOOL=".scratch/pangu/wave1/fetch_tool.py"
WAVE1=".scratch/pangu/wave1"
LOGDIR=".scratch/pangu/store/ledger"
PLAN_A_PID="${1:-}"

mkdir -p "$LOGDIR"

if [ -n "$PLAN_A_PID" ]; then
    echo "[fetch-chain $(date +%H:%M:%S)] waiting for PLAN A (pid $PLAN_A_PID) to exit"
    while kill -0 "$PLAN_A_PID" 2>/dev/null; do
        sleep 30
    done
    echo "[fetch-chain $(date +%H:%M:%S)] PLAN A (pid $PLAN_A_PID) exited; starting chain"
else
    echo "[fetch-chain $(date +%H:%M:%S)] no PLAN A pid given; starting chain immediately"
fi

echo "[fetch-chain $(date +%H:%M:%S)] stage 1/2: plan_subject_ranged_core.json"
"$PY" "$TOOL" fetch "$WAVE1/plan_subject_ranged_core.json" \
    >> "$LOGDIR/fetch_subject_core.log" 2>&1
rc1=$?
echo "[fetch-chain $(date +%H:%M:%S)] stage 1/2 exit=$rc1"

echo "[fetch-chain $(date +%H:%M:%S)] stage 2/2: plan_upcycle_fixture.json"
"$PY" "$TOOL" fetch "$WAVE1/plan_upcycle_fixture.json" \
    >> "$LOGDIR/fetch_upcycle_fixture.log" 2>&1
rc2=$?
echo "[fetch-chain $(date +%H:%M:%S)] stage 2/2 exit=$rc2"

echo "[fetch-chain $(date +%H:%M:%S)] chain done (rc1=$rc1 rc2=$rc2)"
exit $(( rc1 != 0 ? rc1 : rc2 ))
