#!/bin/bash
# Keep the stronger GPU waiter alive until the all-video-restoration benchmark
# reports finished. The waiter owns the per-uuid flock and launches the
# benchmark itself, so this supervisor only restarts the waiter process.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
PY=/data1/rrj/conda_envs/agentic_video/bin/python
WAITER=$HERE/wait_for_gpu_lease.py
OUT=${OUTPUT_DIR:-$ROOT/experiments/all-video-restoration-v1}
STATE=$OUT/gpu-waiter-state.json
LOG=$OUT/gpu-waiter-supervisor.log
POLL=${POLL:-60}
MAX_RESTARTS=${MAX_RESTARTS:-12}

say() { printf '%s %s\n' "$(TZ=Asia/Shanghai date -Is)" "$*" >> "$LOG"; }
mkdir -p "$OUT"
exec 8>"$OUT/.gpu-waiter-supervisor.lock"
flock -n 8 || { echo "another waiter supervisor already runs"; exit 1; }

waiter_alive() { pgrep -f "wait_for_gpu_lease.py --output" >/dev/null 2>&1; }
stage_of() {
    "$PY" -c "import json,sys;print(json.load(open(sys.argv[1])).get('stage',''))" \
        "$STATE" 2>/dev/null
}

say "supervisor start (poll=${POLL}s, max_restarts=${MAX_RESTARTS}, out=$OUT)"
restarts=0
while :; do
    st=$(stage_of)
    if [ "$st" = "finished" ]; then
        say "waiter state=finished -> supervisor exiting"
        exit 0
    fi
    if waiter_alive; then
        sleep "$POLL"; continue
    fi
    if (( restarts >= MAX_RESTARTS )); then
        say "waiter gone and restart budget spent ($restarts/$MAX_RESTARTS); state=$st"
        exit 1
    fi
    restarts=$((restarts + 1))
    say "waiter missing (state=${st:-unknown}) -> restart $restarts/$MAX_RESTARTS"
    setsid nohup "$PY" -Bu "$WAITER" --output "$OUT" \
        >> "$OUT/gpu-waiter-console.log" 2>&1 < /dev/null &
    sleep 15
    if waiter_alive; then say "restarted; waiter alive"; else say "restart failed"; sleep 60; fi
    sleep "$POLL"
done
