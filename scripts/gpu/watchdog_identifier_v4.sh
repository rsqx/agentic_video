#!/usr/bin/env bash
# Supervisor for the V4 Identifier training queue.
#
# The queue is a parent/worker pair: the parent holds flock on
# experiments/identifier-reds-v4-train14.lock and spawns `--worker` children that
# inherit that fd. Two consequences drive this script:
#
#   * A restart attempt while a worker is alive is not just wasteful, it aborts
#     immediately -- flock(LOCK_EX|LOCK_NB) on the inherited fd fails.
#   * A worker that outlives its parent keeps training, so the correct reaction
#     to "parent gone, worker alive" is to wait, not to relaunch.
#
# Restart only when no process of either kind is alive AND the recorded stage is
# not a terminal one. A completed run must not be resurrected.
set -uo pipefail

cd "$(dirname "$0")/../.."
ROOT=$PWD
OUT=$ROOT/${IDENTIFIER_OUT_DIR:-experiments/identifier-reds-v4-train14}
STATUS=$OUT.status.json
LOG=$OUT.watchdog.log
PY=/data1/rrj/conda_envs/agentic_video/bin/python
SCRIPT=scripts/gpu/queue_identifier_v4.py

POLL=${POLL:-60}
HEARTBEAT_EVERY=${HEARTBEAT_EVERY:-600}

mkdir -p "$(dirname "$LOG")"
exec 9>"$OUT.watchdog.lock"
flock -n 9 || { echo "another watchdog already runs"; exit 1; }

say() { printf '%s %s\n' "$(TZ=Asia/Shanghai date -Is)" "$*" >> "$LOG"; }

main_alive() {
    # The parent's command line has no --worker; the watchdog's own command line
    # never contains the script path, so this cannot match itself.
    pgrep -f "python -Bu ${SCRIPT}$" >/dev/null 2>&1
}
worker_alive() {
    pgrep -f "python -Bu .*${SCRIPT} --worker .*$(basename "${IDENTIFIER_TRAIN_CONFIG:-train_identifier_reds_v4_train14.yaml}")" >/dev/null 2>&1
}
stage() {
    [[ -s $STATUS ]] || { printf 'unknown'; return; }
    "$PY" -c "import json,sys;print(json.load(open('$STATUS')).get('stage','unknown'))" 2>/dev/null || printf 'unknown'
}

say "watchdog start (poll=${POLL}s, heartbeat=${HEARTBEAT_EVERY}s)"
last_beat=0
while :; do
    now=$(date +%s)
    if main_alive; then
        if (( now - last_beat >= HEARTBEAT_EVERY )); then
            say "alive: stage=$(stage)"
            last_beat=$now
        fi
        sleep "$POLL"; continue
    fi

    if worker_alive; then
        say "parent missing but a --worker is still training; waiting, not restarting"
        sleep "$POLL"; continue
    fi

    st=$(stage)
    case "$st" in
        complete|finished|done|failed)
            say "queue stopped with terminal stage=$st; watchdog exiting"
            exit 0 ;;
    esac

    say "queue gone (stage=$st) -> restarting"
    nohup setsid "$PY" -Bu "$SCRIPT" >> "$OUT.wait.log" 2>&1 < /dev/null &
    newpid=$!
    sleep 5
    if main_alive; then
        say "restarted pid=$newpid"
    else
        say "restart FAILED (pid=$newpid not alive after 5s); see $OUT.wait.log"
    fi
    last_beat=0
    sleep "$POLL"
done
