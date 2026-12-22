#!/usr/bin/env bash
# Keep the continuation monitor alive until epochs 1-6 finish.
#
# The monitor is the only thing that flips the config to 6 epochs and relaunches
# the training queue after the first three, so it must survive the night. This
# supervisor restarts it if it dies and exits once epoch-006 is on disk and the
# queue recorded a terminal stage. Duplicate monitors are harmless: the monitor
# takes its own flock and the late one exits immediately.
set -uo pipefail

cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=/data1/rrj/conda_envs/agentic_video/bin/python
MON=scripts/gpu/continue_identifier_v4_train14.py
OUT=experiments/identifier-reds-v4-train14
STATUS=$OUT.status.json
LOG=$OUT.supervisor.log
ERR=$OUT.continue.stderr.log
POLL=${POLL:-60}

say() { printf '%s %s\n' "$(TZ=Asia/Shanghai date -Is)" "$*" >> "$LOG"; }

exec 8>"$OUT.supervisor.lock"
flock -n 8 || { echo "another supervisor already runs"; exit 1; }

monitor_alive() { pgrep -f "python -Bu ${MON}" >/dev/null 2>&1; }

finished() {
    [[ -f $OUT/epoch-006/training.json && -f $OUT/epoch-006/training_state.pt ]] || return 1
    "$PY" -c "import json,sys;sys.exit(0 if json.load(open('$STATUS')).get('stage')=='complete' else 1)" \
        >/dev/null 2>&1
}

say "supervisor start (poll=${POLL}s)"
while :; do
    if finished; then
        say "epochs 1-6 complete -> supervisor exiting"
        exit 0
    fi
    if monitor_alive; then
        sleep "$POLL"; continue
    fi
    say "monitor missing -> restarting"
    setsid nohup "$PY" -Bu "$MON" >> "$ERR" 2>&1 < /dev/null &
    sleep 10
    if monitor_alive; then
        say "restarted; monitor alive"
    else
        say "restart failed; will retry"
    fi
    sleep "$POLL"
done
