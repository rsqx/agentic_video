#!/bin/bash
# Keep the any-GPU lease alive until the paper-strict queue finishes.
#
# Three states matter, and they are not the same:
#   * waiter alive            -> nothing to do.
#   * waiter gone, queue alive -> the child was started with start_new_session,
#     so it outlives its parent. Relaunching a waiter here would spawn a second
#     queue.py that immediately dies on the queue.lock; wait instead.
#   * neither alive           -> relaunch the lease unless the queue reported a
#     terminal stage.
#
# Restarts are capped so a deterministic failure (a bad config, not a lost card)
# cannot turn into an overnight loop.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SLOG=$HERE/gpu-waiter-supervisor.log
STATE=$HERE/gpu-waiter-state.json
QSTATE=$HERE/v4/state.json
POLL=${POLL:-60}
MAX_RESTARTS=${MAX_RESTARTS:-12}

say() { printf '%s %s\n' "$(TZ=Asia/Shanghai date -Is)" "$*" >> "$SLOG"; }

exec 9>"$HERE/.supervisor.lock"
flock -n 9 || { echo "another supervisor already runs"; exit 1; }

waiter_alive() { pgrep -f "wait_for_memory_below.py --name innovation1-paper-strict-any" >/dev/null 2>&1; }
queue_alive()  { pgrep -f "paper-strict-gptrelay-gpu7/queue.py" >/dev/null 2>&1; }
stage_of() {
    python3 -c "
import json,sys
try: print(json.load(open('$1')).get('stage',''))
except Exception: print('')" 2>/dev/null
}

say "supervisor start (poll=${POLL}s, max_restarts=${MAX_RESTARTS})"
restarts=0
while :; do
    qs=$(stage_of "$QSTATE")
    case "$qs" in
        finished) say "queue finished -> supervisor exiting"; exit 0;;
    esac

    if waiter_alive; then
        sleep "$POLL"; continue
    fi
    if queue_alive; then
        say "waiter gone but queue.py alive (stage=$qs); waiting, not relaunching"
        sleep "$POLL"; continue
    fi

    if (( restarts >= MAX_RESTARTS )); then
        say "waiter gone and restart budget spent ($restarts/$MAX_RESTARTS); giving up (queue stage=$qs)"
        exit 1
    fi
    restarts=$((restarts + 1))
    say "waiter missing (queue stage=${qs:-unknown}) -> restart $restarts/$MAX_RESTARTS"
    setsid nohup bash "$HERE/launch_any_gpu.sh" >> "$HERE/gpu-waiter-console.log" 2>&1 < /dev/null &
    sleep 15
    if waiter_alive; then
        say "restarted; waiter alive"
    else
        say "restart failed (see gpu-waiter-console.log); backing off 120s"
        sleep 120
    fi
    sleep "$POLL"
done
