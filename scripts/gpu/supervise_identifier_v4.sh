#!/bin/bash
# Keep the identifier 3-epoch extension (epochs 7-9) alive until epoch-009 lands.
#
# The queue and its watchdog both died silently at 2026-12-22 12:54 and nothing
# restarted them, so this adds the one thing neither of them has: a supervisor
# outside their process trees. It relaunches queue+watchdog only when neither is
# alive, so it never fights the watchdog's own restart path.
set -uo pipefail

cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=/data1/rrj/conda_envs/agentic_video/bin/python
OUT=${IDENTIFIER_OUT_DIR:-experiments/identifier-reds-v4-train14}
STATUS=$OUT.status.json
LOG=$OUT.supervisor.log
POLL=${POLL:-60}
MAX_RESTARTS=${MAX_RESTARTS:-12}

say() { printf '%s %s\n' "$(TZ=Asia/Shanghai date -Is)" "$*" >> "$LOG"; }
queue_alive()  { pgrep -f "python -Bu scripts/gpu/queue_identifier_v4.py$" >/dev/null 2>&1; }
watch_alive()  { pgrep -f "watchdog_identifier_v4.sh" >/dev/null 2>&1; }
stage_of() { python3 -c "
import json
try: print(json.load(open('$STATUS')).get('stage',''))
except Exception: print('')" 2>/dev/null; }
TOTAL_EPOCHS=${IDENTIFIER_EPOCHS:-9}
epoch_last_done() { local n; printf -v n "%03d" "$TOTAL_EPOCHS"; [ -f $OUT/epoch-$n/training.json ] && [ -f $OUT/epoch-$n/training_state.pt ]; }

# The lock must live OUTSIDE the output directory: a fresh run requires that
# directory to not exist yet, and creating it here would make the queue report
# `inspect_existing_output` and abort every restart.
exec 9>"$ROOT/${IDENTIFIER_OUT_DIR:-experiments/identifier-reds-v4-train14}.supervisor.lock"
flock -n 9 || { echo "another supervisor already runs"; exit 1; }

say "supervisor start (poll=${POLL}s, max_restarts=${MAX_RESTARTS})"
restarts=0
while :; do
    st=$(stage_of)
    if epoch_last_done && [ "$st" = "complete" ]; then
        say "epoch-${TOTAL_EPOCHS} complete -> supervisor exiting"
        exit 0
    fi
    if queue_alive; then
        sleep "$POLL"; continue
    fi
    case "$st" in
        complete|failed|finished|done)
            if watch_alive; then
                say "terminal stage=$st; waiting for watchdog to exit"
                sleep "$POLL"; continue
            fi
            say "terminal stage=$st with queue+watchdog gone -> supervisor exiting"
            exit 1 ;;
    esac
    if watch_alive; then
        say "queue gone but watchdog alive; letting it restart the queue"
        sleep "$POLL"; continue
    fi
    if (( restarts >= MAX_RESTARTS )); then
        say "queue+watchdog both gone, restart budget spent ($restarts/$MAX_RESTARTS); giving up"
        exit 1
    fi
    restarts=$((restarts + 1))
    say "queue+watchdog both gone (stage=$(stage_of)) -> restart $restarts/$MAX_RESTARTS"
    setsid nohup "$PY" -Bu scripts/gpu/queue_identifier_v4.py >> "$OUT.wait.log" 2>&1 < /dev/null &
    sleep 10
    setsid nohup bash scripts/gpu/watchdog_identifier_v4.sh >> "$OUT.continue.watchdog.out" 2>&1 < /dev/null &
    sleep 20
    if queue_alive; then say "restarted; queue alive"; else say "restart failed; retrying next poll"; fi
    sleep "$POLL"
done
