#!/bin/bash
# Lease whichever GPU frees up first, then run the paper-strict queue on it.
#
# Replaces the GPU-7 pin: `scripts/gpu/wait_for_memory_below.py` scans every card,
# takes a per-uuid flock so two waiters cannot claim the same one, exports the
# winner as INNOV1_GPU_UUID (run.sh honours an inherited value), and hands the
# card back to the pool if it fills up before queue.py starts inferring.
#
# GPU_MEMORY_GUARD_GIB is raised from the queue's 2 GiB default so the card is
# harder to steal between tool invocations. MemoryGuard releases before every
# tool and only reacquires afterwards, so this cannot starve the run itself.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
PY=/data1/rrj/conda_envs/agentic_video/bin/python

# The gpt_relay backend reads OPENAI_API_KEY; pull it from the login profile when
# this script is launched from a non-interactive shell.
if [ -z "${OPENAI_API_KEY:-}" ]; then
    exec bash -ic 'source "$0"' "$0" "$@"
fi

cd "$ROOT"
# WAITER_GPU pins the lease to one card (index or uuid); unset means any card.
PIN=()
[ -n "${WAITER_GPU:-}" ] && PIN=(--gpu "${WAITER_GPU}")
exec env GPU_MEMORY_GUARD_GIB="${GPU_MEMORY_GUARD_GIB:-8}" \
    "$PY" -Bu scripts/gpu/wait_for_memory_below.py \
    --name innovation1-paper-strict-any \
    "${PIN[@]}" \
    --max-used-mib "${MAX_USED_MIB:-10000}" \
    --state "$HERE/gpu-waiter-state.json" \
    --log "$HERE/v4/launch.log" \
    --child-state "$HERE/v4/state.json" \
    -- bash "$HERE/run.sh"
