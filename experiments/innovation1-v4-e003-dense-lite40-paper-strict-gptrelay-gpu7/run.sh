#!/bin/bash
set -e
if [[ $- != *i* && -z ${OPENAI_API_KEY:-} ]]; then
    exec bash -ic 'source "$0" "$@"' "$0" "$@"
fi
test -n "${OPENAI_API_KEY:-}" || exit 2
cd "$(dirname "${BASH_SOURCE[0]}")"
# The GPU is chosen by whichever lease process launched us (the queue waits for
# any card below its memory threshold). Keep an inherited value; fall back to the
# card this run was originally pinned to so a bare `bash run.sh` still works.
export INNOV1_GPU_UUID="${INNOV1_GPU_UUID:-GPU-910e1310-cc8d-7eac-d983-4b67a0ad9df7}"
export INNOV1_OUTPUT_DIR="${INNOV1_OUTPUT_DIR:-$PWD/v4}"
exec /data1/rrj/conda_envs/agentic_video/bin/python -Bu "$PWD/queue.py" --groups=A,F "$@"
