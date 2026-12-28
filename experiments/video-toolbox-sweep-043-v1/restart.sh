#!/bin/bash
set -e
cd /data1/rrj/code/agentic_video
exec env -u PYTHONPATH TMPDIR=/data1/rrj/code/agentic_video/experiments/video-toolbox-sweep-043-v1/tmp VIDEO_SWEEP_CHILD_STATE=/data1/rrj/code/agentic_video/experiments/video-toolbox-sweep-043-v1/runner-state.json /data1/rrj/conda_envs/agentic_video/bin/python -Bu scripts/gpu/wait_for_memory_below.py --name video-toolbox-sweep-043-v1 --max-used-mib 5000 --child-state experiments/video-toolbox-sweep-043-v1/runner-state.json --state experiments/video-toolbox-sweep-043-v1/gpu-waiter-state-final.json --log experiments/video-toolbox-sweep-043-v1/waiter-final.log -- /data1/rrj/conda_envs/agentic_video/bin/python -Bu experiments/video-toolbox-sweep-043-v1/run_sweep.py --run-only
