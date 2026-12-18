#!/usr/bin/env bash
# Wait for an idle card, run a job on it, then let the next job wait again.
#
# Two independent waiters would each see the same card as idle and both start on
# it; the launcher has no cross-process reservation (it says so). Sequencing the
# jobs inside one process removes that race.
#
# The first job is pinned to the card this script selected. The second job is the
# standard launcher, which does its own waiting and preflight and therefore must
# NOT inherit a pinned device.
#
# Usage:
#   nohup bash scripts/gpu/wait_for_gpu_and_run_chain.sh > /tmp/chain.log 2>&1 &
set -uo pipefail

ROOT=/data1/rrj/code/agentic_video
PY=/data1/rrj/conda_envs/agentic_video/bin/python
POLL=${POLL:-60}
CONFIRM=${CONFIRM:-3}
MAX_WAIT=${MAX_WAIT:-86400}

cd "$ROOT" || exit 1

idle_card() {
  local busy uuid idx
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | tr -d ' ' | sort -u)
  nvidia-smi --query-gpu=index,uuid --format=csv,noheader,nounits | while IFS=, read -r idx uuid; do
    idx=${idx// /}; uuid=${uuid// /}
    grep -qx "$uuid" <<<"$busy" && continue
    echo "$idx $uuid"; break
  done
}

wait_idle() {
  local label=$1 started streak last idx uuid now
  started=$(date +%s); streak=0; last=""
  echo "[chain] $(date '+%F %T') waiting for an idle card: $label"
  while :; do
    now=$(date +%s)
    if [ $(( now - started )) -gt "$MAX_WAIT" ]; then
      echo "[chain] $(date '+%F %T') gave up after ${MAX_WAIT}s: $label"; return 3
    fi
    read -r idx uuid <<<"$(idle_card)"
    if [ -n "${uuid:-}" ] && [ "$uuid" = "$last" ]; then
      streak=$(( streak + 1 ))
    elif [ -n "${uuid:-}" ]; then
      streak=1; last=$uuid
    else
      streak=0; last=""
    fi
    if [ "$streak" -ge "$CONFIRM" ]; then
      echo "[chain] $(date '+%F %T') GPU $idx idle for $streak checks -> $label"
      echo "$idx $uuid" > /tmp/chain-gpu
      return 0
    fi
    echo "[chain] $(date '+%F %T') all cards busy (streak $streak)"
    sleep "$POLL"
  done
}

run_pinned() {
  local label=$1 cmd=$2 idx uuid status
  wait_idle "$label" || return 3
  read -r idx uuid < /tmp/chain-gpu
  echo "[chain] $(date '+%F %T') START $label on GPU $idx ($uuid)"
  CUDA_VISIBLE_DEVICES="$uuid" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    bash -c "$cmd"
  status=$?
  echo "[chain] $(date '+%F %T') END $label exit=$status"
  return $status
}

run_unpinned() {
  local label=$1 cmd=$2 status
  echo "[chain] $(date '+%F %T') START $label (its own idle gate)"
  bash -c "$cmd"
  status=$?
  echo "[chain] $(date '+%F %T') END $label exit=$status"
  return $status
}

# 1) Identifier benchmark on the independent REDS test split (1035 samples).
run_pinned "identifier-benchmark" \
  "$PY -u -B scripts/run/run_standard_tests.py --config configs/benchmark_standard.yaml identifier --formal --device cuda"

# 2) Full 80-case system run, R6 (S2VD added to the deraining candidates).
run_unpinned "system-r6" \
  "PYTHONDONTWRITEBYTECODE=1 $PY -u -B scripts/gpu/wait_for_gpu_and_run_standard_system.py --formal --config configs/benchmark_standard.yaml --output experiments/benchmark/system/gt-composite-v1-r6 --poll 60 --idle-confirmations 3 --cpu-threads 4"

echo "[chain] $(date '+%F %T') all jobs finished"
