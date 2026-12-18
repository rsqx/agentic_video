#!/usr/bin/env bash
# Rapid idle-card gate for the Identifier benchmark.
#
# Why a different gate from the standard launcher: other users on this host run
# continuous "standby" watchers that start a queued training the moment a card
# reports zero compute processes. A gate that demands 3 consecutive idle
# observations (3 minutes at 60 s polling) never wins that race -- measured
# 1109 polls over 18 h with an idle streak of 0.
#
# POLL=5 / CONFIRM=1 trades the buffer for a chance to start at all: one
# observation of zero compute processes is enough, and the launch follows in
# the same second. That is a weaker guarantee than the standard launcher makes
# -- a card can be taken between the check and the launch -- so this is used
# only for the 1-2 h Identifier benchmark, never for a long run.
#
# Usage:
#   nohup bash scripts/gpu/wait_for_gpu_and_run_identifier.sh > /tmp/ident.log 2>&1 &
set -uo pipefail

ROOT=/data1/rrj/code/agentic_video
PY=/data1/rrj/conda_envs/agentic_video/bin/python
POLL=${POLL:-5}
MAX_WAIT=${MAX_WAIT:-86400}
OUT=${OUT:-experiments/benchmark/identifier/reds236-run1-e011}

cd "$ROOT" || exit 1

started=$(date +%s)
echo "[ident] $(date '+%F %T') gate=zero-compute-processes poll=${POLL}s launch=same-second"
while :; do
  now=$(date +%s)
  if [ $(( now - started )) -gt "$MAX_WAIT" ]; then
    echo "[ident] $(date '+%F %T') gave up after ${MAX_WAIT}s"; exit 3
  fi
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | tr -d ' ' | sort -u)
  found=""
  while IFS=, read -r idx uuid; do
    idx=${idx// /}; uuid=${uuid// /}
    grep -qx "$uuid" <<<"$busy" && continue
    found="$idx $uuid"; break
  done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader,nounits)

  if [ -n "$found" ]; then
    read -r idx uuid <<<"$found"
    echo "[ident] $(date '+%F %T') GPU $idx has zero compute processes -> launching"
    echo "$idx $uuid" > /tmp/ident-gpu
    break
  fi
  sleep "$POLL"
done

CUDA_VISIBLE_DEVICES="$uuid" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  "$PY" -u -B scripts/run/run_standard_tests.py \
  --config configs/benchmark_standard.yaml identifier --formal --device cuda \
  --output "$OUT"
status=$?
echo "[ident] $(date '+%F %T') finished exit=$status"
exit $status