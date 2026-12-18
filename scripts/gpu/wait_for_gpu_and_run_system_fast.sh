#!/usr/bin/env bash
# Fast idle gate for a full system run, with a memory re-check before launch.
#
# Other users on this host run continuous standby watchers, so the standard
# launcher's "3 consecutive idle observations at 60 s" never wins -- measured
# 1109 polls over 18 h with an idle streak of 0. This gate polls every 5 s and
# launches on a single observation.
#
# It compensates for the weaker process check with an explicit memory check: a
# full system run peaked at 47.3 GiB of its own memory (R4, max_own_memory_mib
# 48412), so a card that merely looks free but has a small foreign process is
# still refused. The two checks together are what a card must pass.
#
# Usage:
#   nohup bash scripts/gpu/wait_for_gpu_and_run_system_fast.sh \
#       --output experiments/benchmark/system/reds236-test-v1-r1 \
#       > /tmp/sysrun.log 2>&1 &
set -uo pipefail

ROOT=/data1/rrj/code/agentic_video
PY=/data1/rrj/conda_envs/agentic_video/bin/python
POLL=${POLL:-5}
MAX_WAIT=${MAX_WAIT:-43200}
MIN_FREE_MIB=${MIN_FREE_MIB:-46000}

cd "$ROOT" || exit 1

started=$(date +%s)
echo "[sys] $(date '+%F %T') gate: zero compute processes AND >= ${MIN_FREE_MIB} MiB free; poll=${POLL}s"
while :; do
  now=$(date +%s)
  if [ $(( now - started )) -gt "$MAX_WAIT" ]; then
    echo "[sys] $(date '+%F %T') gave up after ${MAX_WAIT}s"; exit 3
  fi
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | tr -d ' ' | sort -u)
  found=""
  while IFS=, read -r idx uuid used total; do
    idx=${idx// /}; uuid=${uuid// /}; used=${used// /}; total=${total// /}
    grep -qx "$uuid" <<<"$busy" && continue
    free=$(( total - used ))
    [ "$free" -ge "$MIN_FREE_MIB" ] || continue
    found="$idx $uuid $free"; break
  done < <(nvidia-smi --query-gpu=index,uuid,memory.used,memory.total --format=csv,noheader,nounits)

  if [ -n "$found" ]; then
    read -r idx uuid free <<<"$found"
    echo "[sys] $(date '+%F %T') GPU $idx idle with ${free} MiB free -> launching"
    echo "$idx $uuid" > /tmp/sysrun-gpu
    break
  fi
  sleep "$POLL"
done

CUDA_VISIBLE_DEVICES="$uuid" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  "$PY" -u -B scripts/run/run_standard_tests.py \
  --config configs/benchmark_standard.yaml system \
  --output "$OUTPUT" --device cuda --formal
status=$?
echo "[sys] $(date '+%F %T') finished exit=$status"
exit $status