#!/usr/bin/env bash
# Wait for a card with zero compute processes, then run a tool GT probe on it.
#
# The gate is the same rule the standard launcher uses: a card is only usable
# when nvidia-smi reports no compute process on it at all -- free memory is not
# enough, because a co-located run of this project needs ~33 GiB for the
# resident Identifier + Assessor.
#
# Usage:
#   nohup bash scripts/gpu/wait_for_gpu_and_probe.sh \
#       --task deraining --operations rain \
#       --output experiments/nontraining/tool-gt-rain-probe.json \
#       > /tmp/probe.log 2>&1 &
set -uo pipefail

ROOT=/data1/rrj/code/agentic_video
PY=/data1/rrj/conda_envs/agentic_video/bin/python
POLL=${POLL:-60}
CONFIRM=${CONFIRM:-2}
MAX_WAIT=${MAX_WAIT:-43200}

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

started=$(date +%s)
streak=0; last=""
while :; do
  now=$(date +%s)
  if [ $(( now - started )) -gt "$MAX_WAIT" ]; then
    echo "[probe] $(date '+%F %T') gave up after ${MAX_WAIT}s: no idle card"
    exit 3
  fi
  read -r idx uuid <<<"$(idle_card)"
  if [ -n "${uuid:-}" ] && [ "$uuid" = "$last" ]; then
    streak=$(( streak + 1 ))
  elif [ -n "${uuid:-}" ]; then
    streak=1; last=$uuid
  else
    streak=0; last=""
    echo "[probe] $(date '+%F %T') all cards busy: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ';')"
  fi
  if [ "$streak" -ge "$CONFIRM" ]; then
    echo "[probe] $(date '+%F %T') GPU $idx idle for $streak checks -> launching"
    break
  fi
  sleep "$POLL"
done

echo "$idx" > /tmp/probe-gpu
CUDA_VISIBLE_DEVICES="$uuid" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  "$PY" -u -B scripts/eval/tool_gt_probe.py --device cuda "$@"
status=$?
echo "[probe] $(date '+%F %T') exit $status"
exit $status
