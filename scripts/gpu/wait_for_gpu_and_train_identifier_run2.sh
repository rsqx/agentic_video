#!/usr/bin/env bash
# Fast idle-card gate + auto-continue for Identifier run2 (four-level, 5 epochs).
#
# Why the gate is fast: other users on this host run continuous standby watchers
# that start a queued job the moment a card reports zero compute processes. A
# 30 s / 2-confirmation gate was measured over 24 h / ~2880 polls with zero hits,
# so it never wins that race. POLL=5 / CONFIRM=1 launches in the same second as
# the observation. That check still satisfies project rule 5 (the card is free at
# launch). The trade-off is that another watcher can grab the card right after us;
# the training process may then be killed.
#
# Why auto-continue: run_training() supports --resume from a completed epoch
# checkpoint (it keeps optimizer/RNG state in <epoch>/training_state.pt). A killed
# attempt resumes from the last completed epoch instead of losing the whole run.
# If it dies before the first epoch completes there is no state to resume from, so
# the partial output directory is moved aside and a fresh attempt starts.
#
# Usage:
#   nohup setsid bash scripts/gpu/wait_for_gpu_and_train_identifier_run2.sh \
#     > /tmp/run2-waiter.log 2>&1 < /dev/null &
# Env: POLL=5 CONFIRM=1 MAX_WAIT=604800 EPOCHS=5 MAX_ATTEMPTS=20
set -uo pipefail

ROOT=/data1/rrj/code/agentic_video
PY=/data1/rrj/conda_envs/agentic_video/bin/python
POLL=${POLL:-5}
CONFIRM=${CONFIRM:-1}
MAX_WAIT=${MAX_WAIT:-604800}
EPOCHS=${EPOCHS:-5}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-20}
CONFIG=configs/train_identifier_reds236_v2.yaml
OUT=experiments/identifier-qwen-reds236-run2-fourlevel
LOG=$ROOT/$OUT.log

cd "$ROOT" || exit 1

idle_card() {
  local idx uuid used procs
  nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits |
  while IFS=, read -r idx uuid used; do
    idx=${idx// /}; uuid=${uuid// /}; used=${used// /}
    procs=$(nvidia-smi -i "$idx" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true)
    if [ "${procs:-0}" -eq 0 ] && [ "${used:-99999}" -lt 2000 ]; then
      echo "$idx $uuid"
      break
    fi
  done
}

# Highest completed epoch that has BOTH training.json and training_state.pt.
highest_resumable() {
  local best=0 d name n
  for d in "$OUT"/epoch-*; do
    [ -d "$d" ] || continue
    name=${d##*/epoch-}
    case "$name" in [0-9]*) n=$((10#$name)) ;; *) continue ;; esac
    if [ -f "$d/training.json" ] && [ -f "$d/training_state.pt" ] && [ "$n" -gt "$best" ]; then
      best=$n
    fi
  done
  echo "$best"
}

wait_idle() {
  local started=$1 streak=0 last="" idx uuid now
  echo "[run2] $(date '+%F %T') waiting for an idle card (poll=${POLL}s confirm=${CONFIRM})" >> "$LOG"
  while :; do
    now=$(date +%s)
    if [ $(( now - started )) -gt "$MAX_WAIT" ]; then
      echo "[run2] $(date '+%F %T') gave up after ${MAX_WAIT}s without an idle card"; return 3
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
      echo "$idx $uuid" > /tmp/run2-gpu
      echo "[run2] $(date '+%F %T') GPU $idx idle -> attempt starts"
      return 0
    fi
    sleep "$POLL"
  done
}

started=$(date +%s)
attempt=1
while :; do
  completed=$(highest_resumable)
  if [ "$completed" -ge "$EPOCHS" ]; then
    echo "[run2] $(date '+%F %T') reached ${EPOCHS} epochs (last completed=${completed}) -> done"
    exit 0
  fi
  if [ "$attempt" -gt "$MAX_ATTEMPTS" ]; then
    echo "[run2] $(date '+%F %T') giving up after ${MAX_ATTEMPTS} attempts"; exit 4
  fi

  args=(--config "$CONFIG" --epochs "$EPOCHS")
  if [ "$completed" -gt 0 ]; then
    printf -v resume "%s/epoch-%03d" "$OUT" "$completed"
    args+=(--resume "$resume")
    echo "[run2] $(date '+%F %T') resuming from $resume" >> "$LOG"
  else
    if [ -d "$OUT" ]; then
      mv "$OUT" "$OUT.aborted-$(date +%s)"
      echo "[run2] $(date '+%F %T') moved partial output aside (no completed epoch)" >> "$LOG"
    fi
  fi

  wait_idle "$started" || exit $?
  read -r idx uuid < /tmp/run2-gpu

  echo "=== attempt ${attempt} $(date '+%F %T') gpu=${idx} resume=$([ "$completed" -gt 0 ] && echo "$completed" || echo none) ===" >> "$LOG"
  nohup env CUDA_VISIBLE_DEVICES="$uuid" PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$PY" -u -B scripts/train/train_identifier.py "${args[@]}" >> "$LOG" 2>&1 &
  train_pid=$!
  echo "[run2] $(date '+%F %T') launched pid=$train_pid on GPU $idx (attempt ${attempt})"
  wait "$train_pid"
  status=$?
  echo "[run2] $(date '+%F %T') attempt ${attempt} exited status=$status"
  [ "$status" -eq 0 ] && exit 0
  attempt=$(( attempt + 1 ))
done
