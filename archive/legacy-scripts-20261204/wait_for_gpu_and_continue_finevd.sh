#!/bin/bash
# Continue the FineVD assessor runs from epoch 3 to epoch 6 as soon as a card
# frees up, then evaluate the trained checkpoints against the FineVQ baseline.
#
# State on 2026-10-26: run2 (seed 0) and run3 (seed 1) both finished their
# configured 3 epochs; run3 epoch 3 is the current best (val MAE 8.39,
# PLCC 0.832). The training loss was still dropping at epoch 3, so the runs
# are continued with the optimizer/RNG state restored from the epoch-3
# checkpoint.
#
# CLAUDE.md rule 5: never start on a card somebody else is using. Rule 7: a
# single 8B+LoRA assessor run peaks around 17.7 GiB, below the 24 GiB floor,
# so the two runs share one card (about 35.4 GiB together). The evaluation
# phase pairs the 16.4 GiB FineVQ checkpoint with the 17.7 GiB trained
# assessor on the same card for the same reason.
#
# Usage: wait_for_gpu_and_continue_finevd.sh [POLL_SECONDS] [MIN_FREE_MIB] [TARGET_EPOCHS]
set -u
POLL="${1:-60}"
MIN_FREE="${2:-38000}"
TARGET_EPOCHS="${3:-6}"
PROJ=/data1/rrj/code/agentic_video
PY=/data1/rrj/conda_envs/agentic_video/bin/python
FINEVQ_PY=/data1/rrj/conda_envs/finevq-isolated/bin/python
LOG=/tmp/finevd-continue.log
OUT="$PROJ/experiments/nontraining"

cd "$PROJ" || exit 1
mkdir -p "$OUT"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

log "watching for a GPU with >= ${MIN_FREE} MiB free and no other compute app"

find_free_gpu() {
  local best_idx="" best_free=0 i uuid apps total used free
  for i in $(nvidia-smi --query-gpu=index --format=csv,noheader); do
    uuid=$(nvidia-smi --query-gpu=uuid --id="$i" --format=csv,noheader)
    apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$uuid")
    total=$(nvidia-smi --id="$i" --query-gpu=memory.total --format=csv,noheader,nounits)
    used=$(nvidia-smi --id="$i" --query-gpu=memory.used --format=csv,noheader,nounits)
    free=$((total - used))
    if [ "$apps" -eq 0 ] && [ "$free" -ge "$MIN_FREE" ] && [ "$free" -gt "$best_free" ]; then
      best_idx="$i"; best_free="$free"
    fi
  done
  # "|" separator: a plain space collapses when the index is empty, and an
  # empty index would otherwise be read back as a valid GPU number.
  echo "$best_idx|$best_free"
}

# Move an epoch directory that a crashed run left half written out of the way,
# so the next attempt can write it again. Completed epochs are kept, and the
# partial directory is renamed rather than deleted.
quarantine_partial_epochs() {
  local dir="$1" keep="$2" d n stamp
  [ -d "$dir" ] || return 0
  stamp=$(date '+%Y%m%d-%H%M%S')
  for d in "$dir"/epoch-*; do
    [ -e "$d" ] || continue
    n="${d##*epoch-}"
    if [ "$((10#$n))" -gt "$keep" ] && [ ! -f "$d/training_state.pt" ]; then
      log "  moving incomplete $d aside"
      mv "$d" "$dir/partial-epoch-${n}-${stamp}"
    fi
  done
}

run_alive() { kill -0 "$1" 2>/dev/null; }

# ---------------------------------------------------------------- phase 1
launch_training() {
  local uuid="$1" idx="$2"
  log "GPU ${idx} (${uuid}) is free with ${FREE} MiB; continuing both runs to epoch ${TARGET_EPOCHS}"
  quarantine_partial_epochs "$PROJ/experiments/assessor-internlm-finevd-run2" 3
  quarantine_partial_epochs "$PROJ/experiments/assessor-internlm-finevd-run3" 3

  local common_env=(env CUDA_VISIBLE_DEVICES="$uuid" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
                    HF_HUB_DISABLE_PROGRESS_BARS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
                    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2)

  nohup "${common_env[@]}" "$PY" -u -B scripts/train_assessor.py \
    --config configs/train_assessor_finevd_run2.yaml \
    --resume experiments/assessor-internlm-finevd-run2/epoch-003 \
    --epochs "$TARGET_EPOCHS" \
    --output-dir experiments/assessor-internlm-finevd-run2 \
    >> "$PROJ/experiments/assessor-internlm-finevd-run2.log" 2>&1 &
  PID2=$!
  log "  run2 continuation pid=$PID2"

  sleep 90
  if ! run_alive "$PID2"; then
    log "  run2 died during startup"
    tail -40 "$PROJ/experiments/assessor-internlm-finevd-run2.log" >> "$LOG"
    quarantine_partial_epochs "$PROJ/experiments/assessor-internlm-finevd-run2" 3
    return 1
  fi

  nohup "${common_env[@]}" "$PY" -u -B scripts/train_assessor.py \
    --config configs/train_assessor_finevd_run3.yaml \
    --resume experiments/assessor-internlm-finevd-run3/epoch-003 \
    --epochs "$TARGET_EPOCHS" \
    --output-dir experiments/assessor-internlm-finevd-run3 \
    >> "$PROJ/experiments/assessor-internlm-finevd-run3.log" 2>&1 &
  PID3=$!
  log "  run3 continuation pid=$PID3"

  sleep 120
  local alive2=0 alive3=0 mem util
  run_alive "$PID2" && alive2=1
  run_alive "$PID3" && alive3=1
  mem=$(nvidia-smi --id="$idx" --query-gpu=memory.used --format=csv,noheader)
  util=$(nvidia-smi --id="$idx" --query-gpu=utilization.gpu --format=csv,noheader)
  log "  run2 alive=${alive2} run3 alive=${alive3} GPU ${idx} mem=${mem} util=${util}"
  [ "$alive2" -eq 1 ] && [ "$alive3" -eq 1 ]
}

# ---------------------------------------------------------------- phase 2
# The best checkpoint of each run, recorded by the trainer.
best_dir() {
  local run="$1" f
  f="$PROJ/experiments/$run/best_checkpoint.txt"
  [ -f "$f" ] || { echo ""; return 0; }
  head -1 "$f"
}

eval_pair() {
  local uuid="$1" label="$2" manifest="$3" our_cfg="$4" out_name="$5"
  log "  evaluating $label ($manifest)"
  local env_common=(env CUDA_VISIBLE_DEVICES="$uuid" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
                    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2)

  nohup "${env_common[@]}" "$FINEVQ_PY" -u -B scripts/evaluate_finevq_dataset.py \
    --assessor-config configs/assessor_finevq.yaml \
    --manifest "$manifest" --output "$OUT/$out_name-finevq.json" \
    >> "$LOG" 2>&1 &
  local fp=$!
  nohup "${env_common[@]}" "$PY" -u -B scripts/evaluate_finevq_dataset.py \
    --assessor-config "$our_cfg" \
    --manifest "$manifest" --output "$OUT/$out_name-assessor.json" \
    >> "$LOG" 2>&1 &
  local ap=$!
  wait "$fp"; local fstatus=$?
  wait "$ap"; local astatus=$?
  log "  $label done: finevq status=${fstatus} assessor status=${astatus}"
}

run_evaluation() {
  local uuid="$1"
  local run2 run3
  run2=$(best_dir assessor-internlm-finevd-run2)
  run3=$(best_dir assessor-internlm-finevd-run3)
  log "best checkpoints: run2=${run2##*/} run3=${run3##*/}"
  [ -n "$run2" ] || run2="$PROJ/experiments/assessor-internlm-finevd-run2/epoch-003"
  [ -n "$run3" ] || run3="$PROJ/experiments/assessor-internlm-finevd-run3/epoch-003"

  # KoNViD val is the cross-dataset check (240 videos), FineVD val is the
  # in-distribution check (1016 videos).
  eval_pair "$uuid" "konvid-val-run3" "data/assessor/val.jsonl" \
    "$run3/assessor.yaml" "konvid-val-run3"
  eval_pair "$uuid" "finevd-val-run3" "data/assessor-finevd-540p/val.jsonl" \
    "$run3/assessor.yaml" "finevd-val-run3"
  eval_pair "$uuid" "konvid-val-run2" "data/assessor/val.jsonl" \
    "$run2/assessor.yaml" "konvid-val-run2"
}

# ---------------------------------------------------------------- main
while true; do
  IFS='|' read -r IDX FREE <<< "$(find_free_gpu)"
  if [ -z "$IDX" ] || [ -z "$FREE" ]; then
    log "no free GPU yet (need >= ${MIN_FREE} MiB free and no other compute app)"
    sleep "$POLL"
    continue
  fi
  UUID=$(nvidia-smi --query-gpu=uuid --id="$IDX" --format=csv,noheader)
  # Re-check the card right before starting: another user may have grabbed it
  # between the scan and now.
  RECHECK_APPS=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$UUID")
  RECHECK_FREE=$(nvidia-smi --id="$IDX" --query-gpu=memory.free --format=csv,noheader,nounits)
  if [ "$RECHECK_APPS" -ne 0 ] || [ "$RECHECK_FREE" -lt "$MIN_FREE" ]; then
    log "GPU ${IDX} is no longer free (apps=${RECHECK_APPS} free=${RECHECK_FREE}); waiting"
    sleep "$POLL"
    continue
  fi

  if launch_training "$UUID" "$IDX"; then
    log "continuation started; waiting for both runs to finish"
    wait "$PID2"; local s2=$?
    wait "$PID3"; local s3=$?
    log "run2 exit=${s2} run3 exit=${s3}"
    if [ "$s2" -eq 0 ] && [ "$s3" -eq 0 ]; then
      log "both runs reached epoch ${TARGET_EPOCHS}; starting the evaluation phase"
      run_evaluation "$UUID"
      log "evaluation phase finished"
      exit 0
    fi
    log "a run did not finish cleanly; moving partial epochs aside and waiting again"
    quarantine_partial_epochs "$PROJ/experiments/assessor-internlm-finevd-run2" 3
    quarantine_partial_epochs "$PROJ/experiments/assessor-internlm-finevd-run3" 3
  fi
  sleep "$POLL"
done
