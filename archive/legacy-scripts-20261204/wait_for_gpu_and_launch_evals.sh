#!/bin/bash
# Wait for a GPU that nobody else is using, then run the paper-comparison
# evaluations: identifier accuracy (fine-tuned + zero-shot) and the
# FineVD -> KoNViD cross-dataset assessor evaluation.
#
# CLAUDE.md rule 5: never start on a card somebody else is using. Each job
# here is an 8B model at roughly 16.5-17.7 GiB, which is below the 24 GiB
# single-process floor in rule 6, so the jobs are started in pairs on the same
# card to cross the 32 GiB combined threshold of rule 7.
#
# Every job is idempotent: an evaluation whose metrics.json already exists is
# skipped. A failed job removes its partial output directory and the loop keeps
# waiting instead of exiting (a previous watcher died after one failure and
# left the box idle for 17.5 h).
#
# Usage: wait_for_gpu_and_launch_evals.sh [POLL_SECONDS] [MIN_FREE_MIB]
set -u
POLL="${1:-60}"
MIN_FREE="${2:-20000}"
PROJ=/data1/rrj/code/agentic_video
PY=/data1/rrj/conda_envs/agentic_video/bin/python
FINEVQ_PY=/data1/rrj/conda_envs/finevq-isolated/bin/python
LOG="$PROJ/experiments/eval-queue.log"
OUT="$PROJ/experiments/identifier-eval-20261027"
NT="$PROJ/experiments/nontraining"
TEST_MANIFEST=/data0/rrj/datasets/agentic-video-identifier-reds-v1/test.jsonl

cd "$PROJ" || exit 1
mkdir -p "$OUT" "$NT"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

done_file() { [ -f "$1/metrics.json" ] || [ -f "$1" ]; }

COMMON_ENV=(env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
            PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2)

# Returns 0 when the whole evaluation queue is finished.
queue_finished() {
  [ -f "$OUT/finetuned/metrics.json" ] &&
  [ -f "$OUT/zeroshot/metrics.json" ] &&
  [ -f "$NT/finevd-to-konvid.json" ]
}

run_identifier_eval() {  # $1 = output subdir, $2 = config, $3 = log
  local out="$OUT/$1" cfg="$2" logfile="$3"
  rm -rf "$out"
  "${COMMON_ENV[@]}" CUDA_VISIBLE_DEVICES="$UUID" "$PY" -u -B \
    scripts/evaluate_identifier.py \
    --config "$cfg" --manifest "$TEST_MANIFEST" --output "$out" \
    > "$logfile" 2>&1
  local status=$?
  if [ $status -ne 0 ]; then
    log "  identifier eval '$1' failed (status $status); tail:"
    tail -20 "$logfile" >> "$LOG"
    rm -rf "$out"
    return 1
  fi
  log "  identifier eval '$1' done -> $out/metrics.json"
  return 0
}

log "watching for a GPU with >= ${MIN_FREE} MiB free and no compute apps (poll ${POLL}s)"

while true; do
  if queue_finished; then
    log "all evaluations finished; nothing left to do"
    exit 0
  fi

  best_idx=""
  best_free=0
  for i in $(nvidia-smi --query-gpu=index --format=csv,noheader); do
    uuid=$(nvidia-smi --query-gpu=uuid --id="$i" --format=csv,noheader)
    apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$uuid")
    total=$(nvidia-smi --id="$i" --query-gpu=memory.total --format=csv,noheader,nounits)
    used=$(nvidia-smi --id="$i" --query-gpu=memory.used --format=csv,noheader,nounits)
    free=$((total - used))
    if [ "$apps" -eq 0 ] && [ "$free" -ge "$MIN_FREE" ] && [ "$free" -gt "$best_free" ]; then
      best_idx="$i"
      best_free="$free"
    fi
  done

  if [ -z "$best_idx" ]; then
    log "no free GPU yet (need >= ${MIN_FREE} MiB free and no other compute app)"
    sleep "$POLL"
    continue
  fi

  UUID=$(nvidia-smi --query-gpu=uuid --id="$best_idx" --format=csv,noheader)
  log "GPU ${best_idx} (${UUID}) is free with ${best_free} MiB; starting the evaluation queue"

  # Phase 1: the two identifier evaluations. They are the head-to-head pair
  # behind the Table IV comparison (fine-tuned vs zero-shot) and together hold
  # about 33 GiB, which is the rule 7 waiver.
  phase1_ok=1
  pid_ft=""; pid_zs=""
  if ! [ -f "$OUT/finetuned/metrics.json" ]; then
    log "  launching fine-tuned identifier eval"
    ( run_identifier_eval finetuned \
        experiments/identifier-qwen-reds236-run1/epoch-011/identifier.yaml \
        "$OUT/finetuned.log" ) &
    pid_ft=$!
  fi
  if ! [ -f "$OUT/zeroshot/metrics.json" ]; then
    log "  launching zero-shot identifier eval"
    ( run_identifier_eval zeroshot \
        configs/identifier_zeroshot_reds236.yaml \
        "$OUT/zeroshot.log" ) &
    pid_zs=$!
  fi
  [ -n "$pid_ft" ] && { wait "$pid_ft" || phase1_ok=0; }
  [ -n "$pid_zs" ] && { wait "$pid_zs" || phase1_ok=0; }
  if [ "$phase1_ok" -eq 0 ]; then
    log "  phase 1 incomplete (see $OUT/*.log); continuing to wait"
    sleep "$POLL"
    continue
  fi

  # Phase 2: the cross-dataset assessor evaluation next to the FineVQ baseline.
  # FineVD-trained assessor (~17 GiB) + FineVQ (16.4 GiB) is again above the
  # 32 GiB combined threshold, and FineVQ on the same manifest is the
  # reference number for the same videos.
  if ! [ -f "$NT/finevd-to-konvid.json" ]; then
    log "  launching FineVD-trained assessor on the KoNViD val split"
    "${COMMON_ENV[@]}" CUDA_VISIBLE_DEVICES="$UUID" "$PY" -u -B \
      scripts/evaluate_finevq_dataset.py \
      --assessor-config experiments/assessor-internlm-finevd-run2/epoch-003/assessor.yaml \
      --manifest data/assessor/val.jsonl \
      --output "$NT/finevd-to-konvid.json" \
      > "$OUT/finevd-to-konvid.log" 2>&1 &
    pid_as=$!
    if ! [ -f "$NT/finevq-konvid-val.json" ]; then
      log "  launching FineVQ baseline on the same KoNViD val split"
      "${COMMON_ENV[@]}" CUDA_VISIBLE_DEVICES="$UUID" "$FINEVQ_PY" -u -B \
        scripts/evaluate_finevq_dataset.py \
        --assessor-config configs/assessor_finevq.yaml \
        --manifest data/assessor/val.jsonl \
        --output "$NT/finevq-konvid-val.json" \
        > "$OUT/finevq-konvid-val.log" 2>&1 &
      pid_fq=$!
    fi
    wait "$pid_as" || { log "  assessor cross-set eval failed; tail:"; tail -20 "$OUT/finevd-to-konvid.log" >> "$LOG"; }
    if [ -n "${pid_fq:-}" ]; then
      wait "$pid_fq" || log "  FineVQ baseline failed (non-fatal)"
    fi
  fi

  if queue_finished; then
    log "all evaluations finished"
    exit 0
  fi
  log "queue still incomplete; continuing to wait for a free GPU"
  sleep "$POLL"
done
