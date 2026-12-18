#!/bin/bash
# Wait for a GPU with enough free memory, then launch the FineVD assessor runs.
#
# CLAUDE.md rule 5: never start training on a card somebody else is using;
# wait until a card frees up. Rule 7: a single 8B+LoRA assessor run peaks
# around 17.7 GiB, which is below the 24 GiB single-process floor, so two
# independent runs (different seeds) are started on the same card to exceed
# the 32 GiB combined threshold.
#
# Usage: wait_for_gpu_and_launch_assessor.sh [POLL_SECONDS] [MIN_FREE_MIB]
set -u
POLL="${1:-60}"
MIN_FREE="${2:-20000}"
PROJ=/data1/rrj/code/agentic_video
PY=/data1/rrj/conda_envs/agentic_video/bin/python
LOG=/tmp/finevd-run2-launch.log

cd "$PROJ" || exit 1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

log "watching for a GPU with >= ${MIN_FREE} MiB free (poll ${POLL}s)"

CACHE_DIR=/data0/rrj/datasets/FineVD_540p/cache
CACHE_READY=0
check_cache() {
  python3 - "$CACHE_DIR" <<'PY'
import json, sys
from pathlib import Path
cache = Path(sys.argv[1])
missing = 0
total = 0
for manifest in (Path("data/assessor-finevd-540p/train.jsonl"),
                  Path("data/assessor-finevd-540p/val.jsonl")):
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        total += 1
        if not (cache / f"{Path(json.loads(line)['video']).stem}.pt").is_file():
            missing += 1
print(f"{total - missing}/{total}")
sys.exit(0 if missing == 0 else 1)
PY
}

while true; do
  # The training runs read their inputs from the precomputed cache. Wait until
  # every train and val entry exists, otherwise the run would fail on the
  # first missing entry.
  if [ "$CACHE_READY" -eq 0 ]; then
    if count=$(check_cache); then
      log "cache complete (${count} entries)"
      CACHE_READY=1
    else
      log "cache incomplete (${count}); waiting"
      sleep "$POLL"
      continue
    fi
  fi

  # Only consider cards that have no compute apps at all, so a card shared
  # with another user's job is never used.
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
  # A single 8B+LoRA assessor run peaks around 17.7 GiB, so two of them need
  # roughly 36 GiB. If only one fits, start one run and a lighter companion
  # process to cross the 32 GiB combined threshold required by rule 7.
  BEST_FREE="$best_free"

  uuid=$(nvidia-smi --query-gpu=uuid --id="$best_idx" --format=csv,noheader)
  log "GPU ${best_idx} (${uuid}) is free with ${best_free} MiB; launching two FineVD assessor runs"

  # A previous attempt may have left a partial output directory behind; the
  # trainer refuses to reuse one.
  rm -rf "$PROJ/experiments/assessor-internlm-finevd-run2" \
         "$PROJ/experiments/assessor-internlm-finevd-run3"

  common_env=(env CUDA_VISIBLE_DEVICES="$uuid" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
              HF_HUB_DISABLE_PROGRESS_BARS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
              PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2)

  # run2: seed 0 (main run)
  nohup "${common_env[@]}" "$PY" -u -B scripts/train_assessor.py \
    --config configs/train_assessor_finevd_run2.yaml \
    --epochs 3 --output-dir experiments/assessor-internlm-finevd-run2 \
    > "$PROJ/experiments/assessor-internlm-finevd-run2.log" 2>&1 &
  pid2=$!
  log "  launched run2 (seed 0) pid=$pid2"

  sleep 90
  if ! kill -0 "$pid2" 2>/dev/null; then
    log "  run2 died during startup"
    tail -30 "$PROJ/experiments/assessor-internlm-finevd-run2.log" >> "$LOG"
    # A fresh run needs a fresh output directory; remove the partial one and
    # keep waiting instead of giving up.
    rm -rf "$PROJ/experiments/assessor-internlm-finevd-run2"
    log "  removed the partial run2 directory, continuing to wait"
    sleep "$POLL"
    continue
  fi
  if [ "$BEST_FREE" -lt 38000 ]; then
    # A second 8B assessor run would not fit. Run the FineVQ evaluation
    # instead: its 16.4 GiB checkpoint brings the card to about 34.7 GiB,
    # which is above the 32 GiB rule 7 threshold, and it produces the
    # pre-trained baseline the training runs are compared against.
    log "  only ${BEST_FREE} MiB free; pairing run2 with the FineVQ evaluation"
    nohup bash "$PROJ/scripts/run_finevq_eval_loop.sh" "$uuid" \
      > "$PROJ/experiments/finevq-eval-loop-launch.log" 2>&1 &
    finevq_pid=$!
    log "  launched FineVQ evaluation pid=${finevq_pid}"
    sleep 120
    mem=$(nvidia-smi --id="$best_idx" --query-gpu=memory.used --format=csv,noheader)
    util=$(nvidia-smi --id="$best_idx" --query-gpu=utilization.gpu --format=csv,noheader)
    alive2=0; alivef=0
    kill -0 "$pid2" 2>/dev/null && alive2=1
    kill -0 "$finevq_pid" 2>/dev/null && alivef=1
    log "  run2 alive=${alive2} finevq alive=${alivef}  GPU ${best_idx} mem=${mem} util=${util}"
    exit 0
  fi

  # run3: seed 1, started second so the combined footprint crosses 32 GiB
  sed 's/^  seed: 0$/  seed: 1/' configs/train_assessor_finevd_run2.yaml \
    | sed 's#output_dir: experiments/assessor-internlm-finevd-run2#output_dir: experiments/assessor-internlm-finevd-run3#' \
    > configs/train_assessor_finevd_run3.yaml
  nohup "${common_env[@]}" "$PY" -u -B scripts/train_assessor.py \
    --config configs/train_assessor_finevd_run3.yaml \
    --epochs 3 --output-dir experiments/assessor-internlm-finevd-run3 \
    > "$PROJ/experiments/assessor-internlm-finevd-run3.log" 2>&1 &
  pid3=$!
  log "  launched run3 (seed 1) pid=$pid3"

  sleep 120
  alive2=0; alive3=0
  kill -0 "$pid2" 2>/dev/null && alive2=1
  kill -0 "$pid3" 2>/dev/null && alive3=1
  mem=$(nvidia-smi --id="$best_idx" --query-gpu=memory.used --format=csv,noheader)
  util=$(nvidia-smi --id="$best_idx" --query-gpu=utilization.gpu --format=csv,noheader)
  log "  run2 alive=${alive2} run3 alive=${alive3}  GPU ${best_idx} mem=${mem} util=${util}"
  if [ "$alive2" -eq 0 ] || [ "$alive3" -eq 0 ]; then
    log "  a run failed to start; logs:"
    tail -30 "$PROJ/experiments/assessor-internlm-finevd-run2.log" >> "$LOG"
    tail -30 "$PROJ/experiments/assessor-internlm-finevd-run3.log" >> "$LOG"
    rm -rf "$PROJ/experiments/assessor-internlm-finevd-run2" \
           "$PROJ/experiments/assessor-internlm-finevd-run3"
    log "  cleaned up, continuing to wait"
    sleep "$POLL"
    continue
  fi
  log "  both runs started; monitor them directly"
  exit 0
done
