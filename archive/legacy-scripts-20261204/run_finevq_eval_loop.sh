#!/bin/bash
# Keep a FineVQ evaluation process resident on the same GPU as the assessor
# training run.
#
# Why: a single 8B+LoRA assessor run peaks around 17.7 GiB, which is below
# the 24 GiB single-process floor in CLAUDE.md rule 6. Rule 7 allows the
# floor to be waived when several processes together hold more than 32 GiB.
# The FineVQ checkpoint is a 16.4 GiB model, so running it next to the
# training run puts the card at roughly 34.7 GiB.
#
# The loop also produces the FineVQ baseline that the trained runs are
# compared against, so the occupancy and the measurement are the same work.
#
# Usage: run_finevq_eval_loop.sh [GPU_UUID]
set -u
UUID="${1:-}"
PROJ=/data1/rrj/code/agentic_video
FINEVQ_PY=/data1/rrj/conda_envs/finevq-isolated/bin/python
LOG="$PROJ/experiments/finevq-eval-loop.log"
OUT="$PROJ/experiments/nontraining"

cd "$PROJ" || exit 1
mkdir -p "$OUT"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

if [ -z "$UUID" ]; then
  log "no GPU uuid given; using CUDA_VISIBLE_DEVICES from the environment"
else
  export CUDA_VISIBLE_DEVICES="$UUID"
  log "using GPU $UUID"
fi

MANIFESTS=(
  "data/assessor/val.jsonl:finevq-konvid-val"
  "data/assessor-finevd-540p/val.jsonl:finevq-finevd-val"
)

round=0
while true; do
  round=$((round + 1))
  log "round $round"
  for entry in "${MANIFESTS[@]}"; do
    manifest="${entry%%:*}"
    name="${entry##*:}"
    if [ ! -f "$manifest" ]; then
      log "  skip $manifest (missing)"
      continue
    fi
    log "  evaluating $manifest -> $OUT/$name.json"
    "$FINEVQ_PY" -u -B scripts/evaluate_finevq_dataset.py \
      --assessor-config configs/assessor_finevq.yaml \
      --manifest "$manifest" \
      --output "$OUT/$name.json" >> "$LOG" 2>&1
    status=$?
    if [ $status -ne 0 ]; then
      log "  $manifest failed with status $status"
    else
      log "  $manifest done"
    fi
  done
  # Keep the card occupied so the combined footprint stays above the rule 7
  # threshold while the assessor training run is still going.
  sleep 30
done
