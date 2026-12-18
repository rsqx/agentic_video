#!/bin/bash
# Start the Assessor (InternLM3-8B) training pipeline after Identifier converges.
# This is launched by continue_identifier_training.py via --on-stopped-cmd.
# It must be safe to re-run; it refuses to start a fresh training if a previous
# Assessor training is still running.
set -e
cd /data1/rrj/code/agentic_video

GPU_UUID="GPU-2808d88e-73b1-7351-a33d-39412546505a"
ASSESSOR_CONFIG="configs/train_assessor_konvid.yaml"
ASSESSOR_OUT="experiments/assessor-internlm-run2"
MONITOR_DIR="${ASSESSOR_OUT}-monitor"
MAX_TOTAL_EPOCHS=12
PATIENCE=2
THRESHOLD="1e-4"

mkdir -p "$MONITOR_DIR"
LOG_PREFIX="[assessor-pipeline $(date '+%Y-%m-%d %H:%M:%S')]"

echo "$LOG_PREFIX waiting for $GPU_UUID to be free..."
WAITED=0
while [ $WAITED -lt 120 ]; do
  APPS=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null \
    | grep -c "$GPU_UUID" || true)
  if [ "$APPS" = "0" ]; then
    break
  fi
  echo "$LOG_PREFIX $GPU_UUID still has $APPS app(s); waiting 30s"
  sleep 30
  WAITED=$((WAITED + 1))
done

APPS=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null \
  | grep -c "$GPU_UUID" || true)
if [ "$APPS" != "0" ]; then
  echo "$LOG_PREFIX ERROR: $GPU_UUID still has $APPS app(s) after 1 hour; aborting"
  exit 1
fi
echo "$LOG_PREFIX $GPU_UUID is free"

# Refuse to start if an Assessor training is already running (avoid double-launch).
RUNNING=$(ps -eo args= --no-headers 2>/dev/null \
  | grep "train_assessor.py" | grep -c "$ASSESSOR_CONFIG" || true)
if [ "$RUNNING" != "0" ]; then
  echo "$LOG_PREFIX Assessor training already running; not starting a new one"
  exit 0
fi

# Refuse if a previous run already produced epoch-001 (so we don't trample it).
if [ -d "$ASSESSOR_OUT/epoch-001/adapter" ]; then
  echo "$LOG_PREFIX $ASSESSOR_OUT already has epoch-001; not starting (use --resume if intended)"
  exit 0
fi

echo "$LOG_PREFIX starting Assessor training"
nohup /data1/rrj/conda_envs/agentic_video/bin/python -u -B \
  scripts/train_assessor.py \
  --config "$ASSESSOR_CONFIG" \
  --output-dir "$ASSESSOR_OUT" \
  --epochs "$MAX_TOTAL_EPOCHS" \
  > "$MONITOR_DIR/train.out" 2>&1 &
TRAIN_PID=$!
echo "$LOG_PREFIX Assessor training pid=$TRAIN_PID"
echo "$LOG_PREFIX waiting 15s for training to start before launching monitor"
sleep 15

# Refuse to start a duplicate monitor.
RUNNING_MON=$(ps -eo args= --no-headers 2>/dev/null \
  | grep "continue_identifier_training.py" | grep -c "$ASSESSOR_CONFIG" || true)
if [ "$RUNNING_MON" != "0" ]; then
  echo "$LOG_PREFIX Assessor monitor already running; not starting a new one"
  exit 0
fi

echo "$LOG_PREFIX starting Assessor monitor"
nohup /data1/rrj/conda_envs/agentic_video/bin/python -u -B \
  scripts/continue_identifier_training.py \
  --config "$ASSESSOR_CONFIG" \
  --output-dir "$ASSESSOR_OUT" \
  --max-total-epochs "$MAX_TOTAL_EPOCHS" \
  --patience "$PATIENCE" \
  --threshold "$THRESHOLD" \
  --gpu-uuid "$GPU_UUID" \
  > "$MONITOR_DIR/monitor.out" 2>&1 &
MONITOR_PID=$!
echo "$LOG_PREFIX Assessor monitor pid=$MONITOR_PID"
echo "$LOG_PREFIX pipeline started"
