#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

gpu_index="${1:-}"
training_pid="${2:-}"
gpu_filter=()
if [[ -n "$gpu_index" ]]; then
    gpu_filter=(-i "$gpu_index")
fi
max_utilization=10
if [[ -n "$gpu_index" && -n "$training_pid" ]]; then
    max_utilization=100
fi

out=experiments/identifier-four-level-baseline-100x2-20261215
mkdir -p "$out"
exec 9>"$out/launcher.lock"
flock -n 9

if [[ -n "$training_pid" ]]; then
    printf '%s 等待 GPU %s 上的训练进程 %s 结束\n' "$(TZ=Asia/Shanghai date -Is)" "$gpu_index" "$training_pid"
    while kill -0 "$training_pid" 2>/dev/null; do
        sleep 15
    done
fi

while :; do
    cards="$(nvidia-smi "${gpu_filter[@]}" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits)"
    gpu="$(awk -F, -v max_util="$max_utilization" '$2+0 >= 30000 && $3+0 <= max_util {print $1; exit}' <<< "$cards")"
    if [[ -n "$gpu" ]]; then
        sleep 10
        status="$(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)"
        if awk -F, -v max_util="$max_utilization" '$1+0 >= 30000 && $2+0 <= max_util {ok=1} END {exit !ok}' <<< "$status"; then
            break
        fi
    fi
    printf '%s 等待 GPU %s 提供至少 30000 MiB 可用显存\n' "$(TZ=Asia/Shanghai date -Is)" "${gpu_index:-任意}"
    sleep 60
done

checkpoint=
if [[ -s "$out/checkpoint.txt" ]]; then
    read -r checkpoint < "$out/checkpoint.txt"
else
    for candidate in experiments/identifier-qwen-reds236-run2-fourlevel/epoch-*/identifier.yaml; do
        folder="${candidate%/*}"
        if [[ -s "$candidate" && -s "$folder/training.json" && -s "$folder/adapter/adapter_model.safetensors" ]]; then
            checkpoint="$candidate"
        fi
    done
    test -n "$checkpoint"
    printf '%s\n' "$checkpoint" > "$out/checkpoint.txt"
fi
printf '%s GPU %s checkpoint %s\n' "$(TZ=Asia/Shanghai date -Is)" "$gpu" "$checkpoint"
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
runner=(/data1/rrj/conda_envs/agentic_video/bin/python -B -u scripts/run/compare_identifier_baselines.py
        --four-only --four-checkpoint "$checkpoint" --limit 100 --seed 20261215)
"${runner[@]}" --manifest /data0/rrj/datasets/agentic-video-identifier-reds-v2/test.jsonl --output "$out/non-temporal"
"${runner[@]}" --temporal --manifest data/benchmark/moavd-inspired-reds-temporal-v1/test.jsonl --output "$out/temporal"
