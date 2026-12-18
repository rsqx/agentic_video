#!/usr/bin/env bash
# Evaluate the four-level Identifier checkpoints on the MoA-VR same-geometry split.
#
# Stage 1  classification  evaluate_identifier.py       (8-way severity, no tools)
# Stage 2  restoration     compare_identifier_baselines (real tools, whole-clip PSNR)
#
# Both stages run per checkpoint, so an interrupted run resumes from the last
# finished checkpoint. Escape hatches: CHECKPOINTS / LIMIT / SKIP_CLASSIFY /
# SKIP_PSNR / STAGE_ONLY.
set -euo pipefail

cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=/data1/rrj/conda_envs/agentic_video/bin/python

DATASET=data/benchmark/moavd-inspired-reds-v1-identifier-fourlevel
MANIFEST="$DATASET/manifest.jsonl"
OUT=${OUT:-experiments/identifier-moavd-fourlevel-20261216}
CKPTS=${CHECKPOINTS:-"epoch-015 epoch-010 epoch-008"}
LIMIT=${LIMIT:-}
MIN_FREE=30000
MAX_UTIL=10
MAX_ATTEMPTS=${MAX_ATTEMPTS:-8}
BACKOFF_SECONDS=${BACKOFF_SECONDS:-60}
# A stage that dies this fast did not get far enough to hit a real performance
# problem; most likely a co-tenant took the card under us. Back off before retrying.
FAST_FAILURE_SECONDS=120
# Reserve before loading: the model load takes minutes and only a few GiB
# are allocated for most of it, which is exactly the window a co-tenant's
# standby watcher needs. 28 GiB is comfortably above the 7B bf16 weights
# plus activations, and below the 30 GiB the gate demands be free.
EVAL_RESERVE_GIB=${EVAL_RESERVE_GIB:-28}

RUN=$(ls -d experiments/*-reds236-run2-fourlevel | head -1)
test -n "$RUN" || { echo "cannot find the run2 four-level output directory" >&2; exit 2; }
test -f "$MANIFEST" || { echo "missing manifest $MANIFEST" >&2; exit 2; }
test -f "$DATASET/audit.json" || { echo "missing $DATASET/audit.json" >&2; exit 2; }
mkdir -p "$OUT"
exec 9>"$OUT/launcher.lock"
flock -n 9

stamp() { TZ=Asia/Shanghai date -Is; }

# Number of compute processes on a card, addressed by UUID so it cannot be
# confused with a CUDA_VISIBLE_DEVICES remap. "No processes" is the only reading
# that satisfies rule 5; it is checked separately from free memory because a card
# can be simultaneously busy and have room for us.
count_compute_procs() {
    local n
    n=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true)
    printf '%s' "${n:-0}"
}

# Sets GPU in the current shell. Written as a loop, not via $(pick_gpu): a command
# substitution runs in a subshell, and killing the parent then leaves that subshell
# alive still holding the flock on fd 9 -- which silently blocks every relaunch.
wait_for_idle_gpu() {
    # Two consecutive confirmations at least one poll apart: a single sample can
    # catch another user's standby watcher in the instant before it allocates.
    local previous="" cards candidate status
    while :; do
        cards=$(nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits)
        candidate=$(awk -F, -v min="$MIN_FREE" -v max="$MAX_UTIL" \
              '$2+0 >= min && $3+0 <= max {print $1; exit}' <<<"$cards")
        if [[ -n "$candidate" && "$candidate" == "$previous" ]]; then
            status=$(nvidia-smi -i "$candidate" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
            if awk -F, -v min="$MIN_FREE" -v max="$MAX_UTIL" \
                 '$1+0 >= min && $2+0 <= max {ok=1} END {exit !ok}' <<<"$status"; then
                # Free memory alone cannot tell "nobody is here" from "one of many
                # small jobs happens to fit". Rule 5 says the card must have no
                # other compute process, so require that outright; MIN_FREE stays
                # as the rule-6 headroom check.
                if [[ $(count_compute_procs "$candidate") -ne 0 ]]; then
                    previous=""
                    printf '%s GPU %s has %s other compute process(es), skipping\n' \
                        "$(stamp)" "$candidate" "$(count_compute_procs "$candidate")" >&2
                    sleep 30
                    continue
                fi
                GPU=$candidate
                return
            fi
        fi
        previous=$candidate
        printf '%s waiting for a GPU with >=%s MiB free and <=%s%% util\n' \
            "$(stamp)" "$MIN_FREE" "$MAX_UTIL"
        sleep 30
    done
}

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export EVAL_RESERVE_GIB

mkdir -p "$OUT/logs"
current_gpu=""

# Run one job, re-picking a card and retrying when it dies.
#
# Retrying is the point: the carrier gate can only observe a card as idle. Right
# after we claim it, another user's standby watcher may allocate into the same
# card and our process is the one that dies (usually a CUDA OOM at model load).
# That is contention, not a defect in the job, so the same command is worth
# repeating on a different card. MAX_ATTEMPTS bounds it either way.
#
# Every attempt is teed to its own log: without the captured text a silent
# schema failure would be retried MAX_ATTEMPTS times for no reason, and the
# evidence for why would be gone.
run_job() {
    local label=$1; shift
    local attempt=0 status start elapsed log
    while :; do
        attempt=$((attempt + 1))
        if (( attempt > MAX_ATTEMPTS )); then
            printf '%s %s exhausted %s attempts -> giving up\n' "$(stamp)" "$label" "$MAX_ATTEMPTS"
            return 4
        fi
        if [[ -z $current_gpu ]]; then
            wait_for_idle_gpu
            current_gpu=$GPU
            printf '%s GPU %s selected (attempt %s for %s)\n' "$(stamp)" "$current_gpu" "$attempt" "$label"
        fi
        export CUDA_VISIBLE_DEVICES="$current_gpu"
        log="$OUT/logs/$label-attempt$attempt.log"
        printf '%s %s attempt %s on GPU %s -> %s\n' "$(stamp)" "$label" "$attempt" "$current_gpu" "$log"
        start=$(date +%s)
        set +e
        "$@" 2>&1 9>&- | tee "$log"
        status=${PIPESTATUS[0]}
        set -e
        elapsed=$(( $(date +%s) - start ))
        if (( status == 0 )); then
            printf '%s %s done in %ss\n' "$(stamp)" "$label" "$elapsed"
            return 0
        fi
        # The card we chose is no longer ours until we can prove otherwise.
        current_gpu=""
        local reason="unclassified failure"
        if grep -qiE "cannot reserve|EVAL_RESERVE_GIB" "$log"; then
            reason="could not reserve memory at launch (card already contested)"
        elif grep -qiE "out of memory|OutOfMemoryError|CUDA error: out of memory" "$log"; then
            reason="CUDA OOM (card taken under us)"
        fi
        printf '%s %s attempt %s failed status=%s after %ss: %s\n' \
            "$(stamp)" "$label" "$attempt" "$status" "$elapsed" "$reason"
        if (( elapsed < FAST_FAILURE_SECONDS )); then
            printf '%s backing off %ss before retrying\n' "$(stamp)" "$BACKOFF_SECONDS"
            sleep "$BACKOFF_SECONDS"
        fi
    done
}

# classify writes its report only at the end, so a killed attempt leaves an empty
# directory that would now fail with FileExistsError. Clear it before retrying.
classify_job() {   # <config> <report>
    local config=$1 report=$2
    if [[ -s "$report/metrics.json" ]]; then
        printf '%s classify already complete: %s\n' "$(stamp)" "$report"
        return 0
    fi
    [[ -e "$report" ]] && rm -rf "$report"
    run_job "classify-$(basename "$(dirname "$report")")-$(basename "$report")" \
        "$PY" -B -u scripts/eval/evaluate_identifier.py \
        --config "$config" --manifest "$MANIFEST" --output "$report" --allow-seen-sources
}

psnr_job() {       # <config> <output>
    local config=$1 target=$2
    local run=(--moavd --four-only --four-checkpoint "$config" --manifest "$MANIFEST" --output "$target")
    [[ -n $LIMIT ]] && run+=(--limit "$LIMIT")
    # compare_identifier_baselines re-reads finished cases and skips them, so a
    # retry continues the interrupted run instead of starting over.
    run_job "psnr-$(basename "$target")" "$PY" -B -u scripts/run/compare_identifier_baselines.py "${run[@]}"
}

do_classify=yes
do_psnr=yes
[[ -n ${SKIP_CLASSIFY:-} ]] && do_classify=no
[[ -n ${SKIP_PSNR:-} ]] && do_psnr=no
if [[ -n ${STAGE_ONLY:-} ]]; then
    do_classify=no
    do_psnr=no
    case $STAGE_ONLY in
        classify) do_classify=yes ;;
        psnr)     do_psnr=yes ;;
        *) printf 'unknown STAGE_ONLY=%s\n' "$STAGE_ONLY" >&2; exit 2 ;;
    esac
fi

for checkpoint in $CKPTS; do
    config="$RUN/$checkpoint/identifier.yaml"
    test -s "$config" || { printf 'missing checkpoint %s\n' "$config" >&2; exit 2; }
    printf '%s ===== %s =====\n' "$(stamp)" "$checkpoint"
    if [[ $do_classify == yes ]]; then
        mkdir -p "$OUT/classify"
        classify_job "$config" "$OUT/classify/$checkpoint"
    fi
    if [[ $do_psnr == yes ]]; then
        psnr_job "$config" "$OUT/psnr/$checkpoint"
    fi
done
printf '%s all stages finished\n' "$(stamp)"
