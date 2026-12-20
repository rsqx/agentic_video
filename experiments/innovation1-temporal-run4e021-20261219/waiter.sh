#!/usr/bin/env bash
# Pick a nearly-empty card, prove the pipeline on it, then start the queue.
#
# Selection rule (user instruction, 2026-12-19): keep watching all eight cards and
# start on the first one whose *occupied* memory stays below 10 GiB. "Stays" is
# taken literally: the card must hold that state for CONFIRM consecutive polls, so
# a single sample cannot pick a card in the instant before another job allocates.
# Other tenants are allowed as long as the card stays under 10 GiB occupied: that
# leaves >37 GiB free, which is what the Identifier + real Assessor need. The
# process count is logged but no longer gates the choice (user decision 2026-12-19).
#
# Order of work is deliberate: smoke first on the chosen card, queue only if the
# smoke exits 0. The previous run burned 219 incomplete records proving nothing.
set -uo pipefail

cd "$(dirname "$0")/../.."
ROOT=$PWD
OUT=$ROOT/experiments/innovation1-temporal-run4e021-20261219
LOG=$OUT/waiter.log
PY=/data1/rrj/conda_envs/agentic_video/bin/python

NEARLY_EMPTY_MIB=${NEARLY_EMPTY_MIB:-10240}   # 10 GiB of occupied memory
POLL=${POLL:-30}
CONFIRM=${CONFIRM:-4}                        # 4 x 30 s = 2 minutes sustained
mkdir -p "$OUT"
exec 9>"$OUT/waiter.lock"
flock -n 9

say() { printf '%s %s\n' "$(TZ=Asia/Shanghai date -Is)" "$*" | tee -a "$LOG"; }

candidate() {
    # Prints "<index> <uuid> <used> <procs>" for the first card that is sustained
    # under the threshold in this single sample; the caller applies CONFIRM.
    local idx uuid used
    nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits |
    while IFS=, read -r idx uuid used; do
        idx=${idx// /}; uuid=${uuid// /}; used=${used// /}
        (( used >= NEARLY_EMPTY_MIB )) && continue
        local n
        n=$(nvidia-smi -i "$idx" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true)
        n=${n:-0}
        printf '%s %s %s %s\n' "$idx" "$uuid" "$used" "$n"
        break
    done
}

say "waiter start: threshold used<${NEARLY_EMPTY_MIB}MiB, confirm=${CONFIRM} polls x ${POLL}s"
chosen=""; streak=0; last=""
while :; do
    read -r idx uuid used procs <<<"$(candidate)"
    if [[ -z ${uuid:-} ]]; then
        streak=0; last=""
        say "no card below ${NEARLY_EMPTY_MIB}MiB used"
        sleep "$POLL"; continue
    fi
    if [[ $uuid == "$last" ]]; then
        streak=$(( streak + 1 ))
    else
        streak=1; last=$uuid
    fi
    say "GPU$idx used=${used}MiB procs=$procs -> streak $streak/$CONFIRM"
    if (( streak >= CONFIRM )); then
        chosen=$uuid
        say "selected GPU$idx ($uuid)"
        break
    fi
    sleep "$POLL"
done

export INNOV1_GPU_UUID="$chosen"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

say "===== smoke ====="
"$PY" -Bu "$OUT/smoke.py" >> "$OUT/smoke.log" 2>&1
rc=$?
if (( rc != 0 )); then
    say "smoke FAILED (rc=$rc) -- queue not started, see $OUT/smoke.log"
    exit 3
fi
say "smoke OK"

say "===== queue ====="
nohup "$PY" -Bu "$OUT/queue.py" > "$OUT/queue.log" 2>&1 < /dev/null &
QID=$!
say "queue started pid=$QID"
wait "$QID"
say "queue exited rc=$?"
