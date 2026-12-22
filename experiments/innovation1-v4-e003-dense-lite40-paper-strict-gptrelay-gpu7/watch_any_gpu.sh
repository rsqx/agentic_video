#!/bin/bash
# Long-running status log for the any-GPU lease.
#
# One line per minute to gpu-waiter-watch.log so an unattended night is
# reconstructable afterwards. It does NOT exit when the waiter dies: the
# supervisor restarts it, and a monitor that quits on the first blip would stop
# recording exactly when the log matters. It exits only when the queue reports
# `finished`, or after the timeout.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WLOG=$HERE/gpu-waiter-watch.log
first_a=0

for _ in $(seq 1 720); do
    lease=$(python3 -c "
import json
try: s=json.load(open('$HERE/gpu-waiter-state.json'))
except Exception: s={}
print(s.get('stage'), s.get('gpu_index'), (s.get('gpu_uuid') or '')[:16], s.get('returncode'))
" 2>/dev/null)
    queue=$(python3 -c "
import json
try: s=json.load(open('$HERE/v4/state.json'))
except Exception: s={}
print(s.get('stage'), s.get('group'), s.get('attempt'))
" 2>/dev/null)
    a_done=$(grep -cE '^A [0-9]+ .* complete [0-9.]+$' "$HERE/v4/A.log" 2>/dev/null)
    f_done=$(grep -cE '^F [0-9]+ .* complete [0-9.]+$' "$HERE/v4/F.log" 2>/dev/null)
    alive=$(pgrep -fc "wait_for_memory_below.py --name innovation1-paper-strict-any" 2>/dev/null)
    sup=$(pgrep -fc "supervise_any_gpu.sh" 2>/dev/null)
    used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null \
           | awk -F', ' '{printf "%s:%s ", $1, $2}')
    printf '%s lease=[%s] queue=[%s] A=%s F=%s waiter=%s sup=%s gpu=[%s]\n' \
        "$(date +%T)" "$lease" "$queue" "${a_done:-0}" "${f_done:-0}" \
        "${alive:-0}" "${sup:-0}" "$used" >> "$WLOG"
    if [ "${a_done:-0}" -ge 1 ] && [ "$first_a" -eq 0 ]; then
        first_a=1
        printf '%s MARK first A sample complete\n' "$(date +%T)" >> "$WLOG"
    fi
    case " $lease " in
        *" finished "*) printf '%s MARK lease finished\n' "$(date +%T)" >> "$WLOG"; exit 0;;
    esac
    sleep 60
done
printf '%s MARK watch timeout after 12h\n' "$(date +%T)" >> "$WLOG"
