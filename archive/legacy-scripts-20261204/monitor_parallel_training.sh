#!/bin/bash
# Background monitor for the two parallel training tasks on GPU 5.
# Logs every INTERVAL seconds to /tmp/parallel-monitor.log; runs for DURATION
# seconds then exits. Two PIDs to track:
#   2442177 = Identifier resume (run1 -> epoch 4+)
#   2373739 = Assessor run6 (fresh, epoch 1+)
DURATION=7200
INTERVAL=600
LOG=/tmp/parallel-monitor.log
RUN1_PID=2442177
RUN6_PID=2373739
GPU=GPU-719f554c-85eb-0c60-6eff-2f9f059a9a71
PROJ=/data1/rrj/code/agentic_video
END=$(( $(date +%s) + DURATION ))
echo "=== monitor started at $(date '+%Y-%m-%d %H:%M:%S') ===" > "$LOG"
echo "  tracking run1_resume=$RUN1_PID run6=$RUN6_PID gpu=$GPU" >> "$LOG"

while [ "$(date +%s)" -lt "$END" ]; do
  TS=$(date '+%Y-%m-%d %H:%M:%S')
  {
    echo
    echo "=== $TS ==="
    # Identifier resume
    if kill -0 $RUN1_PID 2>/dev/null; then
      echo "  [run1_resume] ALIVE: $(ps -o etime,stat,pcpu -p $RUN1_PID | tail -1 | tr -s ' ')"
      tail -1 "$PROJ/experiments/identifier-qwen-reds236-run1/progress.jsonl" 2>/dev/null \
        | /data1/rrj/conda_envs/agentic_video/bin/python -I -c "
import json, sys
for line in sys.stdin:
    d = json.loads(line)
    print(f'    epoch {d.get(\"epoch\")} | phase {d.get(\"phase\")} | samples {d.get(\"samples\")}/{d.get(\"total_samples\")} | updates {d.get(\"updates\")} | loss {d.get(\"loss\"):.4g} | peak {d.get(\"peak_cuda_allocated_gib\")} GiB')
"
    else
      echo "  [run1_resume] DEAD at $TS"
    fi
    # Assessor run6
    if kill -0 $RUN6_PID 2>/dev/null; then
      echo "  [run6] ALIVE: $(ps -o etime,stat,pcpu -p $RUN6_PID | tail -1 | tr -s ' ')"
      tail -1 "$PROJ/experiments/assessor-internlm-run6/progress.jsonl" 2>/dev/null \
        | /data1/rrj/conda_envs/agentic_video/bin/python -I -c "
import json, sys
for line in sys.stdin:
    d = json.loads(line)
    print(f'    epoch {d.get(\"epoch\")} | phase {d.get(\"phase\")} | samples {d.get(\"samples\")}/{d.get(\"total_samples\")} | updates {d.get(\"updates\")} | loss {d.get(\"loss\"):.4g} | language {d.get(\"language_loss\"):.4g} | quality {d.get(\"quality_loss\"):.4g} | peak {d.get(\"peak_cuda_allocated_gib\")} GiB')
"
    else
      echo "  [run6] DEAD at $TS"
    fi
    # GPU + monitor status
    nvidia-smi --id "$GPU" --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader \
      | awk -F, '{gsub(/^ +| +$/,"",$0); print "  [gpu5] used "$1" / total "$2" | util "$3"%"}'
    R1_STATE=$(/data1/rrj/conda_envs/agentic_video/bin/python -c "import json; print(json.load(open('$PROJ/experiments/identifier-qwen-reds236-run1-monitor/state.json')).get('status','unknown')" 2>/dev/null)
    R6_STATE=$(/data1/rrj/conda_envs/agentic_video/bin/python -c "import json; print(json.load(open('$PROJ/experiments/assessor-internlm-run6-monitor/state.json')).get('status','unknown')" 2>/dev/null)
    echo "  [monitors] run1=$R1_STATE run6=$R6_STATE"
  } >> "$LOG" 2>&1
  sleep "$INTERVAL"
done
echo
echo "=== monitor stopped at $(date '+%Y-%m-%d %H:%M:%S') ===" >> "$LOG"
