"""5-minute sliding-window GPU 0 monitor (nvidia-smi, configurable interval/window).

Usage:
    python scripts/gpu0_watch.py                 # default 5s interval, 300s window
    python scripts/gpu0_watch.py --interval 2 --window 120 --gpu 0
    python scripts/gpu0_watch.py --quiet         # suppress per-sample stdout, only print summary
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def sample(gpu: int) -> dict:
    cmd = [
        "nvidia-smi",
        f"--id={gpu}",
        "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    parts = [p.strip() for p in out.split(",")]
    if len(parts) != 5:
        return {"error": f"unexpected nvidia-smi output: {out!r}"}
    return {
        "t": datetime.now().isoformat(timespec="seconds"),
        "ts": time.time(),
        "index": int(parts[0]),
        "util_pct": float(parts[1]),
        "mem_used_mib": int(parts[2]),
        "mem_total_mib": int(parts[3]),
        "temp_c": float(parts[4]),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--interval", type=float, default=5.0, help="seconds between samples")
    p.add_argument("--window", type=float, default=300.0, help="total monitor window in seconds")
    p.add_argument("--log", type=Path, default=Path("/tmp/gpu0_watch.jsonl"))
    p.add_argument("--quiet", action="store_true", help="suppress per-sample stdout")
    args = p.parse_args()

    n_samples = max(1, int(args.window / args.interval))
    print(f"[gpu{args.gpu}_watch] interval={args.interval}s window={args.window}s "
          f"samples={n_samples} log={args.log}", flush=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("w") as f:
        for i in range(n_samples):
            s = sample(args.gpu)
            f.write(json.dumps(s) + "\n")
            f.flush()
            if not args.quiet:
                if "error" in s:
                    print(f"[t+{i*args.interval:5.0f}s] {s['error']}", flush=True)
                else:
                    print(f"[t+{i*args.interval:5.0f}s] "
                          f"util={s['util_pct']:5.1f}% "
                          f"mem={s['mem_used_mib']:>5d}/{s['mem_total_mib']}MiB "
                          f"temp={s['temp_c']:.0f}°C", flush=True)
            if i < n_samples - 1:
                time.sleep(args.interval)

    # Summary
    samples = [json.loads(l) for l in args.log.read_text().splitlines() if l]
    valid = [s for s in samples if "error" not in s]
    if not valid:
        print("no valid samples", file=sys.stderr)
        return 1

    utils = [s["util_pct"] for s in valid]
    mems = [s["mem_used_mib"] for s in valid]
    temps = [s["temp_c"] for s in valid]
    avg_util = sum(utils) / len(utils)
    avg_mem = sum(mems) / len(mems)
    avg_temp = sum(temps) / len(temps)
    # 判定
    if avg_util < 10 and avg_mem < 4096:
        verdict = "IDLE"
    elif avg_util < 30:
        verdict = "HALF_IDLE"
    else:
        verdict = "BUSY"
    print()
    print(f"=== summary ({len(valid)} samples over {args.window}s) ===")
    print(f"  util  min={min(utils):5.1f}%  avg={avg_util:5.1f}%  max={max(utils):5.1f}%")
    print(f"  mem   min={min(mems):5d}MiB avg={avg_mem:5.0f}MiB max={max(mems):5d}MiB")
    print(f"  temp  min={min(temps):5.1f}°C  avg={avg_temp:5.1f}°C  max={max(temps):5.1f}°C")
    print(f"  verdict: {verdict}  (IDLE: util<10% & mem<4GB; HALF_IDLE: util<30%; else BUSY)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
