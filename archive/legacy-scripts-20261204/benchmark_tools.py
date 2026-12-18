"""Measure per-tool restoration throughput and peak GPU memory.

The restoration stage of the pipeline is the box of candidate tools the
router picks from, so its cost is what decides whether a round fits in a
reasonable wall clock. This script runs every available tool once on a
representative clip and records the time it took and how much GPU memory
it needed.

Tools that need extra Python environments or optional CUDA extensions are
skipped when their assets are missing, and the skip is reported rather than
silently dropped.

Usage:
    python scripts/benchmark_tools.py \
        --config configs/baseline_p0.yaml \
        --clip data/identifier-smoke/clips/s00001-c000-noise-medium \
        --output experiments/nontraining/tool-perf.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from baseline.config import load_config
from baseline.media import read_media
from baseline.tools import load_toolbox


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "configs/baseline_p0.yaml")
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tasks", nargs="*", default=None,
                        help="Limit to these canonical task names")
    parser.add_argument("--max-frames", type=int, default=9)
    args = parser.parse_args()

    cfg = load_config(args.config)
    toolbox = load_toolbox(cfg["toolbox"])
    frames, fps = read_media(args.clip)
    frames = frames[:args.max_frames]
    print(f"clip: {args.clip}  frames={len(frames)}  fps={fps:.2f}", flush=True)

    results = []
    for task, tools in toolbox.items():
        if args.tasks and task not in args.tasks:
            continue
        for tool in tools:
            report = tool.availability()
            status = report.get("status")
            if status == "unavailable":
                results.append({"task": task, "tool": tool.tool_name, "status": "unavailable",
                                "reason": report.get("reason")})
                print(f"  {task:<28} {tool.tool_name:<24} unavailable", flush=True)
                continue
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            try:
                output = tool.run(frames, fps=fps)
                elapsed = time.monotonic() - started
                peak = (torch.cuda.max_memory_allocated() / 2**30) if torch.cuda.is_available() else 0.0
                shape = list(np.asarray(output[0]).shape) if output else None
                results.append({"task": task, "tool": tool.tool_name, "status": "ok",
                                "seconds": round(elapsed, 3),
                                "peak_cuda_gib": round(peak, 3),
                                "frames_in": len(frames), "frames_out": len(output),
                                "output_shape": shape})
                print(f"  {task:<28} {tool.tool_name:<24} {elapsed:7.2f}s  "
                      f"peak {peak:5.2f} GiB  {len(output)} frames", flush=True)
            except Exception as exc:
                elapsed = time.monotonic() - started
                results.append({"task": task, "tool": tool.tool_name, "status": "error",
                                "seconds": round(elapsed, 3), "error": repr(exc)[:300]})
                print(f"  {task:<28} {tool.tool_name:<24} ERROR {repr(exc)[:120]}", flush=True)

    ok = [r for r in results if r["status"] == "ok"]
    payload = {
        "clip": str(args.clip.resolve()),
        "frames": len(frames),
        "fps": fps,
        "results": results,
        "summary": {
            "ok": len(ok),
            "unavailable": sum(1 for r in results if r["status"] == "unavailable"),
            "error": sum(1 for r in results if r["status"] == "error"),
            "total_seconds": round(sum(r.get("seconds", 0.0) for r in ok), 3),
            "slowest": sorted(ok, key=lambda r: -r.get("seconds", 0.0))[:5],
        },
    }
    text = json.dumps(payload, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
        print(f"wrote {args.output}")
    print(json.dumps(payload["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
