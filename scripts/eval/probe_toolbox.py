"""Probe every unique configured tool, persisting each result as it finishes."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from baseline.config import load_config
from baseline.tools import load_toolbox
from baseline.tools.local import LOCAL_REGISTRY

# CLI-only adapters need real frames; they have no model-loading-only path.
CLI_TOOLS = {"drbnet", "realbasicvsr", "realesrgan", "vrt_denoise", "vrt_deblur", "vrt_sr"}


def probe_cli(tool, name):
    """Run the production CLI path and validate count, scale and FPS.

    Every parameter comes from the YAML (`probe_size`/`probe_sizes`, `tile`,
    `tile_overlap`, `scale`, `min_input_size`).  The probe must not override
    them: an earlier version forced 256px inputs and `tile=[0,0,0]` for non-SR
    RVRT, which hid a genuinely broken production tile size.

    `probe_sizes` runs the same production path at several input sizes, so a
    floor below the model's minimum exercises the adapter's pad-and-crop code
    rather than only the already-legal sizes.
    """
    import numpy as np
    scale = int(tool.cfg.get("scale", 1))
    sizes = tool.cfg.get("probe_sizes") or [int(tool.cfg.get("probe_size", 64))]
    count, fps = 3, 25.0
    checks = []
    for size in sizes:
        size = int(size)
        frames = [np.random.default_rng(i).integers(0, 256, (size, size, 3), dtype=np.uint8)
                  for i in range(count)]
        output, output_fps = tool.run(frames, fps=fps, return_fps=True)
        expected_shape = (size * scale, size * scale, 3)
        problems = []
        if len(output) != count:
            problems.append(f"frame count {len(output)} != {count}")
        if output[0].shape != expected_shape:
            problems.append(f"frame shape {output[0].shape} != {expected_shape}")
        if abs(output_fps - fps) > 1e-6:
            problems.append(f"fps {output_fps} != {fps}")
        if problems:
            raise RuntimeError(f"input {size}: " + "; ".join(problems))
        checks.append({"input_size": size, "output_count": len(output),
                       "output_shape": list(output[0].shape), "fps": output_fps})
    return {"tool": name, "status": "available",
            "reason": "Real three-frame CLI inference at production settings",
            "checks": checks, "input_size": checks[0]["input_size"],
            "output_count": checks[0]["output_count"],
            "output_shape": checks[0]["output_shape"], "scale": scale,
            "fps": checks[0]["fps"], "tile": tool.cfg.get("tile"),
            "tile_overlap": tool.cfg.get("tile_overlap"),
            "min_input_size": tool.cfg.get("min_input_size")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/baseline_p0.yaml"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tools", nargs="+")
    p.add_argument("--timeout", type=float, default=300)
    args = p.parse_args()
    if args.timeout <= 0:
        p.error("--timeout must be positive")
    cfg = load_config(args.config)
    tasks = {}
    for task, tools in load_toolbox(cfg["toolbox"]).items():
        for tool in tools:
            tasks.setdefault(tool.tool_name, []).append(task)
    definitions = cfg["toolbox"]["models"]
    names = list(dict.fromkeys([*tasks, *definitions]))
    if args.tools:
        if set(args.tools) - set(names):
            p.error("Unknown tools")
        names = list(dict.fromkeys(args.tools))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps({"config": str(args.config), "toolbox": cfg["toolbox"]}, indent=2))
    results = []
    for name in names:
        started = time.perf_counter()
        try:
            tool = LOCAL_REGISTRY[name]({**definitions.get(name, {}), "timeout": args.timeout})
            report = probe_cli(tool, name) if name in CLI_TOOLS or name.startswith("rvrt_") else tool.probe()
        except Exception as error:
            report = {"tool": name, "status": "unavailable", "reason": str(error),
                      "error_type": type(error).__name__}
        report.update(tasks=tasks.get(name, []), seconds=time.perf_counter()-started,
                      checked_at=datetime.now(timezone.utc).isoformat())
        results.append(report)
        with (args.output / "results.jsonl").open("a") as stream:
            stream.write(json.dumps(report, allow_nan=False)+"\n")
        print(json.dumps(report, allow_nan=False), flush=True)
    summary = {"tools": len(results), "available": sum(r["status"] == "available" for r in results),
               "results": results, "quality_validated": False}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if summary["available"] == len(results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
