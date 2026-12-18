"""Score one task's candidate tools against GT, offline, on named cases.

Why this exists
---------------
The closed loop can only report what the gate accepted. A rejected candidate
leaves no output behind, so "did this tool help?" is not answerable from a run
directory -- the final frames are the input again, and the delta is 0.000 by
construction. This script throws away the loop and asks the question directly:
run each tool once on the case's own input and score the result against GT.

GT is a measuring instrument here and nothing else. Nothing in this script
writes back into a run, and no run should ever read its output: a pipeline that
peeked at GT would score perfectly and be worthless.

What it does *not* measure
--------------------------
Single-step effect only. A tool that helps alone can hurt in combination (an
over-brightening after a derain), and two neutral tools can compose into an
improvement. This is a per-step diagnostic, not a ceiling on what the loop
could reach, and it is not an upper bound on the pipeline either.

Usage
-----
    python -B scripts/eval/tool_gt_probe.py \
        --task deraining --operations rain \
        --dataset data/benchmark/gt-composite-v1 \
        --output experiments/nontraining/tool-gt-rainmamba.json
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

METRICS = ("psnr", "ssim", "lpips")


def _load_manifest(dataset):
    dataset = Path(dataset)
    rows = [json.loads(line) for line in
            (dataset / "manifest.jsonl").read_text().splitlines() if line.strip()]
    for row in rows:
        for key in ("degraded_path", "gt_path"):
            value = Path(row[key])
            row[key] = str(value if value.is_absolute() else dataset / value)
    return rows


def _select(rows, operations):
    """Cases whose injected operations are exactly ``operations``, in any order."""
    want = sorted(operations)
    return [row for row in rows if sorted(row.get("operations") or []) == want]


def _score(frames, gt, *, device, stride):
    from baseline.evaluation import evaluate_frames
    if len(frames) != len(gt):
        raise ValueError(f"frame count differs: {len(frames)} vs {len(gt)}")
    if frames[0].shape != gt[0].shape:
        raise ValueError(f"shape differs: {frames[0].shape} vs {gt[0].shape}")
    report = evaluate_frames(frames, gt, device=device, alignment="strict",
                             sample_stride=stride)
    values = report.get("metrics", {})
    return {name: values.get(name) for name in METRICS}


def _delta(after, before):
    out = {}
    for name in METRICS:
        a, b = after.get(name), before.get(name)
        out[name] = None if a is None or b is None else a - b
    return out


def probe(*, task, operations, dataset, device, stride, tools=None, config=None,
          cases=None):
    from baseline.config import load_config
    from baseline.media import read_media
    from baseline.tools import load_toolbox

    cfg = load_config(config or ROOT / "configs/moa_vr.yaml")
    toolbox = load_toolbox(cfg["toolbox"])
    if task not in toolbox:
        raise SystemExit(f"task {task!r} not in toolbox: {sorted(toolbox)}")
    candidates = [tool for tool in toolbox[task]
                  if tools is None or tool.tool_name in tools]
    if not candidates:
        raise SystemExit(f"no candidate matched tools={tools}")

    rows = _select(_load_manifest(dataset), operations)
    if cases:
        rows = [row for row in rows if row["case_id"] in set(cases)]
    if not rows:
        raise SystemExit(f"no case with operations {operations} in {dataset}")

    results = []
    for row in rows:
        case_id = row["case_id"]
        print(f"\n=== {case_id}  ops={row['operations']}  "
              f"{row['height']}x{row['width']}x{row['frame_count']}", flush=True)
        degraded, fps = read_media(row["degraded_path"])
        gt, gt_fps = read_media(row["gt_path"])
        if not np.isclose(fps, gt_fps, rtol=1e-5, atol=.01):
            raise ValueError(f"{case_id}: fps {fps} vs GT {gt_fps}")
        baseline = _score(degraded, gt, device=device, stride=stride)
        print(f"  input      psnr {baseline['psnr']:.3f}  ssim {baseline['ssim']:.4f}  "
              f"lpips {baseline['lpips']:.4f}", flush=True)
        case = {"case_id": case_id, "operations": row["operations"],
                "geometry": [row["height"], row["width"], row["frame_count"]],
                "input": baseline, "tools": []}
        for tool in candidates:
            name = tool.tool_name
            entry = {"tool": name}
            started = time.monotonic()
            try:
                output = tool.run([frame.copy() for frame in degraded], fps=fps)
                elapsed = time.monotonic() - started
                metrics = _score(output, gt, device=device, stride=stride)
                entry.update(metrics=metrics, delta=_delta(metrics, baseline),
                             seconds=round(elapsed, 2),
                             frames_out=len(output), status="ok")
                d = entry["delta"]
                print(f"  {name:<22} psnr {metrics['psnr']:.3f} ({d['psnr']:+.3f})  "
                      f"ssim {d['ssim']:+.4f}  lpips {d['lpips']:+.4f}  "
                      f"{elapsed:6.1f}s", flush=True)
            except Exception as error:
                entry.update(status="error", error_type=type(error).__name__,
                             error=str(error), seconds=round(time.monotonic() - started, 2))
                print(f"  {name:<22} ERROR {type(error).__name__}: {error}", flush=True)
            case["tools"].append(entry)
        results.append(case)
    return {"task": task, "operations": operations, "dataset": str(dataset),
            "config": str(config or ROOT / "configs/moa_vr.yaml"),
            "ground_truth_role": "diagnostic only; never read by the pipeline",
            "cases": results, "summary": _summarise(results)}


def _summarise(results):
    """Mean GT effect per tool, over cases where it produced output."""
    by_tool = {}
    for case in results:
        for entry in case["tools"]:
            bucket = by_tool.setdefault(entry["tool"], {"n": 0, "errors": 0,
                                                        "psnr": [], "ssim": [], "lpips": []})
            if entry["status"] != "ok":
                bucket["errors"] += 1
                continue
            bucket["n"] += 1
            for name in METRICS:
                value = (entry.get("delta") or {}).get(name)
                if value is not None:
                    bucket[name].append(value)
    out = {}
    for tool, bucket in by_tool.items():
        summary = {"n": bucket["n"], "errors": bucket["errors"]}
        for name in METRICS:
            values = bucket[name]
            summary[name] = {
                "mean": round(float(np.mean(values)), 4) if values else None,
                "median": round(float(np.median(values)), 4) if values else None,
                "better": sum(1 for v in values if (v > 0.05 if name != "lpips" else v < -0.0005)),
                "worse": sum(1 for v in values if (v < -0.05 if name != "lpips" else v > 0.0005)),
            }
        out[tool] = summary
    return out


def _render(report):
    lines = [f"# Tool GT probe: {report['task']}", "",
             f"cases with operations {report['operations']}: "
             f"{len(report['cases'])}", "",
             "Single-step GT effect per tool. The pipeline never reads this; it is a "
             "diagnostic, not a gate.", "",
             "| tool | n | err | dPSNR mean | median | better | worse |",
             "|---|---|---|---|---|---|---|"]
    for tool, s in sorted(report["summary"].items(),
                          key=lambda kv: (kv[1]["psnr"]["mean"] is None,
                                          -(kv[1]["psnr"]["mean"] or 0))):
        p = s["psnr"]
        lines.append(f"| `{tool}` | {s['n']} | {s['errors']} "
                     f"| {_f(p['mean'])} | {_f(p['median'])} | {p['better']} | {p['worse']} |")
    lines += ["", "## Per case", ""]
    for case in report["cases"]:
        lines += [f"### `{case['case_id']}`", "",
                  f"input: PSNR {case['input']['psnr']:.3f}, "
                  f"SSIM {case['input']['ssim']:.4f}, LPIPS {case['input']['lpips']:.4f}", "",
                  "| tool | dPSNR | dSSIM | dLPIPS | status |",
                  "|---|---|---|---|---|"]
        for entry in case["tools"]:
            d = entry.get("delta") or {}
            lines.append(f"| `{entry['tool']}` | {_f(d.get('psnr'))} | {_f(d.get('ssim'))} "
                         f"| {_f(d.get('lpips'))} | {entry['status']} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def _f(value):
    return "n/a" if value is None else f"{value:+.4f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True)
    parser.add_argument("--operations", nargs="+", required=True,
                        help="exact injected operations of the cases to probe")
    parser.add_argument("--dataset", type=Path,
                        default=ROOT / "data/benchmark/gt-composite-v1")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--tools", nargs="*", default=None)
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--metric-stride", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    report = probe(task=args.task, operations=args.operations, dataset=args.dataset,
                   device=args.device, stride=args.metric_stride, tools=args.tools,
                   config=args.config, cases=args.cases)
    output = args.output or ROOT / "experiments/nontraining/tool-gt-probe.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    if args.markdown:
        args.markdown.write_text(_render(report))
    print(json.dumps(report["summary"], indent=2)[:2000])


if __name__ == "__main__":
    main()
