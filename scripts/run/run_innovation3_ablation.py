"""Paired innovation-3 V4 runs and CPU-only plan validation."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/run")]
from run_paired_order_experiment import score

from baseline.config import load_config
from baseline.data.identifier import IdentifierDataset
from baseline.media import read_media
from baseline.orchestrator.budget import ToolBudget
from baseline.orchestrator.factory import build_loop
from baseline.orchestrator.reflection.sampling import distribution, sample_windows


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def windows(suite, limit, suite_name):
    manifest = ROOT / suite["manifests"]["main"]
    rows = [row for row in IdentifierDataset(manifest).rows if row["split"] == "test"]
    sample_limit = 888 if suite_name == "experience" else limit
    selected = sample_windows(rows, length=suite["window_frames"], stratified=True,
                              limit=sample_limit, seed=suite["seed"])
    if len(selected) < 2:
        raise ValueError("need at least two held-out windows")
    return selected


def group_windows(suite, suite_name, selected):
    if suite_name != "experience":
        return selected
    requested = set(suite["suites"]["experience"]["window_operations"])
    matching = [(row, info) for row, info in selected
                if set(info["operations"]) == requested]
    if not matching:
        raise ValueError("no held-out windows match the frozen experience-library scope")
    return matching


def plan(suite, selected, suite_name):
    group = suite["suites"][suite_name]
    samples = group_windows(suite, suite_name, selected)
    return {
        suite_name: {
            "window_count": len(samples),
            "source_count": len({row["source_group"] for row, _ in samples}),
            "distribution": distribution(samples),
            "budget_per_window": suite["budget_per_window"],
            "group_runs": len(group["groups"]),
            "tool_sets_fixed_within_suite": True,
            "paired_window_ids": [f"{row['id']}:{info['window'][0]}-{info['window'][1]}"
                                  for row, info in samples],
            "groups": list(group["groups"]),
            "contrasts": group["contrasts"],
        }
    }


def run_group(cfg, samples, output):
    settings = cfg["innovation3_experiment"]
    policy = cfg["orchestrator"]["reflection_policy"]
    if "experience_path" in policy and not Path(policy["experience_path"]).is_file():
        raise FileNotFoundError("Experience ablation requires a frozen validation library")
    if cfg["agents"]["router"]["type"] != "offline" and not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("Feedback group needs DEEPSEEK_API_KEY")
    loop = build_loop(cfg)
    records = []
    try:
        cache = {}
        for row, info in samples:
            if row["id"] not in cache:
                inputs, in_fps = read_media(row["video"], fps=row["fps"])
                refs, _ = read_media(row["gt"], fps=row["gt_fps"])
                if len(inputs) != row["frame_count"] or len(refs) != row["gt_frame_count"]:
                    raise ValueError(f"frame count mismatch: {row['id']}")
                cache[row["id"]] = inputs, refs, in_fps
            inputs, refs, fps = cache[row["id"]]
            start, end = info["window"]
            frames, gt = inputs[start:end], refs[start:end]
            budget = ToolBudget(settings["max_tool_calls_per_window"])
            result = loop.restore_frames([frame.copy() for frame in frames], fps, budget=budget)
            quality = score(result.frames, gt)
            trials = result.summary["trials"]
            records.append({
                "id": row["id"], "source_group": row["source_group"],
                "window": info["window"], "operations": info["operations"],
                "interval": info["interval"], "composition": info["composition"],
                "quality": quality, "status": result.summary["status"],
                "budget": budget.report(), "tool_calls": budget.used,
                "tool_seconds": sum((t.get("seconds") or {}).get("tool", 0.) for t in trials),
                "risk_rejections": sum(bool(t.get("risk_rejections")) for t in trials),
                "partial_recoveries": sum(t.get("retained_action") == "recover_best" for t in trials),
                "lookahead_calls": sum("lookahead" in t for t in trials),
                "early_stops": sum(t.get("action") == "early_stop"
                                   for t in result.summary["state_transitions"]),
                "router_cost": result.summary.get("router_cost"),
                "trials": trials, "transitions": result.summary["state_transitions"],
            })
    finally:
        loop.close()
    summary = {
        "group": settings["group"], "suite": settings["suite"],
        "window_count": len(records),
        "psnr_db_mean": float(np.mean([r["quality"]["psnr"] for r in records
                                       if r["quality"]["psnr"] is not None])),
        "ssim_mean": float(np.mean([r["quality"]["ssim"] for r in records
                                    if r["quality"]["ssim"] is not None])),
        "tool_calls": sum(r["tool_calls"] for r in records),
        "tool_seconds": sum(r["tool_seconds"] for r in records),
        "risk_rejections": sum(r["risk_rejections"] for r in records),
        "partial_recoveries": sum(r["partial_recoveries"] for r in records),
        "lookahead_calls": sum(r["lookahead_calls"] for r in records),
        "early_stops": sum(r["early_stops"] for r in records),
        "complete": sum(r["status"] == "complete" for r in records),
        "incomplete": sum(r["status"] != "complete" for r in records),
    }
    output.mkdir(parents=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (output / "windows.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    return summary


def runtime_preflight(cfg):
    """Refuse accidental CPU-only pseudo-runs of the configured real models."""
    from baseline.tools import load_toolbox

    toolbox = load_toolbox(cfg["toolbox"])
    names = {name for tools in cfg["toolbox"].get("image_tools", {}).values() for name in tools}
    assets = []
    for task, tools in toolbox.items():
        for tool in tools:
            if tool.tool_name in names:
                report = tool.availability() if hasattr(tool, "availability") else {"status": "available"}
                if report["status"] == "unavailable":
                    raise RuntimeError(f"{task}/{tool.tool_name}: {report.get('reason')}")
                assets.append(report)
    devices = [cfg["agents"]["identifier"].get("device"),
               cfg["agents"]["assessor"].get("device")]
    devices.extend(cfg["toolbox"]["models"][name].get("device") for name in names)
    if any(str(device).startswith("cuda") for device in devices):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("GPU inference is unavailable. Use --plan-only to validate this design.")
    return assets


def contrast_report(output, summaries, definitions):
    reports = []
    for control, treatment, modules in definitions:
        left_path = output / control / "windows.json"
        right_path = output / treatment / "windows.json"
        left = {f"{r['id']}:{r['window'][0]}-{r['window'][1]}": r
                for r in json.loads(left_path.read_text())}
        right = {f"{r['id']}:{r['window'][0]}-{r['window'][1]}": r
                 for r in json.loads(right_path.read_text())}
        keys = sorted(left.keys() & right.keys())
        if len(keys) != len(left) or len(keys) != len(right):
            raise ValueError(f"{control}/{treatment}: paired windows differ")
        rows = [{"window_id": key,
                 **{metric: (right[key]["quality"][field] - left[key]["quality"][field]
                             if right[key]["quality"][field] is not None
                             and left[key]["quality"][field] is not None else None)
                    for metric, field in (("delta_psnr_db", "psnr"), ("delta_ssim", "ssim"))},
                 "delta_tool_calls": right[key]["tool_calls"] - left[key]["tool_calls"],
                 "delta_tool_seconds": right[key]["tool_seconds"] - left[key]["tool_seconds"]}
                for key in keys]
        reports.append({
            "control": control, "treatment": treatment, "changed_modules": modules,
            "paired_windows": len(rows),
            "mean_delta_psnr_db": float(np.mean([r["delta_psnr_db"] for r in rows])),
            "mean_delta_ssim": float(np.mean([r["delta_ssim"] for r in rows])),
            "mean_delta_tool_calls": float(np.mean([r["delta_tool_calls"] for r in rows])),
            "mean_delta_tool_seconds": float(np.mean([r["delta_tool_seconds"] for r in rows])),
            "per_window": rows,
        })
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=ROOT / "configs/ablations/innovation3/v4.yaml")
    parser.add_argument("--suite", choices=("main", "experience", "feedback"), required=True)
    parser.add_argument("--limit", type=int, default=96)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--llm", default="deepseek", choices=("deepseek", "glm", "myds"))
    args = parser.parse_args()
    if args.limit < 2 or (not args.plan_only and args.output is None):
        parser.error("limit must be at least two; an actual run also needs --output")
    config = yaml.safe_load(args.config.read_text())
    if args.suite not in config["suites"]:
        parser.error(f"unknown suite {args.suite}")
    selected = windows(config, args.limit, args.suite)
    comparison = plan(config, selected, args.suite)
    if args.plan_only:
        if args.suite == "experience":
            db = ROOT / config["suites"]["experience"]["modules"]["prior"]["experience_path"]
            comparison["experience"]["library_ready"] = db.is_file()
        if args.suite == "feedback":
            comparison["feedback"]["api_key_ready"] = bool(os.environ.get("DEEPSEEK_API_KEY"))
        print(json.dumps(comparison, indent=2))
        return 0

    group_names = config["suites"][args.suite]["groups"]
    group_path = args.config.parent / f"{args.suite}_{next(iter(group_names))}.yaml"
    preflight = load_config(group_path, backend=args.llm if args.suite == "feedback" else None)
    runtime_preflight(preflight)
    if args.suite == "experience":
        db = Path(preflight["orchestrator"]["reflection_policy"]["experience_path"])
        if not db.is_file():
            raise FileNotFoundError(f"freeze validation experience before running: {db}")
    if args.suite == "feedback" and not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("feedback suite needs DEEPSEEK_API_KEY")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    protocol = {"suite": args.suite, "selection": comparison[args.suite],
                "seed": config["seed"], "budget_per_window": config["budget_per_window"],
                "config_sha256": digest(args.config),
                "manifest_sha256": digest(ROOT / config["manifests"][args.suite]),
                "backend": args.llm if args.suite == "feedback" else "offline",
                "training": False, "split": "test",
                "metrics": "RGB pooled-MSE PSNR and grayscale frame-mean SSIM"}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    groups = group_names
    summaries = {}
    try:
        for group in groups:
            group_path = args.config.parent / f"{args.suite}_{group}.yaml"
            cfg = load_config(group_path, backend=args.llm if args.suite == "feedback" else None)
            summary = run_group(cfg, group_windows(config, args.suite, selected),
                                output / group)
            summaries[group] = summary
            print(group, summary, flush=True)
    except BaseException:
        (output / "partial.json").write_text(json.dumps(summaries, indent=2) + "\n")
        raise
    (output / "summary.json").write_text(json.dumps(
        {"protocol": protocol, "groups": summaries,
         "contrasts": contrast_report(output, summaries,
                                      config["suites"][args.suite]["contrasts"])},
        indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
