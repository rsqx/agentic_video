"""Compare T0-T4 on the severity validation split with deterministic CPU tools."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/eval"))
from audit_restoration_risk import restore
from baseline.orchestrator.budget import ToolBudget
from baseline.orchestrator.reflection import resolve_policy
from run_paired_order_experiment import read_frames, score
from run_severity_plan_rungs import _manifest_rows


def policies(args):
    shared = {"post_commit": True, "max_task_commits": 3, "audit_risk": True}
    gate = {"risk_gate": True, "risk_limits": {"temporal_risk": args.temporal_limit}}
    partial = {**gate, "partial_recovery": True}
    stop = {"early_stop": True, "patience": args.patience, "min_gain_levels": args.min_gain}
    groups = {"T0": {}, "T1": gate, "T2": partial, "T3": stop, "T4": {**partial, **stop}}
    return {key: resolve_policy({"reflection_policy": {**shared, **policy}})
            for key, policy in groups.items()}


def run_window(frames, reference, fps, policy, limit):
    budget = ToolBudget(limit)
    result = restore(frames, fps, None, True, policy=policy, budget=budget)
    summary = result.summary
    trials = summary["trials"]
    errors = [t for t in trials if t.get("status", "").endswith("error")
              or t.get("risk", {}).get("status") == "measurement_error"]
    if errors:
        raise RuntimeError(str(errors))
    if any(t.get("retained") and t.get("risk_rejections") for t in trials):
        raise RuntimeError("a rejected candidate reached the retained state")
    actions = [row["action"] for row in summary["state_transitions"]]
    return {"quality": score(result.frames, reference), "calls": budget.used,
            "risk_rejections": sum(bool(t.get("risk_rejections")) for t in trials),
            "partial": actions.count("recover_best"), "stops": actions.count("early_stop"),
            "complete": summary["status"] == "complete", "summary": summary}


def aggregate(rows):
    metrics = {}
    for name in ("psnr", "ssim"):
        values = [row["quality"][name] for row in rows]
        metrics[name] = float(np.mean(values)) if None not in values else None
    for name in ("calls", "risk_rejections", "partial", "stops", "complete"):
        metrics[name] = sum(row[name] for row in rows)
    return metrics


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path,
                        default=ROOT / "data/benchmark/moavd-inspired-reds-severity-v1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--temporal-limit", type=float, required=True)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-gain", type=int, default=1)
    parser.add_argument("--budget", type=int, default=5)
    args = parser.parse_args()
    groups = policies(args)
    rows = _manifest_rows(args.dataset, "val")
    if not rows or args.budget < 1:
        parser.error("validation data and a positive tool budget are required")
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", {
        "split": "val", "dataset": str(args.dataset.resolve()), "budget_per_window": args.budget,
        "sources": sorted({row["source_id"] for row in rows}), "groups": groups,
        "mode": "offline engineering reflection, CPU proxy, five-level vocabulary",
        "metrics": "window mean of RGB pooled-MSE PSNR and grayscale frame-mean SSIM"})
    collected = {group: [] for group in groups}
    for row in rows:
        files, refs = [sorted(Path(row[key]).glob("*.png")) for key in ("input", "gt")]
        count = row["frame_count"]
        if len(files) != count or len(refs) != count or count < 20:
            raise ValueError(f"invalid paired geometry for {row['id']}")
        for start in (count // 2 - 10, count // 2):
            indices = range(start, start + 10)
            frames, gt = read_frames(files, indices), read_frames(refs, indices)
            window = {"id": row["id"], "start": start, "end": start + 10, "groups": {}}
            for group, policy in groups.items():
                result = run_window(frames, gt, row["fps"], policy, args.budget)
                collected[group].append(result)
                window["groups"][group] = result
            save(args.output / f"window_{len(collected['T0']):04d}.json", window)
    report = {"windows": len(collected["T0"]),
              "groups": {key: aggregate(values) for key, values in collected.items()}}
    save(args.output / "summary.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
