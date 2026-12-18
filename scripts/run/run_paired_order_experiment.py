#!/usr/bin/env python3
"""Compare five CPU proxy orders on matched samples within each severity region."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/run")]
from baseline.orchestrator.experience import PairedOrderExperience
from run_severity_plan_rungs import _manifest_rows, _sample_indices, _ssim_frames, _psnr
from severity_proxy import ExposureGain, BilateralDenoise

ORDERS = {"identity": "", "A": "A", "B": "B", "A_then_B": "AB", "B_then_A": "BA"}


def score(frames, gt):
    if not frames or any(a.shape != b.shape for a, b in zip(frames, gt, strict=True)):
        raise ValueError("incompatible paired frames")
    mse = float(np.mean([np.mean((a.astype(np.float32) - b) ** 2)
                         for a, b in zip(frames, gt, strict=True)]))
    return {"mse": mse, "psnr": _psnr(mse), "ssim": float(np.mean(_ssim_frames(frames, gt)))}


def difference(a, b):
    return None if a is None or b is None else a - b


def measure(frames, gt, tools):
    metrics = {}
    for name, order in ORDERS.items():
        output = [frame.copy() for frame in frames]
        steps = []
        for action in order:
            started = time.perf_counter()
            output = tools[action].run(output)
            elapsed = time.perf_counter() - started
            steps.append({"tool": tools[action].tool_name, "seconds": elapsed,
                          **score(output, gt)})
        quality = ({k: steps[-1][k] for k in ("mse", "psnr", "ssim")}
                   if steps else score(output, gt))
        metrics[name] = {**quality, "steps": steps, "calls": len(steps),
                         "seconds": sum(s["seconds"] for s in steps)}
    for value in metrics.values():
        for key in ("psnr", "ssim"):
            value[key + "_gain"] = difference(value[key], metrics["identity"][key])
    return metrics


def paired_delta(metrics):
    return {key + "_delta": difference(metrics["A_then_B"][key], metrics["B_then_A"][key])
            for key in ("psnr", "ssim")}


def read_frames(files, indices):
    frames = [cv2.imread(str(files[index])) for index in indices]
    if any(frame is None for frame in frames):
        raise ValueError("unreadable paired input")
    return frames


def run_case(row, count, tools):
    started = time.perf_counter()
    source, gt = [sorted(Path(row[k]).glob("*.png")) for k in ("input", "gt")]
    n = row["frame_count"]
    if len(source) != n or len(gt) != n or n < 2:
        raise ValueError(f"{row['id']}: input/GT mismatch")
    halves = {}
    for h, (name, lo, hi) in enumerate((("first", 0, n // 2), ("second", n // 2, n))):
        indices = [lo + i for i in _sample_indices(hi - lo, min(count, hi - lo))]
        metrics = measure(read_frames(source, indices), read_frames(gt, indices), tools)
        state = {task: row["severity_plan"][deg][h] for task, deg in
                 (("brightening", "dark"), ("denoising", "noise"))}
        halves[name] = {"state": state, "indices": indices, "metrics": metrics,
                        **paired_delta(metrics)}
    whole = {}
    for name in ORDERS:
        regions = [half["metrics"][name] for half in halves.values()]
        sizes = [len(half["indices"]) for half in halves.values()]
        mse = float(np.average([r["mse"] for r in regions], weights=sizes))
        whole[name] = {"mse": mse, "psnr": _psnr(mse),
                       "ssim": float(np.average([r["ssim"] for r in regions], weights=sizes)),
                       "calls": sum(r["calls"] for r in regions),
                       "seconds": sum(r["seconds"] for r in regions)}
    return {"id": row["id"], "source_id": row["source_id"], "scenario": row["scenario"],
            "split": row["split"], "halves": halves, "metrics": whole, **paired_delta(whole),
            "seconds": time.perf_counter() - started}


def summarize(cases):
    # Cluster by source to avoid treating four variants of one clip as independent.
    groups = {}
    for case in cases:
        if case["psnr_delta"] is not None:
            groups.setdefault(case["source_id"], []).append(case["psnr_delta"])
    values = [float(np.mean(g)) for g in groups.values()]
    interval = None
    if len(values) > 1:
        samples = np.random.default_rng(42).choice(values, size=(5000, len(values)))
        interval = np.quantile(samples.mean(axis=1), [0.025, 0.975]).tolist()
    return {"cases": len(cases), "sources_scored": len(values),
            "mean_psnr_AB_minus_BA": float(np.mean(values)) if values else None,
            "source_bootstrap_95pct_ci": interval}


def library(cases):
    if not cases or any(c["split"] != "val" for c in cases):
        raise ValueError("only validation data can produce paired experience")
    records = []
    for case in cases:
        for name, half in case["halves"].items():
            if half["psnr_delta"] is None:
                continue
            records.append({"source_key": case["id"], "source_id": case["source_id"],
                            "split": case["split"], "half": name, "state": half["state"],
                            "psnr_delta": half["psnr_delta"], "ssim_delta": half["ssim_delta"],
                            "ab_seconds": half["metrics"]["A_then_B"]["seconds"],
                            "ba_seconds": half["metrics"]["B_then_A"]["seconds"]})
    payload = {"schema_version": 2, "kind": "paired_proxy_order_prior",
               "source_split": "val", "records": records}
    payload["content_sha256"] = PairedOrderExperience.checksum(payload)
    return payload


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)


def run(args):
    cv2.setNumThreads(1)
    if args.experience_output and args.split != "val":
        raise ValueError("experience priors may only be emitted from val")
    if args.experience_output and args.experience_output.resolve() == args.output.resolve():
        raise ValueError("output paths must differ")
    rows = _manifest_rows(args.dataset, args.split)[:args.limit]
    if not rows or any(r["split"] != args.split or not r["source_id"] for r in rows):
        raise ValueError("missing or inconsistent split metadata")
    if args.experience_output:
        held_out = _manifest_rows(args.dataset, "test")
        for key in ("source_id", "source_sha256"):
            if {r[key] for r in rows} & {r[key] for r in held_out}:
                raise ValueError("validation/test source overlap")
    tools = {"A": ExposureGain(), "B": BilateralDenoise()}
    cases = [run_case(row, args.frames, tools) for row in rows]
    report = {"schema_version": 2, "kind": "paired_proxy_order_experiment",
              "protocol": {"split": args.split, "orders": ORDERS, "frames_per_half": args.frames,
                           "sampling": "separate halves", "quality_reference": "GT for scoring",
                           "tools": {k: {"name": t.tool_name, **vars(t)} for k, t in tools.items()}},
              "summary": summarize(cases), "cases": cases}
    save(args.output, report)
    if args.experience_output:
        save(args.experience_output, library(cases))
    print(args.output, report["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path,
                        default=ROOT / "data/benchmark/moavd-inspired-reds-severity-v1")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experience-output", type=Path)
    args = parser.parse_args()
    if args.frames < 1 or (args.limit is not None and args.limit < 1):
        parser.error("frames and limit must be positive")
    run(args)
