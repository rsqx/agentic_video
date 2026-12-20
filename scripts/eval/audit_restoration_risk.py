"""CPU validation pilot for paired reflection diagnostics on the severity val split."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/run"))
from run_local_restoration_ablation import (
    ProxyIdentifier, ProxyAssessor, ProxyGain, ProxyDenoise, build_loop, load_config)
from run_paired_order_experiment import score, read_frames
from run_severity_plan_rungs import _manifest_rows
from tool_oracle import _trial_finding, _verdict, METRIC_DEFAULTS


def restore(frames, fps, work, audit, *, policy=None, budget=None):
    cfg = load_config(ROOT / "configs/baseline_p0.yaml")
    cfg["agents"]["identifier"].update(
        type="stub", sample_stride=1, severity_schema="five_level",
        severity_levels=["very low", "low", "medium", "high", "very high"])
    cfg["agents"]["router"].update(type="offline", execution_mode="reflection",
                                   with_rollback=True, with_reschedule=True, with_retrieval=False)
    cfg["inference"]["save_intermediates"] = audit
    cfg["orchestrator"] = {"reflection_policy": {"audit_risk": audit, **(policy or {})}}
    loop = build_loop(cfg, identifier=ProxyIdentifier(), assessor=ProxyAssessor(),
                      toolbox={"brightening": [ProxyGain()], "denoising": [ProxyDenoise()]})
    try:
        return loop.restore_frames(frames, fps, work=work, budget=budget)
    finally:
        loop.close()


def load_artifact(work, record):
    path = work / record["path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"artifact hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as data:
        return list(data["frames"])


def compare(work, source, reference, fps):
    baseline = restore(source, fps, None, False)
    audited = restore(source, fps, work, True)
    for key in ("state_transitions", "call_counts", "pending_tasks", "completed_tasks"):
        if baseline.summary[key] != audited.summary[key]:
            raise ValueError(f"shadow scoring affected {key} at {work}")
    np.testing.assert_array_equal(baseline.frames, audited.frames)
    retained = source
    version = 0
    for trial in audited.summary["trials"]:
        if trial["status"] in ("error", "verification_error", "assessment_error"):
            raise RuntimeError(str(trial))
        if not trial.get("candidate_frames"):
            continue
        before = load_artifact(work, trial["round_before"])
        if trial["version_before"] != version:
            raise ValueError("unexpected input version")
        np.testing.assert_array_equal(before, retained)
        output = load_artifact(work, trial["candidate_frames"])
        start, end = score(before, reference), score(output, reference)
        delta = {key: end[key] - start[key] if None not in (end[key], start[key]) else None
                 for key in ("psnr", "ssim")}
        trial["marginal_delta"] = delta
        trial["marginal_verdict"] = _verdict(dict(delta, lpips=None), METRIC_DEFAULTS)
        trial["finding"] = _trial_finding(trial)
        if trial["retained"]:
            retained, version = output, trial["version_after"]
    np.testing.assert_array_equal(retained, audited.frames)
    (work / "summary.json").write_text(json.dumps(audited.summary, indent=2, allow_nan=False))
    return audited.summary["trials"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path,
                        default=ROOT / "data/benchmark/moavd-inspired-reds-severity-v1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rows = _manifest_rows(args.dataset, "val")
    args.output.mkdir(parents=True, exist_ok=False)
    trials = []
    windows = []
    for row in rows:
        source, gt = [sorted(Path(row[key]).glob("*.png")) for key in ("input", "gt")]
        count = row["frame_count"]
        if len(source) != count or len(gt) != count or count < 20:
            raise ValueError(f"unexpected geometry: {row['id']}")
        for start in (count // 2 - 10, count // 2):
            work = args.output / f"{row['id']}-{start}"
            work.mkdir()
            indices = range(start, start + 10)
            trials.extend(compare(work, read_frames(source, indices), read_frames(gt, indices),
                                  row["fps"]))
            windows.append(work.name)
    measured = [t for t in trials if "marginal_verdict" in t]
    report = {"protocol": "CPU proxy, offline reflection, val midpoint +/-10 frames",
              "sources": sorted({row["source_id"] for row in rows}), "windows": windows,
              "thresholds": METRIC_DEFAULTS, "candidates": len(measured),
              "statuses": Counter(t["status"] for t in trials),
              "risk": Counter(t["risk"]["status"] for t in measured),
              "retained": Counter(t["retained_action"] for t in measured if t["retained"]),
              "marginal": Counter(t["marginal_verdict"] for t in measured),
              "findings": Counter(t["finding"] for t in measured if t["finding"])}
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
