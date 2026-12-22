"""Paired REDS V4 inputs and forced expert paths for offline validation."""
import hashlib
import json
import math
import time
from pathlib import Path

import cv2

from baseline.agents.identifier import resolve_levels
from baseline.data.identifier_v3 import synthesize_case
from baseline.media import read_media
from baseline.video_io import validate_frames

from .experience import state
from .risk import measure, severity_changes


def paired_window(row, start=0, length=None):
    """Read a resolved IdentifierDataset row. Preserve the full synthesis timeline."""
    count = row["frame_count"]
    end = count if length is None else start + length
    if not 0 <= start < end <= count or end - start < 2:
        raise ValueError("expected a window of at least two frames inside the clip")
    if (set(row["operations"]) & {"low frame rate", "low resolution"}
            or row["retained_indices"] != list(range(count)) or row["gt_frame_count"] != count
            or row["fps"] != row["gt_fps"]):
        raise ValueError("trajectory collection requires matching input and GT geometry")
    lo, hi = row["source_clip"]
    if row["view"] not in ("native", "flip", "reverse") or hi - lo != count or lo < 0:
        raise ValueError("invalid V4 source view or range")
    if row.get("storage") == "reds_v3_lazy":
        if (lo, hi) != (0, 100) or row["recipe"] != "white-v2":
            raise ValueError("unsupported lazy V4 recipe or source clip")
        frames, fps = synthesize_case(row)
    else:
        if row.get("storage") or Path(row["video"]).resolve() == Path(row["source_video"]).resolve():
            raise ValueError("expected a materialized clip or reds_v3_lazy")
        frames, fps = read_media(row["video"], fps=row["fps"])
    validate_frames(frames, expected_count=count)
    if fps != row["fps"] or list(frames[0].shape) != row["input_shape"]:
        raise ValueError("manifest disagrees with input geometry")
    reference = []
    for index in range(start, end):
        source_index = hi - 1 - index if row["view"] == "reverse" else lo + index
        path = Path(row["source_video"]) / f"{source_index:08d}.png"
        frame = cv2.imread(str(path))
        if frame is None or frame.shape != frames[0].shape:
            raise ValueError(f"invalid paired GT frame {path}")
        reference.append(cv2.flip(frame, 1) if row["view"] == "flip" else frame)
    return frames[start:end], reference, fps


def select_tools(loop, choices):
    selected = []
    for degradation, name in choices:
        if degradation in ("low frame rate", "low resolution"):
            raise ValueError("only same-geometry restoration is supported")
        task = loop._deg_to_subtask(degradation)
        matches = [tool for tool in loop._candidates(task) if tool.tool_name == name]
        if len(matches) != 1:
            raise ValueError(f"expected one configured expert for {degradation}={name}")
        tool = matches[0]
        if hasattr(tool, "availability"):
            report = tool.availability()
            if report["status"] == "unavailable":
                raise ValueError(f"{name}: {report.get('reason')}")
        selected.append((task, tool))
    if not selected or len({tool.tool_name for _, tool in selected}) != len(selected):
        raise ValueError("provide distinct degradation=tool pairs")
    return selected


def _delta(after, before):
    return {k: after[k] - before[k] if None not in (before[k], after[k]) else None
            for k in ("psnr", "ssim")}


def collect_window(loop, row, selected, score, *, start=0, length=None, retries=0,
                   previous=None, checkpoint=None):
    """Run each prefix once. No online agent or tool receives the reference."""
    if row["split"] != "val":
        raise ValueError("reflection experience requires validation rows")
    source, gt, fps = paired_window(row, start, length)
    cfg = loop.cfg["agents"]["identifier"]
    levels = resolve_levels(cfg)
    stride = cfg.get("sample_stride", 8)
    initial = loop.identifier.evaluate(source, sample_stride=stride, fps=fps)
    initial_quality = score(source, gt)
    if not state(initial, levels, []) or initial_quality["psnr"] is None:
        raise ValueError("unscorable input or incomplete initial diagnosis")
    case = {"id": row["id"], "source_id": row["source_id"], "split": row["split"],
            "source_group": row.get("source_group") or row["source_id"],
            "view": row["view"], "source_sha256": row["source_sha256"],
            "operations": row["operations"], "segments": row["segments"],
            "window": [start, start + len(source)], "fps": fps, "input_metrics": initial_quality,
            "initial_state": state(initial, levels, []), "complete": False,
            "tool_calls": 0, "errors": [], "trials": []}
    saved = {}
    if previous:
        for key in ("id", "source_sha256", "window", "input_metrics", "initial_state"):
            if previous[key] != case[key]:
                raise ValueError(f"resume mismatch: {key}")
        case.update(tool_calls=previous["tool_calls"], errors=list(previous["errors"]))
        saved = {tuple(t["path"]): t for t in previous["trials"]}

    def persist():
        case["trials"] = list(saved.values())
        if checkpoint:
            checkpoint(case)

    def step(task, tool, frames, checks, quality, history):
        started = time.perf_counter()
        output = loop._run_tool(tool, frames, fps)
        elapsed = time.perf_counter() - started
        loop._validate_tool_output(tool, output, len(frames), fps=fps)
        if len(output) != len(gt) or output[0].shape != gt[0].shape:
            raise ValueError(f"{tool.tool_name} changed frame count or resolution")
        verified = loop.identifier.evaluate(output, sample_stride=stride, fps=fps)
        loop._verification_severity(verified, task)
        assessment = loop.assessor.assess(output, focus=task)
        if not math.isfinite(assessment["raw_score"]) or not state(verified, levels, []):
            raise ValueError("invalid expert assessment or diagnosis")
        risk = measure(frames, output)
        risk.update(severity_changes(checks, verified, levels, task, loop._deg_to_subtask))
        metrics = score(output, gt)
        if metrics["psnr"] is None or risk.get("status") not in ("measured", "partial"):
            raise ValueError("unscorable output or missing risk evidence")
        trial = {"round": len(history) + 1, "task": task, "tool": tool.tool_name,
                 "path": history + [tool.tool_name], "status": "explored", "retained": False,
                 "reflection_state": state(checks, levels, history),
                 "verification_evaluations": verified, "assessment": assessment,
                 "risk": risk, "seconds": {"tool": elapsed},
                 "quality": metrics, "marginal_delta": _delta(metrics, quality),
                 "cumulative_delta": _delta(metrics, initial_quality)}
        loop._record_worker_cleanup(trial, tool)
        if not history:
            digest = hashlib.sha256()
            for frame in output:
                digest.update(frame.tobytes())
            trial["output_sha256"] = digest.hexdigest()
        return output, trial

    def attempt(task, tool, frames, checks, quality, history, parent_task=None):
        path = (*history, tool.tool_name)
        for _ in range(retries + 1):
            case["tool_calls"] += 1
            try:
                output, trial = step(task, tool, frames, checks, quality, history)
                if path in saved:
                    if (trial["output_sha256"] != saved[path]["output_sha256"]
                            or state(trial["verification_evaluations"], levels, list(path)) !=
                            state(saved[path]["verification_evaluations"], levels, list(path))):
                        raise ValueError("resumed prefix differs from saved output or diagnosis")
                    return output, saved[path]
                if history:
                    joint = measure(source, output)
                    if joint.get("status") not in ("measured", "partial"):
                        raise ValueError("missing joint risk evidence")
                    joint.update(severity_changes(initial, trial["verification_evaluations"],
                                                  levels, parent_task, loop._deg_to_subtask))
                    trial["branch"] = {"task": parent_task, "parent_tool": history[0],
                                       "reflection_state": case["initial_state"], "risk": joint,
                                       "marginal_delta": trial["cumulative_delta"]}
                json.dumps(trial, allow_nan=False)
            except Exception as exc:  # noqa: BLE001 - isolate arbitrary expert failures
                case["errors"].append({"path": list(path), "call": case["tool_calls"],
                                       "type": type(exc).__name__, "message": str(exc)})
                persist()
                continue
            saved[path] = trial
            persist()
            return output, trial
        return None

    expected = set()
    for task, tool in selected:
        prefix = (tool.tool_name,)
        children = [(t, other) for t, other in selected if t != task]
        paths = {prefix, *(prefix + (other.tool_name,) for _, other in children)}
        expected.update(paths)
        if paths.issubset(saved):
            continue
        # Rebuild intermediate pixels only for an unfinished subtree.
        result = attempt(task, tool, source, initial, initial_quality, [])
        if result is None:
            continue
        first, parent = result
        for next_task, next_tool in children:
            if prefix + (next_tool.tool_name,) in saved:
                continue
            attempt(next_task, next_tool, first, parent["verification_evaluations"],
                    parent["quality"], list(prefix), task)
    case["missing_paths"] = sorted(map(list, expected - saved.keys()))
    case["complete"] = not case["missing_paths"]
    persist()
    return case
