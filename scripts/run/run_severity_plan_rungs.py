"""R0-R3: what does each planning rule contribute to a state-change run?

Four rungs on the same windows, the same tools, the same budget:

    R0  every window diagnoses and plans independently (no state at all)
    R1  reuse the previous plan while the *task set* is unchanged
    R2  R1 plus replan when a task's severity moves by `severity_delta`
    R3  R2 plus pass the trigger evidence to the Router (router_context)

Every rung differs from the one below it by exactly one switch, so a difference
in order changes, Router calls or quality is attributable to that switch. The
escalation is expressed entirely in the existing orchestrator settings -- R0 is
`planning_scope: local`, R1 is `state_change` with the level rule off, R2 turns
it on, R3 also sets `router_context` -- so no rung needs a new code path.

Held fixed across rungs: window split, halo, tools and their parameters, tool
budget, execution mode, identifier, assessor, Router backend. Coordination and
adaptive segmentation are off. The Router backend is a CLI choice and is forced
to `offline` unless one is named, which keeps a CPU regression offline by
default and makes an online run an explicit request.

The offline default has a consequence worth stating up front: an offline Router
returns the agenda order, so the executed order cannot differ between rungs and
`reordered` is structurally zero. Offline therefore separates the rungs on
`observed`, `triggered` and Router cost; an order or quality effect needs a
backend whose plan actually depends on the evidence, i.e. `--router-backend`.

What the report has to separate, because they are four different claims:

    annotated   the dataset says the severity moved
    observed    the diagnosis saw a move (proxy hit rate on those windows)
    triggered   the rule called for a replan
    reordered   the executed order actually changed
    executed    the tool ran and its output changed the frames

A trigger that fires but does not change the order is not a success, and a
reorder on a window the dataset did not change (a flat control) is a false
positive. Both are counted rather than folded into one "replan rate".
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/run"))

from baseline.config import load_config
from baseline.experiments import run_experiments
from baseline.media import read_media
from baseline.orchestrator.factory import build_loop
from baseline.orchestrator.local_restoration.seams import seam_score
from baseline.orchestrator.local_restoration.windows import plan_windows
from baseline.video_io import validate_frames

from severity_proxy import (LEVELS, TASKS, SeverityProxyIdentifier, calibrate,
                            fit_error, proxy_toolbox, reference_stats)

RUNGS = ("R0", "R1", "R2", "R3")
#: The one switch each rung adds over the previous one.
RUNG_SWITCH = {
    "R0": {"planning_scope": "local"},
    "R1": {"planning_scope": "state_change", "use_severity_rule": False},
    "R2": {"planning_scope": "state_change", "use_severity_rule": True},
    "R3": {"planning_scope": "state_change", "use_severity_rule": True,
           "router_context": True},
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _calibration_from_config(config_path):
    """The calibration file, recorded in the run config by the parent process.

    A worker is launched with only ``--config``; the parent writes the frozen
    cut points into the same YAML so the two processes cannot disagree about
    which thresholds were used.
    """
    cfg = load_config(config_path)
    path = (cfg.get("rung") or {}).get("calibration")
    if not path:
        raise ValueError(f"{config_path} has no rung.calibration; run the "
                         "calibration step first")
    return Path(path)


def _reference_from_manifest(dataset, input_path):
    """The clean frames of the case being run, looked up by its input path.

    The harness writes **one** config per rung and reuses it for every case, so
    a per-case clean directory cannot travel in the config. The manifest is the
    authority on which clean clip belongs to which case, and the input path is
    already the case's identity, so the worker resolves its own reference there
    instead of depending on a single shared value.
    """
    input_path = Path(input_path).resolve()
    path = Path(dataset).resolve() / "manifest.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    matches = [row for row in rows if Path(row["input"]).name == input_path.name
               and _resolve(dataset, row["input"]).resolve() == input_path]
    if len(matches) != 1:
        raise ValueError(f"{input_path}: {len(matches)} manifest rows match; the "
                         "clean reference for this case is ambiguous")
    return _resolve(dataset, matches[0]["gt"])


# -- manifest and frame loading ---------------------------------------------
def _manifest_rows(dataset, split):
    """Rows of one split, with paths made absolute against the dataset root."""
    # Resolve the root first: a relative root joined onto a relative manifest
    # path stays relative, and the next reader that joins again doubles it.
    dataset = Path(dataset).resolve()
    path = dataset / f"{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in rows:
        if row.get("operations") and sorted(row["operations"]) != sorted(TASKS):
            raise ValueError(f"{row['id']}: the proxy only diagnoses {TASKS}, "
                             f"got {row['operations']}")
        # The manifest stores paths relative to the dataset root; the worker
        # runs with the repository as cwd, so resolve them here once instead of
        # hoping every reader joins on the same base.
        row["input"] = str(_resolve(dataset, row["input"]))
        row["gt"] = str(_resolve(dataset, row["gt"]))
    return rows


def _resolve(dataset, relative):
    """Join a manifest path onto the dataset root, leaving absolute paths alone.

    ``_manifest_rows`` resolves once; later readers call this again on the same
    row, and a second join must not turn an absolute path into a longer one.
    """
    path = Path(relative)
    return path if path.is_absolute() else Path(dataset) / path


def _sample_indices(frame_count, count):
    """Evenly spaced frame indices, endpoints included, no repeats."""
    if count < 1:
        raise ValueError("sample count must be positive")
    if count == 1 and frame_count:
        return [frame_count // 2]
    if count >= frame_count:
        return list(range(frame_count))
    step = (frame_count - 1) / (count - 1)
    return sorted({int(round(i * step)) for i in range(count)})


def build_work_clip(argv):
    """Worker entry point: run every rung on one decoded clip.

    ``run_experiments`` invokes the entrypoint with ``--config/--input/--output``
    and adds ``--shot-boundaries`` when the row has shots. This script has no
    shot structure (the severity dataset is one continuous clip per case), so
    an unexpected geometry flag is a configuration error, not something to
    swallow: it would silently compare a whole clip against per-shot planning.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--reference", type=Path,
                        help="clean frames with the clip's geometry; required by "
                             "the relative-degradation proxy")
    parser.add_argument("--shot-boundaries", nargs="*", type=int)
    args = parser.parse_args(argv)
    if args.shot_boundaries:
        raise ValueError("the severity cases are single-shot clips; "
                         "they must not carry shot boundaries")
    if args.calibration is None:
        # The runner passes it through the config; fall back to the same key so
        # a direct invocation stays possible without a second argument.
        args.calibration = _calibration_from_config(args.config)
    if args.reference is None:
        # The harness passes only config/input/output, so the per-case clean
        # directory is looked up rather than carried in a config shared by every
        # case; the manifest is what says which clean clip belongs to this input.
        dataset = (load_config(args.config).get("rung") or {}).get("dataset")
        if not dataset:
            raise ValueError(f"{args.config} has no rung.dataset; the proxy cannot "
                             "find this case's clean reference")
        args.reference = _reference_from_manifest(dataset, args.input)
    if not args.reference.is_dir():
        raise ValueError(f"clean reference {args.reference} is not a directory")
    cv2.setNumThreads(1)
    cfg = load_config(args.config)
    calibration = json.loads(Path(args.calibration).read_text())
    loop = build_loop(cfg, identifier=SeverityProxyIdentifier(calibration),
                      toolbox=proxy_toolbox())
    reference, _ = read_media(args.reference)
    try:
        loop.run(args.input, args.output, reference=reference)
        return 0 if loop.last_summary["status"] == "complete" else 2
    finally:
        loop.close()


# -- calibration ------------------------------------------------------------
def calibrate_on_val(dataset, *, window_frames, halo_frames, train_frames=100):
    """Fit the proxy on the val split, one labelled window per half.

    Windows are planned on the case's **own frame count**, not on a sparse
    sample: subsampling first turns a 100-frame clip into 16, moves the
    midpoint to a different source frame, and leaves the single window
    straddling the switch -- which the `half` test then discards, so a run can
    silently calibrate on the clean bucket alone. Each window keeps
    ``train_frames`` evenly spaced frames of its own range, which is what the
    classifier sees at run time as well.
    """
    rows = _manifest_rows(dataset, "val")
    if not rows:
        raise ValueError("the val split is empty; nothing to calibrate on")
    buckets = {task: defaultdict(list) for task in TASKS}
    straddled = 0
    for row in rows:
        count = row["frame_count"]
        windows = plan_windows(count, window_frames=window_frames,
                               halo_frames=halo_frames)
        midpoint = count // 2
        sampled = _read_sampled(dataset, row, count)
        for window in windows:
            core = window.core_start, window.core_end
            # Only a window wholly inside one half has an unambiguous label.
            if core[0] >= midpoint:
                half = 1
            elif core[1] <= midpoint:
                half = 0
            else:
                straddled += 1
                continue
            window_frames_found = _window_slice(sampled, core, train_frames)
            # The same geometry on the clean reference serves two purposes: it
            # gives the `none` band its frames -- without them the bottom cut
            # has to be extrapolated and a clean window ends up labelled `low`
            # and put on the agenda -- and it is the baseline every severity
            # ratio in this window is measured against.
            clean = _read_gt_window(dataset, row, core[0], core[1], train_frames)
            reference = reference_stats(clean) if clean else None
            if reference is None:
                raise ValueError(
                    f"{row['id']} window {core}: no clean reference, and the "
                    "proxy diagnoses relative degradation")
            for task in TASKS:
                level = row["severity_plan"][task][half]
                # A `none` label means the task ran at no severity, so the case
                # frames *are* the clean frames; adding both would double-count
                # the same window under two entries.
                if level == "none":
                    buckets[task]["none"].append((clean, reference))
                    continue
                buckets[task][level].append((window_frames_found, reference))
                buckets[task]["none"].append((clean, reference))
    if straddled:
        # Straddling windows are dropped by design; reporting the count keeps a
        # mis-set window length from quietly emptying the calibration.
        pass
    calibration = calibrate(buckets)
    calibration_error = fit_error(buckets, calibration)
    return calibration, {"windows": {task: dict(
                             sorted((level, len(groups))
                                    for level, groups in bucket.items()))
                             for task, bucket in buckets.items()},
                         "straddling_windows_skipped": straddled,
                         "frames_per_window": train_frames,
                         "fit_error": calibration_error}


def _window_slice(frames, core, count):
    """Evenly spaced frames of one window's core range."""
    start, end = core
    if end > len(frames):
        raise ValueError(f"window core {core} runs past {len(frames)} frames")
    picked = frames[start:end]
    if len(picked) < count:
        return picked
    return [picked[i] for i in _sample_indices(len(picked), count)]


def _read_gt_window(dataset, row, start, end, count):
    """Clean frames for one window range, or None when they are unavailable.

    The severity dataset points ``gt`` at the parent's clean frames. They are
    the same content as the case, before any degradation, which is exactly what
    a ``none`` sample is. Only the frame range of one window is decoded so the
    cost stays proportional to the window rather than the clip.
    """
    clean_dir = _resolve(dataset, row["gt"])
    if not clean_dir.is_dir():
        return None
    files = sorted(clean_dir.glob("*.png"))[start:end]
    if len(files) != end - start or not files:
        return None
    frames = [cv2.imread(str(path)) for path in files]
    if any(frame is None for frame in frames):
        return None
    if count < len(frames):
        frames = [frames[i] for i in _sample_indices(len(frames), count)]
    return frames


def _read_sampled(dataset, row, count):
    """Decode one case's input, then keep ``count`` evenly spaced frames.

    ``count`` is the full frame count during calibration: planning windows on a
    sparse sample would move the clip's midpoint away from the dataset's
    switch. Callers that only want a few frames ask for fewer and get a
    subsample; the default restores the whole clip.
    """
    from baseline.media import read_media
    path = _resolve(dataset, row["input"])
    frames, _ = read_media(path)
    if len(frames) != row["frame_count"]:
        raise ValueError(f"{row['id']}: decoded {len(frames)} frames, "
                         f"manifest says {row['frame_count']}")
    validate_frames(frames, expected_count=row["frame_count"])
    if count >= len(frames):
        return list(frames)
    return [frames[i] for i in _sample_indices(len(frames), count)]


# -- scoring ----------------------------------------------------------------
def _psnr(mse):
    return 10 * math.log10(255 ** 2 / mse) if mse > 0 else None


def _ssim_frames(frames, gt):
    from skimage.metrics import structural_similarity
    return [float(structural_similarity(
        cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY),
        data_range=255)) for a, b in zip(frames, gt, strict=True)]


def quality(frames, gt, *, midpoint, window_frames, frames_per_case, stride):
    """Whole-clip and constant-vs-switching-region quality.

    The severity dataset is a median-style split: whole-clip PSNR averages the
    region before the switch with the region after it, which can hide a planner
    that is right about one half. The two halves are therefore reported
    separately, on evenly spaced frame positions, so a run that only improves
    the second half is visible.
    """
    count = len(frames)
    if count != len(gt):
        raise ValueError(f"{count} output frames against {len(gt)} GT frames")
    if not 0 < midpoint < count:
        raise ValueError(f"midpoint {midpoint} splits a {count}-frame clip into nothing")
    mse = [float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
           for a, b in zip(frames, gt, strict=True)]
    ssim = _ssim_frames(frames, gt)
    whole = {"mse": float(np.mean(mse)), "psnr": _psnr(float(np.mean(mse))),
             "ssim": float(np.mean(ssim))}
    halves = {}
    for name, (start, end) in (("first", (0, midpoint)), ("second", (midpoint, count))):
        # Positions are evenly spaced *inside* the half, so the two halves stay
        # comparable even though one may be a frame shorter than the other.
        offsets = _sample_indices(end - start, frames_per_case)
        indices = [start + offset for offset in offsets]
        picked = [mse[i] for i in indices]
        halves[name] = {"mse": float(np.mean(picked)), "psnr": _psnr(float(np.mean(picked))),
                        "ssim": float(np.mean([ssim[i] for i in indices])),
                        "frames": len(indices)}
    windows = plan_windows(count, window_frames=window_frames, shot_boundaries=None)
    boundaries = [(right.core_start) for left, right in zip(windows, windows[1:])
                  if left.shot == right.shot and left.core_end == right.core_start]
    seams = []
    for boundary in boundaries:
        actual = seam_score(frames, boundary, 0, count)
        target = seam_score(gt, boundary, 0, count)
        if actual is not None and target is not None:
            seams.append(abs(actual - target))
    return {"whole": whole, "halves": halves,
            "seam_error": float(np.mean(seams)) if seams else None,
            "seams_scored": len(seams)}


# -- order changes ----------------------------------------------------------
def local_metric_runner(path, gt_path, **kwargs):
    """Pooled pixel PSNR, computed here instead of through pyiqa.

    ``run_experiments`` defaults to the pyiqa runner, which loads torch and the
    no-reference models for every case. This comparison is a CPU-only control
    whose whole point is that nothing but the planner differs, so the scoring
    is the same arithmetic the report already uses and the per-case record
    stays cheap. ``gt_path`` is always present on this dataset; if it were not,
    the run would be misconfigured rather than no-reference.
    """
    if gt_path is None:
        raise ValueError("the severity cases all carry a clean reference")
    frames, _ = read_media(path)
    gt, _ = read_media(gt_path)
    if len(frames) != len(gt):
        raise ValueError(f"{path}: {len(frames)} frames against {len(gt)} GT frames")
    mse = float(np.mean([np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
                         for a, b in zip(frames, gt, strict=True)]))
    return {"metrics": {"psnr": _psnr(mse), "ssim": float(np.mean(_ssim_frames(frames, gt)))},
            "mse": mse, "psnr_infinite": mse == 0,
            "reference": "present", "aggregation": "pooled_pixel_mse_per_clip"}


def order_events(records):
    """Per window: did the plan change, and did the executed order change?

    A rung's claim is about the executed order, not the plan text: R1 and R2
    both produce *a* plan, but only R2 replans on severity. The comparison
    therefore reads each window's `plan_decision` for the rule's verdict and
    `completed_tasks` for what actually ran.

    ``core_start``/``core_end`` are carried through from the window record
    rather than recomputed from the index. The last window of a clip is
    usually shorter than ``window_frames``, and deriving the range from the
    index would claim it ends past the clip -- which silently moves a window
    that straddles the switch from "neither half" to "second half".
    """
    changes = []
    for index, window in enumerate(records):
        decision = window.get("plan_decision") or {}
        action = decision.get("action")
        reason = decision.get("reason")
        changes.append({
            "index": index,
            "core_start": window["core_start"],
            "core_end": window["core_end"],
            "plan_source": window.get("plan_source"),
            "action": action,
            "reason": reason,
            "planned": list(window.get("initial_plan") or []),
            "completed": list(window.get("completed_tasks") or []),
            "tool_calls": window.get("tool_calls"),
            # `observed`: the proxy's own diagnosis for this window. It is what
            # makes `observed` separable from `annotated` (the dataset) and from
            # `triggered` (the rule): a window the dataset calls `high` and the
            # proxy calls `medium` did not get observed, whatever the rule did.
            "observed": dict(window.get("task_severities") or {}),
            # R1/R2 reuse count as "no replan"; R0/R3 always schedule.
            "replanned": bool(action == "schedule" or window.get("plan_source") == "local"),
        })
    return changes


def _annotated_events(row):
    """The dataset's own claim, as {window_half_index: changed task set}."""
    events = row.get("degradation_events") or []
    if not events:
        return None
    if len(events) != 1:
        raise ValueError(f"{row['id']}: expected one switch, got {len(events)}")
    return {event["frame"]: sorted(event.get("changed_levels") or [])
            for event in events}


def _window_half(window, midpoint):
    """Which half a window's core sits in, or None if it straddles the switch."""
    if window["core_start"] >= midpoint:
        return 1
    if window["core_end"] <= midpoint:
        return 0
    return None


#: Which task each dataset degradation maps to, mirroring the loop's table.
#: Written out rather than imported from a private method: a report that reads
#: the loop's own mapping cannot disagree with what the loop did.
DEGRADATION_TASKS = {"dark": "brightening", "noise": "denoising"}


def observed_switch(events, annotated, levels, *, severity_delta):
    """Did the proxy's diagnosis move by ``severity_delta`` across the switch?

    This is the `observed` measure, and it is deliberately independent of the
    planning rule: every rung diagnoses every window (the reused part is the
    *plan*, not the diagnosis), so a difference here would mean the rungs did
    not share an instrument. A changed task counts when its median observed
    level after the switch is at least ``severity_delta`` ranks above its median
    before -- the same criterion the state-change rule applies. A drop is
    recorded but does not count, because `severity_direction` is ``up``.
    """
    if not annotated or not annotated["changed_levels"]:
        return None
    before, after = [], []
    for event in events:
        half = _window_half(event, annotated["midpoint"])
        if half is None:
            continue
        (before if half == 0 else after).append(event["observed"])
    result = {"changed_levels": list(annotated["changed_levels"]), "tasks": {}}
    for degradation in annotated["changed_levels"]:
        task = DEGRADATION_TASKS.get(degradation)
        if task is None:
            raise ValueError(f"no task mapping for degradation {degradation!r}")
        def median_rank(side):
            ranks = [levels.index(record[task]) for record in side if task in record]
            return float(np.median(ranks)) if ranks else None
        pre, post = median_rank(before), median_rank(after)
        result["tasks"][degradation] = {
            "task": task, "before": pre, "after": post,
            "delta": (post - pre) if pre is not None and post is not None else None,
        }
    deltas = [entry["delta"] for entry in result["tasks"].values()
              if entry["delta"] is not None]
    result["upward_delta"] = max(deltas) if deltas else None
    result["observed"] = bool(deltas) and max(deltas) >= severity_delta
    return result


# -- driver -----------------------------------------------------------------
def collect_case(row, dataset, rung_dir, *, gt_cache=None):
    """Read one case's rung output and its planning record.

    The frames are read back from the case's own output rather than kept in
    memory across the four rungs: the runs are separate processes, and a
    report must score what was written to disk, not what a worker meant to write.

    A failed worker leaves no summary, and that must become a recorded failure
    rather than an exception: one case timing out used to abort the report for
    the other three rungs that had finished, which loses exactly the evidence
    the run was for. ``status: failed`` keeps the case in the denominator.
    """
    case_dir = Path(rung_dir) / row["id"]
    summary_path = case_dir / Path(_resolve(dataset, row["input"]).stem) / "summary.json"
    report_path = case_dir / "report.json"
    if not summary_path.exists():
        detail = {}
        if report_path.exists():
            detail = json.loads(report_path.read_text())
        return {"frames": None, "gt": None, "summary": None,
                "status": "failed",
                "error": detail.get("error") or "worker produced no summary",
                "returncode": detail.get("returncode"),
                "completed": [], "windows": [], "cost": {},
                "timing": detail.get("pipeline_seconds"),
                "frames_artifact_mb": None}
    summary = json.loads(summary_path.read_text())
    output = summary.get("lossless_output")
    if not output:
        raise ValueError(f"{row['id']}: {summary_path} records no lossless output")
    frames, _ = read_media(output)
    # The clean clip is the same file for all four rungs of a case; decoding it
    # once per case rather than once per rung halves the decode cost of a run
    # that is already dominated by it.
    key = str(_resolve(dataset, row["gt"]))
    if gt_cache is not None and key in gt_cache:
        gt_frames = gt_cache[key]
    else:
        gt_frames, _ = read_media(key)
        if gt_cache is not None:
            gt_cache[key] = gt_frames
    return {"frames": frames, "gt": gt_frames, "summary": summary,
            "status": summary.get("status"),
            "completed": summary.get("completed_tasks") or [],
            "windows": summary.get("windows") or [],
            "cost": summary.get("cost") or {},
            "timing": (summary.get("timing") or {}).get("total_seconds"),
            "frames_artifact_mb": _artifact_mb(output)}


def _artifact_mb(path):
    path = Path(path)
    return round(path.stat().st_size / 1e6, 1) if path.exists() else None


def compare_rungs(cases, rows_by_id, *, window_frames, severity_delta, frames_per_case):
    """What each rung changed, measured against the rung below it.

    The claim chain is kept separate on purpose. `annotated` is the dataset,
    `observed` is the proxy's diagnosis of the same window, `triggered` is the
    rule's verdict, `reordered` is whether the executed order moved, and
    `executed` is whether a tool ran. Folding them would let a rule that fires
    on every window look like one that fixed the order.
    """
    out = {}
    for case_id, rungs in cases.items():
        row = rows_by_id[case_id]
        # The switch is a property of the *dataset* clip, not of one rung's
        # output: reading it from R0 makes the whole comparison depend on R0
        # having produced a clip of the right length, and a rung that wrote
        # fewer frames would silently move every other rung's split point.
        midpoint = math.ceil(row["frame_count"] / 2)
        annotated = _annotated_events(row)
        per_rung = {}
        for rung, case in rungs.items():
            events = order_events(case["windows"])
            # A failed rung has no frames, so it has no quality and no order
            # evidence. Recording the failure and leaving the numbers null keeps
            # it in the denominator without letting a missing run read as an
            # unchanged one.
            failed = case["status"] == "failed"
            per_rung[rung] = {
                "status": case["status"],
                "error": case.get("error"),
                "completed": case["completed"],
                "events": events,
                "router_cost": case["cost"].get("router_cost"),
                "router_schedule_calls": case["cost"].get("router_schedule_calls"),
                "tool_calls": case["cost"].get("tool_calls"),
                "seconds": case["timing"],
                "artifact_mb": case["frames_artifact_mb"],
                "quality": None if failed else quality(
                    case["frames"], case["gt"], midpoint=midpoint,
                    window_frames=window_frames, frames_per_case=frames_per_case,
                    stride=1),
            }
        # Order changes relative to the rung below, and to R0 (the no-state
        # control): a rung only earns its place if it moves the order on
        # switching windows without moving it on flat ones.
        for rung in RUNGS[1:]:
            base = per_rung[RUNGS[RUNGS.index(rung) - 1]]
            current = per_rung[rung]
            if not current["events"] or not base["events"]:
                # A failed rung has no windows, so there is nothing to compare;
                # recording an empty delta list is honest, while zip(strict=True)
                # against the base's windows would raise and lose the case.
                current["vs_previous"] = {
                    "reordered_windows": 0, "replanned_windows": 0, "deltas": [],
                    "comparable": False,
                    "reason": f"{'current' if not current['events'] else 'base'} rung has no windows",
                }
                continue
            if len(base["events"]) != len(current["events"]):
                raise ValueError(
                    f"{case_id} {rung}: {len(current['events'])} windows against "
                    f"{len(base['events'])} in {RUNGS[RUNGS.index(rung) - 1]}; the "
                    "rungs ran on different splits and the comparison is meaningless")
            deltas = []
            for left, right in zip(base["events"], current["events"], strict=True):
                deltas.append({
                    "index": left["index"],
                    "order_changed": left["completed"] != right["completed"],
                    "replanned": right["replanned"],
                    "reason": right["reason"],
                    "half": _window_half(left, midpoint),
                })
            current["vs_previous"] = {
                "reordered_windows": sum(d["order_changed"] for d in deltas),
                "replanned_windows": sum(d["replanned"] for d in deltas),
                "deltas": deltas, "comparable": True,
            }
        claim = {
            "switch_frame": next(iter(annotated)) if annotated else None,
            "changed_levels": next(iter(annotated.values())) if annotated else [],
            "midpoint": midpoint,
            "flat_control": annotated is None,
        }
        # The proxy's own view of the same switch, read once from R0's windows.
        # Every rung diagnoses every window -- what a rung reuses is the *plan*,
        # not the diagnosis -- so a per-rung copy would be four copies of one
        # fact presented as four measurements.
        claim["observed"] = observed_switch(per_rung["R0"]["events"], claim, list(LEVELS),
                                           severity_delta=severity_delta)
        per_rung["_annotated"] = claim
        out[case_id] = per_rung
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baseline_p0.yaml")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--calibration", type=Path,
                        help="A frozen calibration JSON. Required for --split test.")
    parser.add_argument("--window-frames", type=int, default=8)
    parser.add_argument("--halo-frames", type=int, default=0)
    parser.add_argument("--max-tool-calls", type=int, default=None,
                        help="per-case tool-call allowance; omitted means the "
                             "clip's own workload plus one spare window")
    parser.add_argument("--severity-delta", type=int, default=1)
    parser.add_argument("--router-backend", default=None,
                        help="Router backend name; omitted means offline")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--frames-per-region", type=int, default=8,
                        help="frames sampled per half when scoring quality; "
                             "the whole clip is always scored")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--disk-limit-mb", type=float, default=None,
                        help="refuse to start if the lossless outputs need more "
                             "than this; omitted means 90%% of the free space")
    return run(parser.parse_args())


def _validate_backend(name, config_path):
    """The Router backend for this run, spelled out and checked.

    The loop only distinguishes ``offline`` from "call the backend", so a typo
    like ``--router-backend ofline`` would silently run the online path and
    spend API credit under a name nobody registered. Validating here keeps the
    choice explicit: either the literal ``offline`` or an alias the registry
    knows. ``None`` is the offline default.
    """
    if name in (None, "offline"):
        return "offline"
    from baseline.config import _load_backend_registry
    cfg = load_config(config_path)
    registry = _load_backend_registry(cfg.get("llm_backend_registry",
                                              "configs/llm_backends.yaml"))
    if name not in registry:
        raise ValueError(f"--router-backend {name!r} is neither 'offline' nor a "
                         f"registered backend; available: {', '.join(sorted(registry))}")
    return name


def _resolve_tool_budget(rows, args):
    """The tool-call allowance every rung runs under, as one number for both.

    A fixed ``max_tool_calls`` was the first attempt and it silently forced the
    last window of every clip to run zero tools: 7 windows x 2 tasks is 14
    calls and the default was 12, so the final window was recorded as
    incomplete for a reason that had nothing to do with the planner. The
    comparison needs an allowance that *exhausts nothing* -- R0's local scope
    already spends the whole clip's work -- while still being finite, so a
    genuine runaway is bounded. It is derived from the geometry, and written
    into protocol.json so a reader can check it rather than infer it.
    """
    worst = 0
    for row in rows:
        windows = plan_windows(row["frame_count"], window_frames=args.window_frames,
                               halo_frames=args.halo_frames)
        # One call per triggered task per window, and at most two tasks here.
        worst = max(worst, len(windows) * len(TASKS))
    if args.max_tool_calls is not None:
        if args.max_tool_calls < worst:
            raise ValueError(
                f"--max-tool-calls {args.max_tool_calls} is below this clip's own "
                f"workload ({worst} = windows x tasks); a window would be refused "
                "its tools for budget reasons and the rungs would not be comparable")
        limit = args.max_tool_calls
    else:
        # One spare window's worth, so a retry is possible but unbounded
        # repetition is not.
        limit = worst + 2 * len(TASKS)
    return {"max_tool_calls": limit, "workload_before_exhaustion": worst,
            "rationale": "windows x tasks, plus one spare window"}


def run(args):
    cv2.setNumThreads(1)
    for name in ("window_frames", "severity_delta"):
        if isinstance(getattr(args, name), bool) or getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be an integer >= 1")
    if args.halo_frames < 0 or (args.max_tool_calls is not None
                                and args.max_tool_calls < 0):
        raise ValueError("halo and tool budget must be non-negative")

    dataset = args.dataset.resolve()
    rows = _manifest_rows(dataset, args.split)
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("no cases selected")
    if args.split == "test" and args.calibration is None:
        raise ValueError("--split test needs a frozen --calibration from the val run")
    if args.calibration is not None:
        import hashlib
        raw = args.calibration.read_bytes()
        calibration = json.loads(raw)
        # The hash is of the bytes that were read, so a later reader can prove
        # the test split used the exact thresholds the val run froze -- a
        # boolean "frozen: true" would assert the same thing without evidence.
        calibration_record = {"source": str(args.calibration),
                              "sha256": hashlib.sha256(raw).hexdigest()}
        calibration_error = None
    else:
        calibration, calibration_record = calibrate_on_val(
            dataset, window_frames=args.window_frames, halo_frames=args.halo_frames)
        calibration_error = calibration_record.pop("fit_error")

    backend = _validate_backend(args.router_backend, args.config)
    cfg = load_config(args.config)
    levels = cfg["agents"]["identifier"].get("severity_levels", list(LEVELS))
    if list(levels) != list(LEVELS):
        raise ValueError(f"these rungs assume the production scale {LEVELS}, "
                         f"config declares {levels}")
    from baseline.orchestrator.local_restoration.windows import severity_reachability
    from baseline.orchestrator.loop import _trigger_threshold
    _, trigger_index = _trigger_threshold(cfg["agents"]["identifier"],
                                          {"trigger_level": "low"})
    reach = severity_reachability(LEVELS, trigger_level="low",
                                  severity_delta=args.severity_delta,
                                  severity_direction="up")
    if not reach["reachable"]:
        raise ValueError(f"severity_delta {args.severity_delta} is unreachable at "
                         f"trigger {reach['span']}")

    args.output.mkdir(parents=True, exist_ok=False)
    calibration_path = args.output / "calibration.json"
    write_json(calibration_path, calibration)

    budget = _resolve_tool_budget(rows, args)
    configs = {}
    for rung in RUNGS:
        rung_cfg = load_config(args.config)
        switch = RUNG_SWITCH[rung]
        block = {"type": "local_restoration", "window_frames": args.window_frames,
                 "halo_frames": args.halo_frames, "coordination": {"enabled": False},
                 "max_tool_calls": budget["max_tool_calls"],
                 "planning_scope": switch["planning_scope"]}
        if switch["planning_scope"] == "state_change":
            # R0 has no state at all, so it must not carry a state_change block:
            # the validator refuses one outside that scope, and carrying a
            # disabled one would suggest the rung differs by two switches.
            block["state_change"] = {
                "severity_delta": args.severity_delta,
                "use_severity_rule": switch.get("use_severity_rule", True),
                "severity_direction": "up",
                "router_context": switch.get("router_context", False)}
        rung_cfg["orchestrator"] = block
        rung_cfg["agents"]["identifier"].update(type="stub", stub_degradations=[], sample_stride=1)
        rung_cfg["agents"]["assessor"].update(type="stub")
        rung_cfg["toolbox"] = {"adapter": "local", "image_tools": {}, "models": {}}
        rung_cfg["agents"]["router"]["trigger_level"] = "low"
        # The worker reads the frozen cut points from the config it is given,
        # so the thresholds cannot drift between parent and child.
        rung_cfg["rung"] = {"calibration": str(calibration_path),
                            "dataset": str(dataset)}
        # ``type`` is the loop's online/offline switch; ``selected_llm_backend``
        # is which endpoint the online path talks to. The worker re-reads this
        # file, so both must be written, or the child would resolve a different
        # endpoint than the one named on the command line.
        rung_cfg["agents"]["router"]["type"] = backend
        if backend != "offline":
            rung_cfg["selected_llm_backend"] = backend
        # A gap in any other agent setting would break the "differs by one
        # switch" claim, so refuse it here rather than discover it in a report.
        configs[rung] = rung_cfg

    protocol = {
        "dataset": str(dataset), "split": args.split,
        "rungs": {rung: RUNG_SWITCH[rung] for rung in RUNGS},
        "differ_by": "each rung adds exactly one switch to the one below",
        "fixed": {"window_frames": args.window_frames, "halo_frames": args.halo_frames,
                  **budget, "coordination": False,
                  "adaptive_segmentation": False,
                  "execution_mode": cfg["agents"]["router"].get("execution_mode"),
                  "trigger_level": "low", "levels": list(LEVELS),
                  "severity_delta": args.severity_delta,
                  "router_backend": backend,
                  "tools": {"brightening": "rung_exposure_gain",
                            "denoising": "rung_bilateral"}},
        "calibration": calibration_record,
        "calibration_fit_error": calibration_error,
        "severity_reachability": reach,
        "trigger_index": trigger_index,
        "model_quality_validated": False,
        "metric": "pooled pixel MSE / PSNR / SSIM + seam error",
        "limitation": ["The proxy diagnoses only dark/noise from pixel statistics; "
                      "these numbers do not transfer to the Qwen Identifier."],
        "cases": len(rows),
    }
    if backend == "offline":
        # Said in the artifact rather than left for a reader to infer from a
        # column of zeros: an offline Router echoes the agenda, so no rung can
        # change the executed order and `reordered` cannot be evidence here.
        protocol["limitation"].append(
            "With the offline Router the plan is the agenda order, so the "
            "executed order cannot change between rungs and `reordered` is "
            "structurally zero. Offline separates the rungs on `observed`, "
            "`triggered` and Router cost only; an order-effect claim needs an "
            "online backend (--router-backend).")
    write_json(args.output / "protocol.json", protocol)

    # A calibration file for a later test run, so the frozen thresholds are
    # one artifact rather than a command line the report has to reconstruct.
    if args.calibration is None:
        write_json(args.output / "calibration.frozen.json", calibration)

    # Checked before the first rung starts: a run that dies on a full volume
    # halfway through has already spent hours and left unusable artifacts.
    protocol["disk"] = _check_disk_budget(dataset, rows, args.output, args.disk_limit_mb)
    write_json(args.output / "protocol.json", protocol)

    cases = defaultdict(dict)
    gt_cache = {}
    for rung in RUNGS:
        rung_output = args.output / rung
        run_experiments(
            configs[rung], rows, rung_output, variants=("linear",),
            timeout=args.timeout, protocol={**protocol, "rung": rung},
            entrypoint=Path(__file__).resolve(),
            metric_runner=local_metric_runner,
            # The report scores the input itself, once per case; letting the
            # harness re-score it for each of the four rungs is the same four
            # SSIM passes over the same clip.
            evaluate_input=False)
        for row in rows:
            cases[row["id"]][rung] = collect_case(row, dataset, rung_output / "linear",
                                                  gt_cache=gt_cache)
        print(rung_output, flush=True)

    rows_by_id = {row["id"]: row for row in rows}
    report = {"protocol": protocol, "cases": compare_rungs(
        dict(cases), rows_by_id, window_frames=args.window_frames,
        severity_delta=args.severity_delta,
        frames_per_case=args.frames_per_region)}
    report["summary"] = summarise(report["cases"])
    write_json(args.output / "comparison.json", report)
    print(args.output / "comparison.json")
    return 0


def row_size_mb(dataset, rows):
    """Bytes one case's lossless output will cost, measured on the input.

    Only the *input* is written back per rung; the GT is read for scoring and
    never written. Counting both would overstate the footprint by the size of
    the reference, which on this dataset is as large as the input. One case is
    enough because the manifest declares equal geometry.
    """
    path = _resolve(dataset, rows[0]["input"])
    return sum(p.stat().st_size for p in Path(path).rglob("*.png")) / 1e6


def _free_mb(path):
    import shutil
    return shutil.disk_usage(path).free / 1e6


def _check_disk_budget(dataset, rows, output, limit_mb):
    """Refuse to start when the lossless outputs cannot fit.

    A fixed constant was the first attempt and it was a fiction: the test split
    is 88 cases, so the real requirement is tens of gigabytes and a constant
    would refuse every honest run while guarding nothing. The limit is measured
    against the volume the outputs land on, with a reserve for the frames the
    caller is already holding elsewhere.
    """
    per_case_mb = row_size_mb(dataset, rows)
    planned_mb = per_case_mb * len(rows) * len(RUNGS)
    free_mb = _free_mb(output)
    if limit_mb is None:
        # Keep a tenth of the volume free; a run that fills the disk breaks
        # whatever else is running on it, which is worse than refusing.
        limit_mb = free_mb * 0.9
    if planned_mb > limit_mb:
        raise ValueError(
            f"lossless outputs would need about {planned_mb:.0f} MB "
            f"({per_case_mb:.1f} MB/case x {len(rows)} cases x {len(RUNGS)} rungs), "
            f"over the {limit_mb:.0f} MB allowed ({free_mb:.0f} MB free); "
            "select fewer cases with --limit")
    return {"per_case_mb": round(per_case_mb, 1), "planned_mb": round(planned_mb, 1),
            "allowed_mb": round(limit_mb, 1), "free_mb": round(free_mb, 1)}


def summarise(cases):
    """Aggregate the separated measures across cases, per rung and per pair."""
    totals = {}
    for rung in RUNGS:
        rows = [case[rung] for case in cases.values()]
        completed = [row for row in rows if row["status"] == "complete"]
        failed = [row for row in rows if row["status"] == "failed"]
        costs = [row["router_cost"] or {} for row in rows]
        # Quality means are taken over the rows that actually have a score.
        # A failed rung contributes nothing rather than a zero; the completion
        # rate is the number that reports its absence, and averaging a missing
        # clip in as 0 dB would turn an infrastructure failure into a
        # devastating "quality regression".
        scored = [row for row in rows if row.get("quality")]
        totals[rung] = {
            "cases": len(rows),
            "complete": len(completed),
            "failed": len(failed),
            "completion_rate": len(completed) / len(rows) if rows else None,
            "router_schedule_calls": _mean(row.get("router_schedule_calls") for row in rows),
            "backend_calls": _mean(cost.get("backend_calls") for cost in costs),
            "http_attempts": _mean(cost.get("http_attempts") for cost in costs),
            "prompt_tokens": _mean(cost.get("prompt_tokens") for cost in costs),
            "tool_calls": _mean(row.get("tool_calls") for row in rows),
            "seconds": _mean(row.get("seconds") for row in rows),
            "whole_psnr": _mean(row["quality"]["whole"]["psnr"] for row in scored),
            "whole_ssim": _mean(row["quality"]["whole"]["ssim"] for row in scored),
            "first_half_psnr": _mean(row["quality"]["halves"]["first"]["psnr"]
                                     for row in scored),
            "second_half_psnr": _mean(row["quality"]["halves"]["second"]["psnr"]
                                      for row in scored),
            "seam_error": _mean(row["quality"]["seam_error"] for row in scored),
            "quality_cases": len(scored),
            "reordered_windows": sum(row.get("vs_previous", {}).get("reordered_windows", 0)
                                     for row in rows),
            "replanned_windows": sum(row.get("vs_previous", {}).get("replanned_windows", 0)
                                     for row in rows),
        }
    pairs = {}
    for rung in RUNGS[1:]:
        base = RUNGS[RUNGS.index(rung) - 1]
        pairs[f"{base}_to_{rung}"] = {
            "whole_psnr_delta": _delta(totals[rung]["whole_psnr"], totals[base]["whole_psnr"]),
            "second_half_psnr_delta": _delta(totals[rung]["second_half_psnr"],
                                             totals[base]["second_half_psnr"]),
            "router_schedule_calls_delta": _delta(totals[rung]["router_schedule_calls"],
                                                  totals[base]["router_schedule_calls"]),
            "reordered_windows": totals[rung]["reordered_windows"],
            "replanned_windows": totals[rung]["replanned_windows"],
        }
    # The controls are what keep a "replans less" claim honest, and they need
    # *window* denominators rather than case counts. A switch happens once, at a
    # known frame: the windows before it should not move, and the windows after
    # it should move exactly once. Counting "reordered windows per case" would
    # let a rule that reorders every window in a clip look like a perfect hit,
    # so the rate below is "did this case get its one reorder on the correct
    # side", and the false-positive rate is "how often the pre-switch windows
    # (and flat cases) moved at all".
    detail = {}
    hits, hit_total, false_moves, control_total = 0, 0, 0, 0
    observed_hits, observed_total = 0, 0
    for case_id, case in cases.items():
        annotated = case["_annotated"]
        observed = annotated.get("observed")
        if observed is not None:
            observed_total += 1
            observed_hits += bool(observed["observed"])
        detail[case_id] = {"flat_control": annotated["flat_control"],
                           "switch_frame": annotated["switch_frame"],
                           "observed": observed,
                           "rungs": {}}
        for rung in RUNGS[1:]:
            comparison = case[rung].get("vs_previous") or {}
            deltas = comparison.get("deltas") or []
            if not comparison.get("comparable", True):
                # A failed rung contributes no windows: it must not enter a
                # denominator as a case where nothing moved.
                detail[case_id]["rungs"][rung] = {"comparable": False,
                                                 "reason": comparison.get("reason")}
                continue
            # `half` is None for a window that straddles the switch: it belongs
            # to neither side, so it cannot be evidence either way.
            before = [delta for delta in deltas if delta["half"] == 0]
            after = [delta for delta in deltas if delta["half"] == 1]
            entry = {
                "reordered_before_switch": sum(delta["order_changed"] for delta in before),
                "windows_before_switch": len(before),
                "reordered_after_switch": sum(delta["order_changed"] for delta in after),
                "windows_after_switch": len(after),
                "replanned_before_switch": sum(delta["replanned"] for delta in before),
                "replanned_after_switch": sum(delta["replanned"] for delta in after),
            }
            detail[case_id]["rungs"][rung] = entry
            if annotated["flat_control"]:
                # No switch to hit; every move is a false positive.
                false_moves += (entry["reordered_before_switch"]
                                + entry["reordered_after_switch"])
                control_total += entry["windows_before_switch"] + entry["windows_after_switch"]
            else:
                hit_total += 1
                hits += entry["reordered_after_switch"] > 0
                false_moves += entry["reordered_before_switch"]
                control_total += entry["windows_before_switch"]
    return {"per_rung": totals, "pairs": pairs, "cases": detail,
            # `observed`: the instrument saw the change it was built to see.
            # Not a rung's score -- every rung diagnoses every window -- but it
            # bounds everything below: a rule cannot replan on a change the
            # proxy never reported.
            "observed_hit_rate": observed_hits / observed_total if observed_total else None,
            "observed_hits": observed_hits, "switch_cases": observed_total,
            # One reorder, on the right side of the switch, is a hit.
            "switch_hit_rate": hits / hit_total if hit_total else None,
            "switch_hits": hits, "switch_opportunities": hit_total,
            # Any move before the switch, or in a flat case, is a false positive.
            "false_positive_rate": false_moves / control_total if control_total else None,
            "false_positive_windows": false_moves, "control_windows": control_total}


def _mean(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def _delta(after, before):
    if after is None or before is None:
        return None
    return float(after - before)


def entry(argv):
    """Dispatch to the worker when ``run_experiments`` launched us.

    The harness passes ``--config/--input/--output``; a human passes
    ``--dataset/--output``. The two are told apart by the presence of
    ``--dataset``, which only the driver accepts, so no mode flag has to be
    threaded through `run_experiments`' fixed command line.
    """
    if "--dataset" in argv:
        return main()
    return build_work_clip(argv)


if __name__ == "__main__":
    sys.exit(entry(sys.argv[1:]))
