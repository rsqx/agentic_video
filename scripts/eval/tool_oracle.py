"""Offline tool oracle: did a tool actually improve the picture, by GT?

The online loop can only see what the Identifier and the Assessor can see. Both
are no-reference: neither has ever looked at the clean video. This script
answers the question they cannot, using GT, and answers it *offline only*.

Ground truth is a diagnostic instrument. It must never influence which tool runs
or which output is accepted -- a pipeline that peeked at GT would score
perfectly and be worthless. Nothing here writes back into the run; it reads a
finished run and produces a table.

Two questions, deliberately kept apart:

* ``gt_delta`` -- did the pipeline's final output beat its own input against GT?
* ``trial_delta`` -- did *this specific tool's* output beat the input on GT?

The second needs the candidate frames. A run made with
``inference.save_intermediates`` writes each candidate's own frames and a
sha256 beside it, so a fresh run can answer this question. Runs made before
that change are reported as unavailable rather than estimated; estimating one
tool's effect from the pipeline's final output would attribute it to another.
"""
import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

METRIC_DEFAULTS = {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0}
# Table order, worst news first. A finding not listed here still appears in
# ``summary.findings``; it just does not get a row in the rendered table.
FINDING_ORDER = ("improved_but_not_accepted", "worse_than_input_after_acceptance",
                 "metric_conflict_after_acceptance", "no_improvement")


def _frame_dirs(run_dir, case_id):
    return sorted((run_dir / "work" / case_id / "pipeline").glob("*/"))


def _load_manifest(dataset):
    """Manifest rows, with paths resolved against the dataset root.

    The manifest stores ``degraded_path``/``gt_path`` relative to the dataset
    directory so the dataset stays movable; resolving them here keeps the
    script usable from any working directory.
    """
    dataset = Path(dataset)
    path = dataset / "manifest.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in rows:
        if "case_id" not in row:
            row["case_id"] = row["id"]
        for key, alias in (("degraded_path", "input"), ("gt_path", "gt")):
            value = Path(row[key] if key in row else row[alias])
            row[key] = str(value if value.is_absolute() else dataset / value)
    return {row["case_id"]: row for row in rows}


def _summary(run_dir, case_id):
    matches = sorted((run_dir / "work" / case_id / "pipeline").glob("*/summary.json"))
    return json.loads(matches[0].read_text()) if matches else None


def _artifact_path(summary_dir, trial, record):
    path = Path(record["path"])
    window = trial.get("window")
    # Early window runs stored paths relative to the window's work directory.
    if (type(window) is int and window >= 0 and path.parts
            and (path.parts[0] == "candidates" or len(path.parts) == 1 and not path.is_absolute())):
        path = Path(f"window_{window:04d}") / path
    return summary_dir / path


def _candidate_frames(run_dir, case_id, trial):
    """Per-tool output, if the run persisted it.

    A run made with ``inference.save_intermediates`` writes each candidate to
    ``work/<case>/pipeline/<stem>/candidates/*.npz`` and records the relative
    path plus a sha256 on the trial. The digest is checked before scoring: a
    per-trial number read from a file edited after the run would be a fabricated
    measurement, not a stale one. A run that did not persist candidates answers
    ``None`` -- unavailable, never estimated.
    """
    record = trial.get("candidate_frames")
    if not isinstance(record, dict) or not record.get("path"):
        return None, "candidate_frames_not_recorded"
    matches = sorted((Path(run_dir) / "work" / case_id / "pipeline").glob("*/summary.json"))
    if not matches:
        return None, "candidate_frames_run_dir_missing"
    path = _artifact_path(matches[0].parent, trial, record)
    if not _contained(run_dir, path):
        # A relative path can still escape through ".." or an absolute record;
        # evidence must come from this run, not from anywhere on disk.
        return None, "candidate_frames_outside_run_dir"
    if not path.is_file():
        return None, "candidate_frames_missing"
    expected = record.get("sha256")
    if not expected:
        # No digest means the record cannot be trusted to describe this file:
        # unrecorded, not "stale but close enough".
        return None, "candidate_frames_hash_missing"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        return None, "candidate_frames_hash_mismatch"
    return path, None


def _contained(root, path):
    """Whether ``path`` (symlinks resolved) stays inside ``root``."""
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def _payload_problem(frames, record):
    """Why a persisted candidate cannot be scored, or ``None`` if it can.

    A record is a claim about a file. The claim is checked against the pixels,
    not trusted: a frame count edited to 999 or a float64 array is a different
    object from the one the run produced.
    """
    if not frames:
        return "candidate_frames_empty"
    array = np.stack(frames)
    if array.ndim != 4 or array.dtype != np.uint8:
        return "candidate_frames_corrupt"
    if record.get("frame_count") is not None and record["frame_count"] != len(frames):
        return "candidate_frames_unaligned"
    if record.get("shape") is not None and list(record["shape"]) != list(frames[0].shape):
        return "candidate_frames_unaligned"
    return None


def _load_frames(frames_source):
    from baseline.media import read_media

    if isinstance(frames_source, (str, Path)) and Path(frames_source).suffix == ".npz":
        with np.load(frames_source) as data:
            return [frame for frame in data["frames"]]
    return read_media(frames_source)[0]


def _round_before(run_dir, case_id, trial):
    """The round's input snapshot, if the run recorded one.

    Returns ``(path, reason)``. Each failure has its own reason so "the run
    predates snapshot records" is not reported as "someone edited the file":
    the first is a limit of the run, the second is a provenance failure.
    """
    record = trial.get("round_before")
    if not isinstance(record, dict) or not record.get("path"):
        return None, "round_snapshot_not_recorded"
    if record.get("error"):
        return None, "round_snapshot_save_failed"
    matches = sorted((Path(run_dir) / "work" / case_id / "pipeline").glob("*/summary.json"))
    if not matches:
        return None, "round_snapshot_run_dir_missing"
    path = _artifact_path(matches[0].parent, trial, record)
    if not _contained(run_dir, path):
        return None, "round_snapshot_outside_run_dir"
    if not path.is_file():
        return None, "round_snapshot_missing"
    expected = record.get("sha256")
    if not expected:
        return None, "round_snapshot_hash_missing"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        return None, "round_snapshot_hash_mismatch"
    return path, None


def _score_frames(frames, reference, *, device, seed):
    from baseline.evaluation import evaluate_frames
    from baseline.media import read_media

    gt = read_media(reference)[0] if isinstance(reference, (str, Path)) else reference
    if len(frames) != len(gt) or frames[0].shape != gt[0].shape:
        raise ValueError("candidate and GT are not frame-aligned; refusing to score")
    report = evaluate_frames(frames, gt, device=device, alignment="strict", sample_stride=1)
    metrics = report.get("metrics", {})
    return {k: metrics.get(k) for k in METRIC_DEFAULTS}


def _score(frames_source, gt_dir, *, device, seed):
    return _score_frames(_load_frames(frames_source), gt_dir, device=device, seed=seed)


def _window_sources(meta):
    from baseline.media import read_media

    degraded, input_fps = read_media(meta["degraded_path"])
    gt, gt_fps = read_media(meta["gt_path"])
    if (len(degraded) != len(gt) or degraded[0].shape != gt[0].shape
            or not math.isclose(input_fps, gt_fps, rel_tol=0, abs_tol=1e-9)):
        raise ValueError("windowed input and GT must have matching geometry and FPS")
    return degraded, gt


def _window_core(trial, source_count, artifact_count):
    """Map the full window artifact and original video to the same core."""
    frame_range, core_range = trial.get("frame_range"), trial.get("core_range")
    if any(not isinstance(bounds, (list, tuple)) or len(bounds) != 2
           or any(type(index) is not int for index in bounds)
           for bounds in (frame_range, core_range)):
        raise ValueError("invalid window frame ranges")
    start, end = frame_range
    core_start, core_end = core_range
    if (not 0 <= start <= core_start < core_end <= end <= source_count
            or end - start != artifact_count):
        raise ValueError("window artifact is not aligned with its frame ranges")
    return (core_start, core_end), slice(core_start - start, core_end - start)


def _delta(after, before):
    out = {}
    for name in METRIC_DEFAULTS:
        a, b = after.get(name), before.get(name)
        out[name] = None if a is None or b is None else a - b
    return out


def _attribution(after, input_metrics, snapshot_metrics, *, snapshot_reason=None):
    """Two different deltas, never merged into one number.

    ``cumulative`` measures the candidate against the pipeline's own input: the
    answer to "did this help overall". ``marginal`` measures the same output
    against the state the round started from: the answer to "did *this round*
    help". After a round that changed the frame count or FPS the two
    denominators are different videos, so subtracting the original input from a
    later trial would charge this tool for the work of earlier rounds.
    """
    cumulative = _delta(after, input_metrics)
    if snapshot_metrics is None:
        return cumulative, None, snapshot_reason or "round_snapshot_not_recorded"
    return cumulative, _delta(after, snapshot_metrics), None


def _verdict(gt_delta, thresholds):
    """Classify one candidate's GT effect.

    A tie band is mandatory. Without it, a change of 0.0003 dB counts as an
    improvement and a "GT improved but rejected" row can be built out of
    round-off.
    """
    improvements = []
    if gt_delta["psnr"] is not None and gt_delta["psnr"] > thresholds["psnr"]:
        improvements.append("psnr")
    if gt_delta["ssim"] is not None and gt_delta["ssim"] > thresholds["ssim"]:
        improvements.append("ssim")
    if gt_delta["lpips"] is not None and gt_delta["lpips"] < -thresholds["lpips"]:
        improvements.append("lpips")
    regressions = []
    if gt_delta["psnr"] is not None and gt_delta["psnr"] < -thresholds["psnr"]:
        regressions.append("psnr")
    if gt_delta["ssim"] is not None and gt_delta["ssim"] < -thresholds["ssim"]:
        regressions.append("ssim")
    if gt_delta["lpips"] is not None and gt_delta["lpips"] > thresholds["lpips"]:
        regressions.append("lpips")
    if improvements and not regressions:
        return "improved"
    if regressions and not improvements:
        return "regressed"
    if improvements and regressions:
        return "mixed"
    return "tie"


def _stored_metrics(case):
    """The input/output metrics the system suite already computed and stored.

    Re-scoring identical frames against identical GT would reproduce these
    numbers at the cost of minutes per case, and would risk a *different*
    answer only if the metric code or the frames had changed. The stored value
    is used when both sides are present; ``--rescore`` recomputes them for a
    run whose provenance is in doubt.
    """
    def metrics(report):
        values = ((report or {}).get("metrics") or {})
        return {name: values.get(name) for name in METRIC_DEFAULTS}

    if not case.get("input_metrics") or not case.get("output_metrics"):
        return None
    return metrics(case["input_metrics"]), metrics(case["output_metrics"])


def oracle(run_dir, dataset, *, device="cpu", seed=0, thresholds=None, rescore=False):
    run_dir, dataset = Path(run_dir), Path(dataset)
    thresholds = {**METRIC_DEFAULTS, **(thresholds or {})}
    manifest = _load_manifest(dataset)
    cases = [json.loads(line) for line in (run_dir / "cases.jsonl").read_text().splitlines()
             if line.strip()]
    rows, unavailable = [], []
    scoring_source = Counter()

    for case in cases:
        case_id = case["id"]
        meta = manifest.get(case_id)
        summary = _summary(run_dir, case_id)
        if meta is None or summary is None:
            unavailable.append({"id": case_id, "reason": "missing manifest row or summary"})
            continue
        output = summary.get("lossless_output")
        if not output or not Path(output).is_dir():
            unavailable.append({"id": case_id, "reason": "no lossless output"})
            continue
        stored = None if rescore else _stored_metrics(case)
        if stored is not None:
            input_metrics, output_metrics = stored
            scoring_source["stored_metrics"] += 1
        else:
            try:
                input_metrics = _score(meta["degraded_path"], meta["gt_path"],
                                       device=device, seed=seed)
                output_metrics = _score(output, meta["gt_path"], device=device, seed=seed)
                scoring_source["rescored"] += 1
            except Exception as error:
                unavailable.append({"id": case_id,
                                    "reason": f"{type(error).__name__}: {error}"})
                continue
        gt_delta = _delta(output_metrics, input_metrics)
        trials = []
        snapshots = {}
        window_sources = None
        window_inputs = {}
        for trial in summary.get("trials", []):
            assessment = trial.get("assessment") or {}
            frames, frames_reason = _candidate_frames(run_dir, case_id, trial)
            entry = {
                "tool": trial.get("tool"),
                "round": trial.get("round"),
                "task": trial.get("task"),
                "status": trial.get("status"),
                "selected": bool(trial.get("selected")),
                "decision_source": trial.get("decision_source"),
                "identifier_severity": trial.get("identifier_severity"),
                "assessor_band": assessment.get("severity"),
                "assessor_raw": assessment.get("raw_score"),
                "assessor_is_proxy": assessment.get("severity_is_quality_proxy"),
                # Unscored rather than zero: "we do not know" and "no change"
                # are different findings and must not share a value.
                "gt_delta": None,
                "cumulative_delta": None,
                "marginal_delta": None,
                "marginal_status": None,
                "gt_verdict": frames_reason,
            }
            for key in ("reflection_state", "seconds", "verification_evaluations", "effective_limits",
                        "risk", "cumulative_risk", "risk_rejections", "repair_selection",
                        "lookahead", "effects", "retained",
                        "retained_action", "version_before", "version_after"):
                if key in trial:
                    entry[key] = trial[key]
            trials.append(entry)
            if "window" in trial:
                entry.update(window=trial["window"], core_range=trial.get("core_range"))
            if "coordination_committed" in trial:
                entry["coordination_committed"] = trial["coordination_committed"]
            if frames is None:
                continue
            try:
                candidate = _load_frames(frames)
            except Exception:
                entry["gt_verdict"] = "candidate_frames_corrupt"
                continue
            problem = _payload_problem(candidate, trial.get("candidate_frames") or {})
            if problem:
                entry["gt_verdict"] = problem
                continue
            reference = meta["gt_path"]
            trial_input = input_metrics
            core_slice = None
            try:
                if "window" in trial:
                    if window_sources is None:
                        window_sources = _window_sources(meta)
                    degraded, gt = window_sources
                    core_range, core_slice = _window_core(trial, len(gt), len(candidate))
                    start, end = core_range
                    reference = gt[start:end]
                    if core_range not in window_inputs:
                        window_inputs[core_range] = _score_frames(
                            degraded[start:end], reference, device=device, seed=seed)
                    trial_input = window_inputs[core_range]
                after = _score_frames(candidate if core_slice is None else candidate[core_slice],
                                      reference, device=device, seed=seed)
            except Exception as error:
                entry["gt_verdict"] = f"candidate_unscorable: {type(error).__name__}"
                continue
            snapshot_path, reason = _round_before(run_dir, case_id, trial)
            snapshot_metrics = None
            if snapshot_path is not None:
                record = trial.get("round_before") or {}
                if (record.get("frame_count") is not None
                        and record["frame_count"] != len(candidate)) or (
                        record.get("shape") is not None
                        and list(record["shape"]) != list(candidate[0].shape)):
                    # A same-denominator delta across two geometries would be
                    # arithmetic on unrelated videos; leave marginal unavailable.
                    reason = "round_snapshot_geometry_mismatch"
                else:
                    key = (str(snapshot_path), record.get("sha256"),
                           (start, end) if core_slice is not None else None)
                    if key not in snapshots:
                        try:
                            if core_slice is None:
                                score = _score(snapshot_path, reference, device=device, seed=seed)
                            else:
                                snapshot = _load_frames(snapshot_path)
                                if len(snapshot) != len(candidate) or snapshot[0].shape != candidate[0].shape:
                                    raise ValueError("round snapshot does not match window geometry")
                                score = _score_frames(snapshot[core_slice], reference,
                                                      device=device, seed=seed)
                            snapshots[key] = (score, None)
                        except Exception as error:
                            snapshots[key] = (None, f"round_snapshot_unscorable: {type(error).__name__}")
                    snapshot_metrics, reason = snapshots[key]
            cumulative, marginal, status = _attribution(
                after, trial_input, snapshot_metrics, snapshot_reason=reason)
            entry.update(gt_delta=cumulative, cumulative_delta=cumulative,
                         marginal_delta=marginal, marginal_status=status,
                         gt_verdict=_verdict(cumulative, thresholds))
            if marginal is not None:
                entry["marginal_verdict"] = _verdict(marginal, thresholds)
        rows.append({
            "id": case_id, "source_id": meta.get("source_id"), "split": meta.get("split"),
            "operations": case.get("operations"),
            "cell": case.get("cell"),
            "combo_seen": case.get("combo_seen"),
            "pipeline_status": case.get("pipeline_status"),
            "completed_tasks": summary.get("completed_tasks", []),
            "pending_tasks": summary.get("pending_tasks", []),
            # How the final frames were arrived at. Without this a finding is
            # attributed to "the pipeline"; with it, an improvement can be
            # seen to have come from a *rejected* candidate carried by the
            # fallback rather than from anything the gate accepted.
            "actions": [transition.get("action")
                        for transition in summary.get("state_transitions", [])
                        if transition.get("coordination_committed", True)],
            "input_metrics": input_metrics,
            "output_metrics": output_metrics,
            "gt_delta": gt_delta,
            "gt_verdict": _verdict(gt_delta, thresholds),
            "trials": trials,
        })

    return {
        "run": str(run_dir),
        "dataset": str(dataset),
        "thresholds": thresholds,
        "metric_source": dict(scoring_source),
        "scored_cases": len(rows),
        "unavailable": unavailable,
        "cases": rows,
        "summary": _summarise(rows),
    }


def _case_finding(row):
    """Which diagnosis table a case belongs in, if any.

    The requested tables are about *tools*: "GT improved but was rejected",
    "GT regressed but was accepted", "no tool helped at all". Without per-tool
    frames only the pipeline-level version of each question is answerable, and
    that is a weaker question -- a case can improve overall while every
    individual tool hurt, if several tools ran. So the label is attached only
    when the case structure makes it unambiguous:

    * ``improved_but_not_accepted`` -- the final output beat the input on every
      metric, and at least one planned task was left pending. Something
      improved the video and the acceptance gate did not take credit for it.
    * ``worse_than_input_after_acceptance`` -- every planned task was accepted
      and the final output still lost to the input. The gate approved a state
      that is worse than doing nothing.
    * ``metric_conflict_after_acceptance`` -- every task was accepted and the
      GT verdict is mixed: some metrics up, others down. This is not a
      regression and not an improvement; it means the gate has no way to weigh
      one metric against another, which is a real limitation of a no-reference
      gate and must not be filed under "regressed".
    * ``no_improvement`` -- a tie by the stated thresholds.

    A case with some tasks accepted and some pending gets no finding: neither
    "the gate approved it" nor "the gate refused it" is true of the outcome.
    """
    verdict = row["gt_verdict"]
    blocked = row["pipeline_status"] != "complete" or bool(row["pending_tasks"])
    if verdict == "tie":
        return "no_improvement"
    if verdict == "improved" and blocked:
        return "improved_but_not_accepted"
    if verdict == "regressed" and not blocked:
        return "worse_than_input_after_acceptance"
    if verdict == "mixed" and not blocked:
        return "metric_conflict_after_acceptance"
    return None


def _trial_finding(trial):
    """Per-tool diagnosis, on the marginal verdict where one exists.

    ``gt_verdict`` compares the tool's output with the pipeline's *original*
    input; after round 1 that number includes earlier rounds. A tool the gate
    accepted but that regressed against its own round input is the misaccept
    this table is for, so the classification uses ``marginal_verdict``.
    """
    verdict, status = trial.get("marginal_verdict"), trial.get("status")
    if not trial.get("coordination_committed", True):
        return None
    if trial.get("retained_action") in ("recover_best", "keep_rejected"):
        if verdict == "regressed":
            return trial["retained_action"] + "_but_marginal_regressed"
        return None
    if verdict == "regressed" and status == "accepted":
        return "accepted_but_marginal_regressed"
    if verdict == "improved" and status == "rejected":
        return "rejected_but_marginal_improved"
    return None


def _summarise(rows):
    """The case-level tables, plus what could not be measured.

    ``trial_gt_available`` is True only when candidate frames were persisted;
    a run without them says so. A single-step tool oracle
    is also *not* an upper bound on a multi-step pipeline: a tool that helps
    alone can hurt in combination (over-brightening after a derain), and two
    tools that each look neutral can compose into an improvement. That makes
    this a per-step diagnostic, not a ceiling on what the loop could reach.
    """
    verdicts = Counter(row["gt_verdict"] for row in rows)
    by_status = defaultdict(Counter)
    for row in rows:
        by_status[row["pipeline_status"]][row["gt_verdict"]] += 1
    findings = defaultdict(list)
    for row in rows:
        label = _case_finding(row)
        if label:
            findings[label].append({"id": row["id"], "gt_delta": row["gt_delta"],
                                    "operations": row["operations"],
                                    "completed_tasks": row.get("completed_tasks") or [],
                                    "actions": row.get("actions") or []})
    # Which mechanism produced each finding. An improvement that arrived only
    # because a rejected candidate was carried by the fallback is a different
    # claim from an improvement the gate accepted, and the two must not be
    # added together in the write-up.
    # One bucket per case, so the counts sum to the finding's size. Counting a
    # case under both mechanisms would make the breakdown look like more cases
    # than the table above it.
    mechanisms = defaultdict(Counter)
    for label, entries in findings.items():
        for entry in entries:
            mechanisms[label][_mechanism(entry)] += 1
    worse_than_input = [row["id"] for row in rows
                        if (row["gt_delta"]["psnr"] or 0) < 0]
    pending = [row["id"] for row in rows if row["pending_tasks"]]
    trial_rows = [(row, trial) for row in rows for trial in (row.get("trials") or [])]
    trial_gt_expected = sum(1 for _, trial in trial_rows if trial.get("tool"))
    trial_gt_scored = sum(1 for _, trial in trial_rows
                          if trial.get("gt_delta") is not None)
    candidate_unavailable = Counter(
        trial.get("gt_verdict") for _, trial in trial_rows
        if trial.get("tool") and trial.get("gt_delta") is None)
    marginal_scored = sum(1 for _, trial in trial_rows
                          if trial.get("marginal_delta") is not None)
    marginal_unavailable = Counter(
        trial.get("marginal_status") for _, trial in trial_rows
        if trial.get("gt_delta") is not None and trial.get("marginal_delta") is None)
    trial_findings = Counter(_trial_finding(trial) for _, trial in trial_rows)
    trial_findings.pop(None, None)
    return {
        "gt_verdict": dict(verdicts),
        "by_pipeline_status": {k: dict(v) for k, v in by_status.items()},
        "worse_than_input_psnr": worse_than_input,
        "pending_tasks": pending,
        "findings": {key: rows for key, rows in findings.items()},
        "mechanisms": {key: dict(counter) for key, counter in mechanisms.items()},
        "trial_gt_expected": trial_gt_expected,
        "trial_gt_scored": trial_gt_scored,
        # "Available" means every candidate the run recorded was scored. A
        # count above zero is not the same claim.
        "trial_gt_available": (trial_gt_expected > 0
                               and trial_gt_scored == trial_gt_expected),
        "candidate_unavailable": dict(candidate_unavailable),
        "trial_marginal_scored": marginal_scored,
        "marginal_unavailable": dict(marginal_unavailable),
        "trial_findings": dict(trial_findings),
        "risk_coverage": dict(Counter(
            trial["risk"]["status"] for _, trial in trial_rows if trial.get("risk"))),
        "retained_actions": dict(Counter(
            trial["retained_action"] for _, trial in trial_rows
            if trial.get("retained_action") and trial.get("coordination_committed", True))),
        "scope_note": "case-level GT effects, plus per-tool effects when the run "
                      "persisted candidate frames; a single-step tool oracle is not "
                      "an upper bound on multi-step composite restoration",
    }


def _render(report):
    summary = report["summary"]
    lines = ["# Offline tool oracle", "",
             f"Run: `{report['run']}`",
             f"Thresholds: {report['thresholds']}",
             f"Metric source: {report.get('metric_source')}", "",
             "## GT verdict of the final output vs its own input", "",
             "| verdict | cases |", "|---|---|"]
    for name, count in sorted(summary["gt_verdict"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{name}` | {count} |")
    lines += ["", "## Case-level findings", "",
              "Each row compares the pipeline's **final output** with **its own input**, "
              "against GT. These are the case-level form of the requested tables, not "
              "the per-tool form.", "",
              "| finding | cases |", "|---|---|"]
    for name in FINDING_ORDER:
        lines.append(f"| `{name}` | {len(summary['findings'].get(name, []))} |")
    for name in ("improved_but_not_accepted", "worse_than_input_after_acceptance",
                 "metric_conflict_after_acceptance"):
        entries = summary["findings"].get(name, [])
        if not entries:
            continue
        lines += ["", f"### {name}", "",
                  "| case | operations | dPSNR | dSSIM | dLPIPS | mechanism |",
                  "|---|---|---|---|---|---|"]
        for row in entries:
            delta = row["gt_delta"]
            lines.append(f"| `{row['id']}` | {'+'.join(row['operations'])} "
                         f"| {_fmt(delta['psnr'])} | {_fmt(delta['ssim'])} "
                         f"| {_fmt(delta['lpips'])} | {_mechanism(row)} |")
        breakdown = summary.get("mechanisms", {}).get(name) or {}
        if breakdown:
            lines += ["", "Mechanism: " + "; ".join(
                f"**{count}** from {label}" for label, count in sorted(breakdown.items()))]
    lines += ["", "## Per-trial GT scoring", "",
              f"Per-trial GT metrics: **{'available' if summary['trial_gt_available'] else 'NOT available'}**",
              "",
              ("Each trial is scored against GT twice: `gt_delta` is cumulative, "
               "against the pipeline's own input; `marginal_delta` is against the "
               "input snapshot of the round the trial ran in, which is the only "
               "denominator that isolates this round's effect. A missing snapshot is "
               "reported by reason, never estimated from another round."
               if summary["trial_gt_available"] else
               "The loop did not persist per-tool candidate frames for this run, so "
               "individual tools cannot be scored against GT. Only the pipeline's final "
               "output is scored. Filling the per-tool tables requires a rerun that "
               "saves candidates; it is not estimated here."), "",
              f"Scope: {summary['scope_note']}.", "",
              "## Worse than the input it was given", ""]
    worse = [row["id"] for row in report["cases"] if (row["gt_delta"]["psnr"] or 0) < 0]
    lines.extend(f"- `{cid}`" for cid in worse) if worse else lines.append("- none")
    return "\n".join(lines) + "\n"


def _mechanism(row):
    """Which route produced this case's final frames.

    The distinction matters for the conclusion: an improvement from an accepted
    round is evidence the gate works, while one from a carried-forward rejected
    candidate is evidence the *fallback* works -- two different components, and
    a change to one says nothing about the other.

    A case where both happened is labelled as such rather than assigned to one,
    because either partition would misstate what the case shows.
    """
    actions = set(row.get("actions") or [])
    accepted = "accepted" in actions
    kept = "recover_best" in actions or "keep_rejected" in actions
    if accepted and kept:
        return "accepted + rejected kept"
    if accepted:
        return "accepted"
    if kept:
        return "rejected kept"
    return "no round ran"


def _fmt(value):
    return "n/a" if value is None else f"{value:.4f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="System run directory with cases.jsonl")
    parser.add_argument("--dataset", type=Path,
                        default=Path("data/benchmark/gt-composite-v1"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rescore", action="store_true",
                        help="ignore stored metrics and re-score every frame pair")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--psnr-tie", type=float, default=0.05)
    parser.add_argument("--ssim-tie", type=float, default=0.0005)
    parser.add_argument("--lpips-tie", type=float, default=0.0005)
    args = parser.parse_args()
    report = oracle(args.run, args.dataset, device=args.device, rescore=args.rescore,
                    thresholds={"psnr": args.psnr_tie, "ssim": args.ssim_tie,
                                "lpips": args.lpips_tie})
    output = args.output or (args.run / "tool_oracle.json")
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    if args.markdown:
        args.markdown.write_text(_render(report))
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
