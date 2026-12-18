"""Manifest-driven inference experiments; no training entry points."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import numpy as np
import yaml

from baseline.batch_case import coordination_fields, shot_cli_args, validated_shot_boundaries
from baseline.evaluation import METRICS, evaluate_frames, metrics_for
from baseline.media import read_media
from baseline.orchestrator.order import POLICIES as ORDER_POLICIES, describe as describe_order

ROOT = Path(__file__).resolve().parents[2]

# Fair sequential-order baselines. Every entry holds the reflection switches at
# one identical setting, so a comparison across them changes the task order and
# nothing else. The seed for the random policy is not part of the definition: it
# is an experiment input (``--order-seed``), because a baseline that only works
# with one hard-coded seed is not a baseline.
_ORDER_BASE = dict(execution_mode="reflection", with_retrieval=False,
                   with_rollback=True, with_reschedule=True)
ORDER_ABLATIONS = {
    "order_router": {**_ORDER_BASE, "order_policy": "router"},
    "order_reverse": {**_ORDER_BASE, "order_policy": "reverse"},
    "order_random": {**_ORDER_BASE, "order_policy": "random"},
    "order_expert": {**_ORDER_BASE, "order_policy": "expert"},
}

# The closed-loop policy ladder. Each rung changes exactly one thing relative to
# the one above it, so a difference between two rungs is attributable. Running
# all four at once answers "is the new pipeline better" but not "which change
# did it", and the full-80 run already showed how easily several independent
# defects get merged into one headline number.
#
# Rung 1 is the *legacy Assessor gate*. It is not what the full-80 run actually
# executed -- its decided trials all carry ``decision_source: identifier`` -- but
# it is the policy the earlier report attributed the run to, and a comparison
# has to start from a stated policy rather than from somebody's recollection.
# Rung 2 toggles the trigger and nothing else; rung 3 replaces the gate; rung 4
# enables evidence-based best recovery.
_POLICY_BASE = dict(execution_mode="reflection", with_retrieval=False,
                    with_rollback=True, with_reschedule=True,
                    # Carried at every rung so that enabling recovery changes
                    # one switch. The value is inert while recovery is off.
                    recovery_min_gain=1)
POLICY_LADDER = {
    "policy_legacy_aa": {**_POLICY_BASE, "trigger_level": "medium",
                         "acceptance": "assessor", "rollback_recovers_best": False},
    "policy_trigger_low": {**_POLICY_BASE, "trigger_level": "low",
                           "acceptance": "assessor", "rollback_recovers_best": False},
    "policy_ai_acceptance": {**_POLICY_BASE, "trigger_level": "low",
                             "acceptance": "identifier", "rollback_recovers_best": False},
    "policy_recovery": {**_POLICY_BASE, "trigger_level": "low",
                        "acceptance": "identifier", "rollback_recovers_best": True},
}
# The single policy key each rung is meant to introduce. Written down so a test
# can prove the ladder still changes one thing per step after someone edits it.
POLICY_LADDER_STEPS = {
    "policy_legacy_aa": None,
    "policy_trigger_low": "trigger_level",
    "policy_ai_acceptance": "acceptance",
    "policy_recovery": "rollback_recovers_best",
}

ABLATIONS = {
    "linear": dict(execution_mode="linear", with_retrieval=False, with_rollback=False, with_reschedule=False),
    "reflection": dict(execution_mode="reflection", with_retrieval=False, with_rollback=True, with_reschedule=True),
    "full": dict(execution_mode="reflection", with_retrieval=True, with_rollback=True, with_reschedule=True),
    "no_retrieval": dict(execution_mode="reflection", with_retrieval=False, with_rollback=True, with_reschedule=True),
    "no_rollback": dict(execution_mode="reflection", with_retrieval=True, with_rollback=False, with_reschedule=True),
    "no_reschedule": dict(execution_mode="reflection", with_retrieval=True, with_rollback=True, with_reschedule=False),
    **ORDER_ABLATIONS,
    **POLICY_LADDER,
}


def load_manifest(path):
    path = Path(path).expanduser().resolve()
    data = json.loads(path.read_text()) if path.suffix == ".json" else [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = data.get("cases") if isinstance(data, dict) else data
    if not isinstance(rows, list) or not rows:
        raise ValueError("Manifest must contain a nonempty list, or a cases list")
    output, ids = [], set()
    for raw in rows:
        if not isinstance(raw, dict):
            raise ValueError("Manifest rows must be mappings")
        row = dict(raw)
        identifier = row.get("id", row.get("case"))
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", identifier):
            raise ValueError("Every case needs a safe id or case name")
        if identifier in ids:
            raise ValueError(f"Duplicate case id: {identifier}")
        ids.add(identifier)
        row["id"] = identifier
        if "shot_boundaries" in row:
            try:
                row["shot_boundaries"] = validated_shot_boundaries(
                    row["shot_boundaries"], row.get("frame_count"))
            except ValueError as error:
                raise ValueError(f"Case {identifier}: {error}") from error
        if not isinstance(row.get("input"), str) or not row["input"]:
            raise ValueError(f"Case {identifier} requires input")
        asset = (path.parent / Path(row["input"]).expanduser()).resolve()
        if not asset.exists():
            raise FileNotFoundError(asset)
        row["input"] = str(asset)
        # ``gt`` is optional: real captures normally have no reference, and
        # fabricating one from the input would silently turn a no-reference run
        # into a perfect-scoring full-reference run. Null/absent means "score
        # no-reference metrics only".
        gt = row.get("gt")
        if gt is None:
            row["gt"] = None
        elif not isinstance(gt, str) or not gt:
            raise ValueError(f"Case {identifier} gt must be a path string or null")
        else:
            asset = (path.parent / Path(gt).expanduser()).resolve()
            if not asset.exists():
                raise FileNotFoundError(asset)
            row["gt"] = str(asset)
        output.append(row)
    return output


def experiment_config(config, variant, *, order_seed=None):
    """Deep-copied config with one ablation applied.

    ``order_seed`` is required by the ``order_random`` variant and rejected by
    every other one: silently ignoring a seed would let a run be reported as a
    seeded comparison while nothing was actually seeded.
    """
    if variant not in ABLATIONS:
        raise ValueError(f"Unknown ablation: {variant}")
    ablation = ABLATIONS[variant]
    if ablation.get("order_policy") == "random":
        if isinstance(order_seed, bool) or not isinstance(order_seed, int):
            raise ValueError(f"{variant} requires an integer order seed")
    elif order_seed is not None:
        raise ValueError(f"order_seed only applies to the random order policy, not {variant}")
    cfg = deepcopy(config)
    cfg.pop("llm_cfg", None)  # Resolved credentials must never enter experiment files.
    cfg.pop("toolbox_config", None)  # Toolbox is already materialized by load_config.
    cfg["agents"]["router"].update(ablation)
    if order_seed is not None:
        cfg["agents"]["router"]["order_seed"] = order_seed
    cfg.setdefault("inference", {})["save_lossless"] = True
    return cfg


def run_command(command, log, timeout):
    """Keep logs, bound wall time, and terminate descendants on interruption."""
    import psutil
    with Path(log).open("w") as stream:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            return process.wait(timeout=timeout)
        except BaseException:
            try:
                children = psutil.Process(process.pid).children(recursive=True)
            except psutil.NoSuchProcess:
                children = []
            for child in reversed(children):
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise


def score_media(path, gt_path=None, *, device, alignment, sample_stride, seed, extra_metrics=()):
    import torch
    # Validate the optional-metric request before decoding anything: a missing
    # checkpoint should fail immediately, not after hundreds of frames have been
    # read and the first score has already started downloading.
    metrics_for(gt_path is not None, extra_metrics)
    frames, fps = read_media(path)
    reference = None
    if gt_path is not None:
        reference, reference_fps = read_media(gt_path)
        if not math.isclose(fps, reference_fps, rel_tol=1e-5, abs_tol=.01):
            raise ValueError(f"FPS mismatch: {fps} vs GT {reference_fps}; no temporal resampling is implicit")
    # MANIQA samples crops. Reset both RNGs per video, and restore the caller's RNG.
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []):
            torch.manual_seed(seed)
            report = evaluate_frames(frames, reference, device=device, alignment=alignment,
                                     sample_stride=sample_stride, extra_metrics=extra_metrics)
    finally:
        np.random.set_state(state)
    report.update(input=str(path), gt=str(gt_path) if gt_path is not None else None,
                  fps=fps, seed=seed,
                  pyiqa_version=__import__("importlib.metadata", fromlist=["version"]).version("pyiqa"))
    return report


def _is_number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _metric_means(rows, metrics):
    """Macro means plus per-metric denominators over rows that have the metric.

    A row whose report marks a metric ``not_applicable`` (no GT) contributes to
    no denominator; a row that simply lacks the report contributes to none
    either. Both are excluded rather than averaged in as zero.
    """
    result, counts = {}, {}
    for metric in metrics:
        # ``output_metrics`` may be present but None on a failed case, so a
        # default argument alone would not protect the lookup.
        values = [((r.get("output_metrics") or {}).get("metrics") or {}).get(metric) for r in rows]
        valid = [v for v in values if _is_number(v)]
        result[metric] = float(np.mean(valid)) if valid else None
        counts[metric] = len(valid)
    return result, counts


def _reference_mode(rows):
    """Distinguish reference-present from reference-absent rows.

    Mixed manifests are aggregated separately so a no-reference mean is never
    averaged together with a full-reference mean under one denominator.
    """
    keyed = {}
    for row in rows:
        mode = (row.get("output_metrics") or {}).get("reference", "present")
        keyed.setdefault(mode, []).append(row)
    return keyed


def aggregate(records):
    """Video macro means with separate all-output and completed-output denominators.

    Each reference mode (``present`` / ``absent``) and each metric keeps its own
    valid denominator, so a mixed manifest cannot inflate one metric's mean with
    another mode's samples.
    """
    groups = {}
    for variant in dict.fromkeys(row["variant"] for row in records):
        variant_rows = [row for row in records if row["variant"] == variant]
        completed = [r for r in variant_rows if r["status"] == "complete"]
        metrics, denominators = _metric_means(variant_rows, METRICS)
        complete_metrics, complete_denominators = _metric_means(completed, METRICS)
        by_reference = {}
        for mode, mode_rows in _reference_mode(variant_rows).items():
            mode_completed = [r for r in mode_rows if r["status"] == "complete"]
            mode_metrics, mode_denominators = _metric_means(mode_rows, METRICS)
            mode_complete_metrics, mode_complete_denominators = _metric_means(mode_completed, METRICS)
            by_reference[mode] = {
                "attempted": len(mode_rows),
                "status_counts": dict(Counter(r["status"] for r in mode_rows)),
                "metrics": mode_metrics, "metric_valid_videos": mode_denominators,
                "complete_metrics": mode_complete_metrics,
                "complete_metric_valid_videos": mode_complete_denominators,
                "complete_videos": len(mode_completed),
                "metrics_not_applicable": sorted(
                    {m for r in mode_rows
                     for m in ((r.get("output_metrics") or {}).get("not_applicable") or [])}),
                # Three distinct successes, never collapsed into one flag:
                # inference ran, the task finished, and metrics were computed.
                "inference_succeeded": sum("output_metrics" in r or "metrics_error" in r for r in mode_rows),
                "tasks_completed": len(mode_completed),
                # A key that exists but holds None was never computed; counting
                # it would report a failed metric run as a success.
                "metrics_computed": sum(bool(r.get("output_metrics")) for r in mode_rows),
            }
        times = [r["pipeline_seconds"] for r in variant_rows if "pipeline_seconds" in r]
        groups[variant] = {
            "attempted": len(variant_rows), "status_counts": dict(Counter(r["status"] for r in variant_rows)),
            "metrics": metrics, "metric_valid_videos": denominators,
            "complete_metrics": complete_metrics, "complete_metric_valid_videos": complete_denominators,
            "complete_videos": len(completed), "no_op_videos": sum(r.get("no_op", False) for r in variant_rows),
            "pipeline_seconds_mean": float(np.mean(times)) if times else None,
            "pipeline_seconds_total": sum(times), "metric_errors": sum("metrics_error" in r for r in variant_rows),
            "psnr_infinite_videos": sum((r.get("output_metrics") or {}).get("psnr_infinite", False)
                                        for r in variant_rows),
            "by_reference_mode": by_reference}
    return {"variants": groups, "aggregation": "macro_mean_per_video_on_valid_values",
            "quality_validated": False,
            "failure_policy": "All attempts counted; metrics include incomplete outputs for diagnostics; "
                              "complete_metrics and their denominators only include completed outputs; "
                              "perfect PSNR is null+flag; no-op is not restoration evidence; "
                              "no-reference cases report full-reference metrics as not_applicable and are "
                              "aggregated under their own reference mode, never as zeros"}


def run_experiments(config, rows, output, *, variants=("full",), device="cpu", alignment="strict",
                    sample_stride=1, seed=0, timeout=1800, command_runner=run_command,
                    metric_runner=score_media, evaluate_input=True, protocol=None,
                    extra_metrics=(), order_seed=None, entrypoint=None,
                    extra_cli_args=None):
    if (not variants or len(set(variants)) != len(variants) or any(v not in ABLATIONS for v in variants)
            or not math.isfinite(timeout) or timeout <= 0 or isinstance(sample_stride, bool)
            or not isinstance(sample_stride, int) or sample_stride < 1):
        raise ValueError("Invalid variants, timeout or sample stride")
    # Validate the order seed before creating anything: a refused run must not
    # leave an output directory behind for a later reader to mistake for one that
    # ran. ``experiment_config`` repeats the check per variant.
    random_variants = [v for v in variants if ABLATIONS[v].get("order_policy") == "random"]
    if random_variants and (isinstance(order_seed, bool) or not isinstance(order_seed, int)):
        raise ValueError(f"{random_variants[0]} requires an integer order seed")
    if order_seed is not None and not random_variants:
        raise ValueError("order_seed only applies to the random order policy")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "protocol.json").write_text(json.dumps(protocol or {"training": False}, indent=2, allow_nan=False))
    # The order comparison is only meaningful if the policies share everything
    # else, so state that claim in the run directory rather than in a commit
    # message that will be forgotten.
    order_variants = [v for v in variants if "order_policy" in ABLATIONS[v]]
    if order_variants:
        (output / "order_policy.json").write_text(json.dumps({
            "variants": {v: describe_order(ABLATIONS[v]["order_policy"],
                                           seed=order_seed if ABLATIONS[v]["order_policy"] == "random" else None)
                         for v in order_variants},
            "order_seed": order_seed,
            "shared_settings": {key: value for key, value in _ORDER_BASE.items()},
            "note": "Policies differ only in task order. Diagnosis, task set, candidate "
                    "tools, round budget, reflection, rollback and reschedule are held "
                    "fixed; per-case effective order is in each case's summary.json "
                    "under task_order.",
        }, indent=2, allow_nan=False))
    records, baselines = [], {}
    for variant in variants:
        cfg = experiment_config(config, variant, order_seed=order_seed)
        variant_dir = output / variant
        variant_dir.mkdir()
        cfg_path = variant_dir / "config.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        for row in rows:
            case_dir = variant_dir / row["id"]
            case_dir.mkdir()
            record = {"id": row["id"], "variant": variant, "input": row["input"], "gt": row["gt"],
                      "has_reference": row["gt"] is not None, "order_policy": ABLATIONS[variant].get("order_policy"),
                      "status": "error", "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest()}
            command = [sys.executable, "-u", "-B", str(entrypoint or ROOT / "scripts/run/run_baseline.py"),
                       "--config", str(cfg_path), "--input", row["input"], "--output", str(case_dir)]
            if extra_cli_args:
                # Entrypoint-specific flags the harness does not know about,
                # e.g. a clean reference clip for a relative diagnosis. Kept
                # last so they cannot displace the harness's own arguments.
                command.extend(str(item) for item in extra_cli_args)
            boundaries = row.get("shot_boundaries")
            if boundaries is not None:
                record["shot_boundaries"] = boundaries
                command.extend(shot_cli_args(cfg, boundaries))
            record["command"] = command
            started = time.perf_counter()
            try:
                code = command_runner(command, case_dir / "pipeline.log", timeout)
                record.update(returncode=code, pipeline_seconds=time.perf_counter()-started)
                summary_path = case_dir / Path(row["input"]).stem / "summary.json"
                summary = json.loads(summary_path.read_text())
                record.update(summary=str(summary_path), status=summary["status"],
                              timing=summary.get("timing"), trials=summary["trials"], mode=summary.get("mode"),
                              initial_plan=summary.get("initial_plan", []),
                              completed_tasks=summary.get("completed_tasks", []),
                              pending_tasks=summary.get("pending_tasks", []),
                              no_op=summary.get("no_op", not summary.get("initial_plan", [])),
                              state_transitions=summary.get("state_transitions", []),
                              task_order=summary.get("task_order"))
                if "tool_calls" in summary:
                    record["tool_calls"] = summary["tool_calls"]
                if summary["status"] != "error" and boundaries:
                    validated_shot_boundaries(boundaries, summary["input_frame_count"])
                record.update(coordination_fields(summary))
                if summary["status"] == "error":
                    raise RuntimeError(f"{summary.get('error_type', 'PipelineError')}: {summary.get('error', 'See pipeline.log')}")
                if code not in (0, 2) or (code == 0) != (summary["status"] == "complete"):
                    raise RuntimeError(f"Pipeline exit {code} contradicts summary status")
                if not summary.get("lossless_output"):
                    raise ValueError("Pipeline must export lossless frames for evaluation")
                try:
                    metric_start = time.perf_counter()
                    # ``row["gt"]`` may be None: the metric layer then reports
                    # no-reference metrics only and marks the rest not_applicable.
                    record["output_metrics"] = metric_runner(summary["lossless_output"], row["gt"],
                        device=device, alignment=alignment, sample_stride=sample_stride, seed=seed,
                        extra_metrics=extra_metrics)
                    record["metrics_seconds"] = time.perf_counter()-metric_start
                except Exception as error:
                    record["metrics_error"] = f"{type(error).__name__}: {error}"
            except Exception as error:
                record.update(status="error", error=f"{type(error).__name__}: {error}",
                              pipeline_seconds=time.perf_counter()-started)
            if evaluate_input:
                key = (row["input"], row["gt"])
                if key not in baselines:
                    try:
                        baselines[key] = {"input_metrics": metric_runner(*key, device=device, alignment=alignment,
                                                   sample_stride=sample_stride, seed=seed,
                                                   extra_metrics=extra_metrics)}
                    except Exception as error:
                        baselines[key] = {"input_metrics_error": f"{type(error).__name__}: {error}"}
                record.update(baselines[key])
                if record.get("output_metrics") and record.get("input_metrics"):
                    # A no-reference row has no full-reference values, so a
                    # missing key or a None is "not comparable", not zero.
                    out, base = record["output_metrics"]["metrics"], record["input_metrics"]["metrics"]
                    record["metric_delta"] = {m: (out[m] - base[m]
                        if out.get(m) is not None and base.get(m) is not None else None)
                        for m in METRICS}
            records.append(record)
            (case_dir / "report.json").write_text(json.dumps(record, indent=2, allow_nan=False))
            with (output / "results.jsonl").open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False)+"\n")
            (output / "summary.json").write_text(json.dumps(aggregate(records), indent=2, allow_nan=False))
            print(json.dumps({"variant": variant, "id": row["id"], "status": record["status"],
                              "metrics_ok": "output_metrics" in record}), flush=True)
    from baseline.reproduction import acceptance
    (output / "execution_acceptance.json").write_text(json.dumps(acceptance(records), indent=2))
    return records
