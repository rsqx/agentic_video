"""Read-only offline audit of a reproduction run directory.

Nothing here loads a model, imports torch or writes into the audited run. The
audit keeps three dimensions strictly apart:

``run_integrity``      did the files, hashes, records and configs line up;
``execution_coverage``  which real branches actually ran and in what order;
``metric_coverage``     which finite metrics exist and over how many videos.

A passing audit says nothing about restoration quality or paper parity, so the
report always carries ``quality_validated: false`` and ``paper_comparable: false``.
"""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

import yaml

from baseline.evaluation import METRICS
from baseline.experiments import ABLATIONS
from baseline.reproduction import fingerprint, verify

SCHEMA_VERSION = 1
SIX_METRICS = ("psnr", "ssim", "lpips", "maniqa", "clipiqa", "musiq")
CPU_BRANCH_EVIDENCE = ["tests/test_reproduction.py", "tests/test_pipeline.py",
                       "tests/test_priority_regressions.py"]


def _sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _finite(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(float(value)))


def _issue(code, detail, *, path=None, severity="error"):
    payload = {"code": code, "detail": detail, "severity": severity}
    if path is not None:
        payload["path"] = str(path)
    return payload


def _read_jsonl(path):
    rows, bad = [], []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            bad.append({"line": number, "error": str(error)})
    return rows, bad


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        return {"__unreadable__": f"{type(error).__name__}: {error}"}


def _within(path, root):
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
    except (ValueError, OSError):
        return False
    return True


# --- rule 2: provenance -----------------------------------------------------

MODEL_KEYS = ("type", "schema", "model_path", "lora_path", "processor_path",
              "spatial_model_path", "motion_model_path", "spatial_lora_path",
              "regression_checkpoint", "dtype")


def _agent_signature(config):
    agents = config.get("agents", {})
    return {name: {key: (agents.get(name) or {}).get(key) for key in MODEL_KEYS}
            for name in ("identifier", "assessor")}


def _router_signature(config):
    router = (config.get("agents") or {}).get("router") or {}
    return {key: router.get(key) for key in
            ("type", "execution_mode", "with_retrieval", "with_rollback", "with_reschedule")}


def _candidate_map(config):
    tools = ((config.get("toolbox") or {}).get("image_tools") or {})
    return {task: list(names) for task, names in tools.items() if names}


def _provenance(run_dir, manifest_path, snapshot_path, protocol):
    issues, evidence = [], {}
    snapshot = _read_json(snapshot_path) if snapshot_path else None
    if snapshot is None:
        issues.append(_issue("snapshot_missing", "No snapshot supplied; frozen assets unverified",
                             severity="warning"))
    elif "__unreadable__" in snapshot:
        issues.append(_issue("snapshot_unreadable", snapshot["__unreadable__"]))
    else:
        verified = verify(snapshot)
        evidence["snapshot"] = {"path": str(snapshot_path),
                                "sha256": fingerprint(snapshot_path)["sha256"],
                                "ok": verified["ok"],
                                "weight_freeze": verified["weight_freeze"],
                                "changed_or_missing": verified["changed_or_missing"][:50]}
        if not verified["ok"]:
            issues.append(_issue("snapshot_verify_failed",
                                 f"{len(verified['changed_or_missing'])} frozen files changed or missing",
                                 path=snapshot_path))
        if verified["weight_freeze"] != "full_sha256":
            issues.append(_issue("weight_freeze_inventory_only",
                                 "Base/tool weights were only inventoried, not hashed",
                                 severity="warning"))
        frozen = {row["path"] for row in snapshot.get("files", [])}
        for label, path in (("manifest", manifest_path),):
            if path and str(Path(path).resolve()) not in frozen:
                issues.append(_issue(f"{label}_outside_snapshot",
                                     f"{path} is not a hashed file of the snapshot", path=path))
        if manifest_path and Path(manifest_path).is_file():
            digest = fingerprint(manifest_path)["sha256"]
            evidence["manifest_sha256"] = digest
            declared = (protocol or {}).get("manifest_sha256")
            if declared and declared != digest:
                issues.append(_issue("manifest_digest_mismatch",
                                     "protocol.json manifest_sha256 differs from the audited manifest"))
        if protocol:
            declared_snapshot = protocol.get("snapshot_sha256")
            if declared_snapshot and evidence["snapshot"]["sha256"] != declared_snapshot:
                issues.append(_issue("snapshot_digest_mismatch",
                                     "Run protocol records a different snapshot than supplied"))
    # Run protocol fingerprint and CLI overlays.
    overlay_keys = ("variants", "subset", "tools", "offline_router", "router_type",
                    "metric_device", "alignment", "sample_stride", "seed")
    if isinstance(protocol, dict) and protocol:
        overlay = {key: protocol.get(key) for key in overlay_keys}
        evidence["cli_overlay"] = overlay
        evidence["cli_overlay_sha256"] = _sha256_text(json.dumps(overlay, sort_keys=True))
        if protocol.get("subset"):
            issues.append(_issue("protocol_subset",
                                 "Run is a subset (--max-samples); not the full protocol", severity="warning"))
        if protocol.get("tools"):
            issues.append(_issue("protocol_tools_reduced",
                                 f"Candidate list limited to {protocol['tools']}", severity="warning"))
        if protocol.get("offline_router"):
            evidence["router_mode"] = "offline_proxy"
    else:
        issues.append(_issue("protocol_missing", "No protocol.json in the run directory"))
    # Frozen config vs the configs actually used per variant.
    frozen_config = None
    if snapshot and snapshot_path:
        frozen_config_path = Path(snapshot_path).resolve().parent / "config.yaml"
        if frozen_config_path.is_file():
            frozen_config = yaml.safe_load(frozen_config_path.read_text())
    for variant in sorted(p.name for p in Path(run_dir).iterdir() if p.is_dir()):
        if variant not in ABLATIONS:
            continue
        cfg_path = Path(run_dir) / variant / "config.yaml"
        if not cfg_path.is_file():
            issues.append(_issue("variant_config_missing", f"{variant}: no config.yaml", path=cfg_path))
            continue
        used = yaml.safe_load(cfg_path.read_text())
        evidence.setdefault("variant_configs", {})[variant] = {
            "path": str(cfg_path), "sha256": fingerprint(cfg_path)["sha256"],
            "router": _router_signature(used),
            "candidates": _candidate_map(used),
            "selected_llm_backend": used.get("selected_llm_backend")}
        expected_router = {key: ABLATIONS[variant][key]
                           for key in ("execution_mode", "with_retrieval",
                                       "with_rollback", "with_reschedule")}
        actual_router = evidence["variant_configs"][variant]["router"]
        mismatch = {key: (actual_router.get(key), value) for key, value in expected_router.items()
                    if actual_router.get(key) != value}
        if mismatch:
            issues.append(_issue("variant_router_mismatch",
                                 f"{variant} does not match its ablation definition: {mismatch}", path=cfg_path))
        if frozen_config:
            if _agent_signature(used) != _agent_signature(frozen_config):
                issues.append(_issue("agent_config_differs_from_snapshot",
                                     f"{variant}: identifier/assessor settings differ from the frozen config",
                                     path=cfg_path))
            if _candidate_map(used) != _candidate_map(frozen_config):
                issues.append(_issue("candidate_list_differs_from_snapshot",
                                     f"{variant}: candidate memberships differ from the frozen config",
                                     path=cfg_path))
            if _router_signature(used).get("type") != _router_signature(frozen_config).get("type"):
                issues.append(_issue("router_type_differs_from_snapshot",
                                     f"{variant}: router type differs from the frozen config", path=cfg_path))
    return issues, evidence


# --- rule 1 & 3: records, status, metrics -----------------------------------

def _records(run_dir, manifest_ids, variants):
    issues, by_pair, extra = [], defaultdict(list), []
    path = Path(run_dir) / "results.jsonl"
    if not path.is_file():
        return [_issue("results_missing", "results.jsonl not found", path=path)], {}, [], []
    rows, bad = _read_jsonl(path)
    for row in bad:
        issues.append(_issue("results_line_unparseable", row))
    for row in rows:
        pair = (row.get("variant"), row.get("id"))
        if pair[0] not in variants or pair[1] not in manifest_ids:
            extra.append({"variant": pair[0], "id": pair[1],
                          "reason": "variant or case not in the expected protocol"})
            continue
        by_pair[pair].append(row)
    return issues, by_pair, extra, rows


def _planned_subset(protocol, manifest_cases):
    """Case ids a ``--max-samples`` run planned to cover, or None when unknowable.

    ``run_experiments`` selects ``manifest_rows[:max_samples]``, so the plan is
    the manifest-order prefix; anything else would be a guess.
    """
    count = protocol.get("selected_cases")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        return None
    if count > len(manifest_cases):
        return None
    return list(manifest_cases)[:count]


def _expected_pairs(protocol, variants, manifest_cases, by_pair):
    """Pairs the run was supposed to produce, plus subset notes.

    A declared subset must not be scored against the full manifest: that turns a
    legitimate ``--max-samples N`` smoke into N-missing error noise. The subset is
    still recorded as a limitation, and records beyond the declared plan are
    audited rather than silently dropped.
    """
    protocol = protocol if isinstance(protocol, dict) else {}
    planned = list(manifest_cases)
    notes, deferred = [], []
    if protocol.get("subset"):
        prefix = _planned_subset(protocol, manifest_cases)
        if prefix is None:
            notes.append(_issue("subset_plan_unknown",
                                "protocol.json declares a subset but no usable selected_cases; "
                                "audited against the full manifest", severity="warning"))
        else:
            planned = prefix
            declared = protocol.get("planned_runs")
            if isinstance(declared, int) and not isinstance(declared, bool) \
                    and declared != len(prefix) * len(variants):
                notes.append(_issue("subset_plan_mismatch",
                                    f"planned_runs={declared} but the declared subset implies "
                                    f"{len(prefix) * len(variants)}", severity="warning"))
    expected = [(variant, case_id) for variant in variants for case_id in planned]
    if planned != list(manifest_cases):
        inside = set(expected)
        outside = sorted(pair for pair in by_pair if pair[1] in manifest_cases and pair not in inside)
        expected += outside
        covered = {case_id for _, case_id in expected}
        deferred = [case_id for case_id in manifest_cases if case_id not in covered]
        notes.append(_issue("subset_deferred_cases",
                            f"{len(deferred)} manifest case(s) lie outside the declared subset "
                            f"(selected_cases={protocol.get('selected_cases')} of "
                            f"{len(manifest_cases)}); not expected, not counted as missing",
                            severity="info"))
        if outside:
            notes.append(_issue("subset_record_outside_plan",
                                f"{len(outside)} record(s) outside the declared subset were audited anyway",
                                severity="warning"))
    return expected, deferred, notes


def _case_report(record, run_dir, manifest_case):
    """Rule 3: per-case status, returncode agreement, pending tasks, metrics."""
    findings = []
    status = record.get("status")
    code = record.get("returncode")
    if status not in ("complete", "incomplete", "error"):
        findings.append(_issue("case_status_invalid", f"status={status!r}"))
    if isinstance(code, int):
        if (code == 0) != (status == "complete"):
            findings.append(_issue("returncode_contradicts_status",
                                   f"returncode={code} with status={status}"))
        if code not in (0, 2, 1, -9, -15):
            findings.append(_issue("unexpected_returncode", f"returncode={code}", severity="warning"))
    else:
        findings.append(_issue("returncode_missing", "No returncode recorded"))
    pending = record.get("pending_tasks")
    if status in ("incomplete", "error") and not pending and "error" not in record:
        findings.append(_issue("pending_tasks_missing",
                               "Incomplete/error case records neither pending tasks nor an error",
                               severity="warning"))
    if status == "complete" and pending:
        findings.append(_issue("complete_with_pending_tasks", f"pending={pending}"))
    if record.get("no_op") is True:
        findings.append(_issue("no_op_case",
                               "No plan and no tool ran; complete status is not restoration evidence",
                               severity="warning"))
    output = (record.get("output_metrics") or {}).get("metrics") or {}
    metric_state = {}
    for metric in SIX_METRICS:
        value = output.get(metric)
        if value is None:
            metric_state[metric] = "null" if metric in output else "absent"
        elif not _finite(value):
            metric_state[metric] = f"nonfinite:{value!r}"
            findings.append(_issue("metric_nonfinite", f"{metric}={value!r}"))
        else:
            metric_state[metric] = "ok"
    if "output_metrics" not in record and status == "complete":
        findings.append(_issue("output_metrics_missing", "Complete case has no output metrics"))
    if "metrics_error" in record:
        findings.append(_issue("metrics_error", str(record["metrics_error"]), severity="warning"))
    # Rule 1: evidence paths must exist and belong to this run.
    evidence = {}
    summary = record.get("summary")
    if summary:
        exists = Path(summary).is_file()
        inside = _within(summary, run_dir)
        evidence["summary"] = {"path": str(summary), "exists": exists, "within_run": inside}
        if not exists:
            findings.append(_issue("summary_missing", f"{summary} does not exist", path=summary))
        elif not inside:
            findings.append(_issue("summary_outside_run", f"{summary} is outside the run directory",
                                   path=summary))
        else:
            payload = _read_json(summary)
            if "__unreadable__" in payload:
                findings.append(_issue("summary_unreadable", payload["__unreadable__"], path=summary))
            else:
                for key in ("trials", "state_transitions", "initial_plan"):
                    if payload.get(key) != record.get(key) and key in payload:
                        findings.append(_issue("summary_record_divergence",
                                               f"{key} differs between summary.json and results.jsonl",
                                               severity="warning", path=summary))
    report = Path(run_dir) / str(record.get("variant")) / str(record.get("id")) / "report.json"
    evidence["report"] = {"path": str(report), "exists": report.is_file()}
    if not report.is_file():
        findings.append(_issue("report_missing", "Per-case report.json missing", path=report))
    return {"variant": record.get("variant"), "id": record.get("id"), "status": status,
            "returncode": code, "no_op": record.get("no_op"),
            "pending_tasks": pending, "completed_tasks": record.get("completed_tasks"),
            "initial_plan": record.get("initial_plan"),
            "error": record.get("error"), "metrics_error": record.get("metrics_error"),
            "metric_state": metric_state, "evidence": evidence,
            "input": manifest_case.get("input"), "gt": manifest_case.get("gt"),
            "operations": manifest_case.get("operations"),
            "summary": summary, "findings": findings}


# --- rules 4 & 5: candidate ranking and Identifier recheck ------------------

def _candidate_review(record):
    issues, groups = [], defaultdict(list)
    trials = record.get("trials") or []
    for index, trial in enumerate(trials):
        if not isinstance(trial, dict) or "assessment" not in trial:
            continue
        score = (trial.get("assessment") or {}).get("raw_score")
        key = (trial.get("round"), trial.get("task"))
        if not _finite(score):
            issues.append(_issue("trial_score_nonfinite",
                                 f"trial {index} round={key[0]} task={key[1]} raw_score={score!r}"))
            continue
        groups[key].append({"index": index, "tool": trial.get("tool"), "score": float(score),
                            "status": trial.get("status"), "selected": bool(trial.get("selected")),
                            "verification": trial.get("verification")})
    multi = []
    for (round_idx, task), rows in sorted(groups.items(), key=lambda item: (item[0][0] or 0, str(item[0][1]))):
        tools = [row["tool"] for row in rows if row["tool"]]
        distinct = sorted(set(tools))
        entry = {"round": round_idx, "task": task, "scored": len(rows),
                 "distinct_tools": distinct, "selected": next((r for r in rows if r["selected"]), None)}
        if len(distinct) < 2:
            entry["reason_not_multi"] = "fewer than two distinct tools scored in this round/task"
            if len(tools) > len(distinct):
                issues.append(_issue("repeated_tool_not_multi_candidate",
                                     f"round {round_idx}/{task}: the same tool was scored twice; "
                                     "a duplicate trial is not a second candidate",
                                     severity="warning"))
            multi.append(entry)
            continue
        best = max(rows, key=lambda row: row["score"])["score"]
        selected = [row for row in rows if row["selected"]]
        if len(selected) != 1:
            issues.append(_issue("selection_count_invalid",
                                 f"round {round_idx}/{task}: {len(selected)} trials marked selected"))
        elif selected[0]["score"] < best:
            issues.append(_issue("wrong_candidate_selected",
                                 f"round {round_idx}/{task}: selected {selected[0]['tool']} "
                                 f"score={selected[0]['score']:.4f} below best {best:.4f}"))
        multi.append(entry)
    accepted = [t for t in trials if isinstance(t, dict) and t.get("status") == "accepted"]
    acceptance = []
    for trial in accepted:
        verified = (trial.get("verification") == "identifier"
                    and bool(trial.get("verification_evaluations")))
        # Older summaries have no decision_source. Inferring it from the record
        # (rather than defaulting to the Identifier) keeps the audit honest about
        # legacy runs: an accepted trial with no Identifier recheck was accepted
        # on the Assessor's band, whatever the field was called at the time.
        source = trial.get("decision_source") or (
            "identifier" if verified else "assessor_quality_band")
        entry = {"round": trial.get("round"), "task": trial.get("task"), "tool": trial.get("tool"),
                 "severity": trial.get("severity"), "decision_source": source,
                 "identifier_severity": trial.get("identifier_severity"),
                 "identifier_recheck": verified}
        if not verified:
            issues.append(_issue("accepted_without_identifier_recheck",
                                 f"round {trial.get('round')}/{trial.get('task')} accepted without a "
                                 f"recorded Identifier re-evaluation (decision_source={source})"))
        acceptance.append(entry)
    return issues, {"multi_candidate_groups": multi,
                    "real_multi_candidate": any(len(g["distinct_tools"]) >= 2 for g in multi),
                    "accepted_trials": acceptance}


# --- rule 6 & 7: transitions, interpolation ---------------------------------

def _transition_review(record):
    issues, reported = [], {"rollback": [], "rescheduled": [], "other": []}
    transitions = record.get("state_transitions") or []
    rounds = [t.get("round") for t in transitions if isinstance(t, dict)]
    if any(b is not None and a is not None and b < a for a, b in zip(rounds, rounds[1:])):
        issues.append(_issue("transition_order_invalid", f"rounds not monotonic: {rounds}"))
    for index, transition in enumerate(transitions):
        if not isinstance(transition, dict):
            issues.append(_issue("transition_unparseable", f"transition {index} is {type(transition).__name__}"))
            continue
        action = transition.get("action")
        entry = {"round": transition.get("round"), "task": transition.get("task"),
                 "before": {"frames": transition.get("frame_count_before"),
                            "fps": transition.get("fps_before")},
                 "after": {"frames": transition.get("frame_count_after"),
                           "fps": transition.get("fps_after")}}
        if action in ("rollback", "recover_best"):
            if transition.get("frame_count_before") is None or transition.get("frame_count_after") is None:
                issues.append(_issue("rollback_evidence_incomplete",
                                     f"round {transition.get('round')}: frame counts missing; "
                                     "state restoration cannot be verified"))
            elif (action == "rollback"
                  and transition["frame_count_before"] != transition["frame_count_after"]):
                # A true rollback must restore the snapshot exactly. A best-so-far
                # recovery is allowed to change the frame count, because the tool
                # that produced it may have resampled; the recovery record below
                # is what makes that difference auditable.
                issues.append(_issue("rollback_frame_change",
                                     f"round {transition.get('round')}: rollback changed frame count "
                                     f"{transition['frame_count_before']} -> {transition['frame_count_after']}"))
            if (transition.get("fps_before") is not None and transition.get("fps_after") is not None
                    and action == "rollback"
                    and not math.isclose(transition["fps_before"], transition["fps_after"], rel_tol=1e-6)):
                issues.append(_issue("rollback_fps_change",
                                     f"round {transition.get('round')}: fps {transition['fps_before']} "
                                     f"-> {transition['fps_after']}"))
            entry["action"] = action
            entry["recovered"] = transition.get("recovered")
            if action == "recover_best" and not transition.get("recovered"):
                issues.append(_issue("recover_best_evidence_missing",
                                     f"round {transition.get('round')}: recover_best without a "
                                     "recovered candidate record"))
            reported["rollback"].append(entry)
        elif action == "rescheduled":
            entry["prior_plan"] = transition.get("prior_plan")
            entry["new_plan"] = transition.get("new_plan")
            if not transition.get("prior_plan") or not transition.get("new_plan"):
                issues.append(_issue("reschedule_plan_missing",
                                     f"round {transition.get('round')}: prior/new plan not both recorded"))
            elif transition["prior_plan"] == transition["new_plan"]:
                issues.append(_issue("reschedule_identical_plan",
                                     f"round {transition.get('round')}: reschedule produced the same plan",
                                     severity="warning"))
            if transition.get("frame_count_after") is None:
                issues.append(_issue("reschedule_frame_count_missing",
                                     f"round {transition.get('round')}: frame count after reschedule missing"))
            reported["rescheduled"].append(entry)
        else:
            reported["other"].append({"round": transition.get("round"), "task": transition.get("task"),
                                      "action": action})
    return issues, reported


def _interpolation_review(record, summary, manifest_case, config):
    """Rule 7: actual input FPS, integer factor k, output FPS, (N-1)*k+1, dense GT."""
    issues = []
    operations = manifest_case.get("operations") or []
    interpolation_trials = [t for t in (record.get("trials") or [])
                            if isinstance(t, dict) and (t.get("task") == "video_frame_interpolation"
                                                        or str(t.get("tool", "")).startswith("gimmvfi"))]
    relevant = "low frame rate" in operations or bool(interpolation_trials)
    if not relevant:
        return [], None
    if not summary:
        return [_issue("interpolation_summary_missing",
                       "Case needs interpolation but has no summary.json")], None
    input_fps = summary.get("input_fps")
    input_frames = summary.get("input_frame_count")
    output_fps = summary.get("fps")
    output_frames = summary.get("frame_count")
    entry = {"input_fps": input_fps, "input_frames": input_frames, "output_fps": output_fps,
             "output_frames": output_frames, "trials": len(interpolation_trials),
             "completed": "video_frame_interpolation" in (record.get("completed_tasks") or [])}
    if not all(_finite(x) for x in (input_fps, input_frames, output_fps, output_frames)):
        issues.append(_issue("interpolation_timing_missing",
                             "input/output fps or frame counts are missing or non-finite"))
        return issues, entry
    ratio = output_fps / input_fps
    k = round(ratio)
    entry["fps_ratio"] = ratio
    if ratio <= 0 or not math.isclose(ratio, k, rel_tol=1e-6):
        issues.append(_issue("interpolation_noninteger_factor",
                             f"output/input fps ratio = {ratio!r} is not an integer frame-rate multiple"))
        return issues, entry
    entry["factor"] = k
    expected_frames = (int(input_frames) - 1) * k + 1
    entry["expected_frames"] = expected_frames
    entry["frame_rule_ok"] = int(output_frames) == expected_frames
    if not entry["frame_rule_ok"]:
        issues.append(_issue("interpolation_frame_count_rule",
                             f"(N-1)*k+1 = {expected_frames} but output has {output_frames} frames"))
    target = (((config or {}).get("toolbox") or {}).get("models") or {}).get("gimmvfi_r_arb", {})
    target = (target or {}).get("target_fps")
    if target:
        entry["target_fps"] = target
        if not math.isclose(output_fps, float(target), rel_tol=1e-6):
            issues.append(_issue("interpolation_target_fps", f"output {output_fps} != target {target}"))
    span = (int(output_frames) - 1) / output_fps
    recorded_span = summary.get("endpoint_span_seconds")
    entry["output_span_seconds"] = span
    if _finite(recorded_span) and not math.isclose(span, recorded_span, rel_tol=1e-6):
        issues.append(_issue("interpolation_span_mismatch",
                             f"(N-1)/fps = {span:.6f} but summary recorded {recorded_span:.6f}"))
    input_span = (int(input_frames) - 1) / input_fps
    entry["input_span_seconds"] = input_span
    if not math.isclose(input_span, span, rel_tol=1e-6, abs_tol=1e-6):
        issues.append(_issue("interpolation_endpoint_span_changed",
                             f"input span {input_span:.6f}s != output span {span:.6f}s"))
    gt = manifest_case.get("gt")
    timing = manifest_case.get("timing") or {}
    retained = timing.get("retained_indices")
    expected_gt = (retained[-1] + 1) if retained else None
    entry["gt_expected_frames"] = expected_gt
    if gt and Path(gt).is_dir():
        metadata = Path(gt) / "metadata.json"
        if metadata.is_file():
            meta = _read_json(metadata)
            entry["gt_frames"] = meta.get("frame_count")
            entry["gt_fps"] = meta.get("fps")
            if expected_gt is not None and meta.get("frame_count") != expected_gt:
                issues.append(_issue("gt_dense_endpoint_mismatch",
                                     f"dense GT has {meta.get('frame_count')} frames, expected {expected_gt}",
                                     path=metadata))
            if _finite(meta.get("fps")) and not math.isclose(float(meta["fps"]), float(output_fps),
                                                             rel_tol=1e-6):
                issues.append(_issue("gt_fps_mismatch",
                                     f"GT fps {meta['fps']} != output fps {output_fps}", path=metadata))
            elif expected_gt is not None and int(output_frames) != expected_gt:
                issues.append(_issue("output_gt_frame_mismatch",
                                     f"output {output_frames} frames vs dense GT {expected_gt}"))
    return issues, entry


# --- metric coverage --------------------------------------------------------

def _metric_coverage(records):
    per_variant = {}
    for variant in sorted({row["variant"] for row in records if row.get("variant")}):
        rows = [row for row in records if row.get("variant") == variant]
        completed = [row for row in rows if row.get("status") == "complete"]
        entry = {"attempted": len(rows), "complete": len(completed),
                 "status_counts": dict(Counter(row.get("status") for row in rows)),
                 "no_op": sum(1 for row in rows if row.get("no_op")),
                 "metrics": {}, "nonfinite": []}
        for metric in SIX_METRICS:
            def values(subset):
                result = []
                for row in subset:
                    value = ((row.get("output_metrics") or {}).get("metrics") or {}).get(metric)
                    if value is None:
                        continue
                    if not _finite(value):
                        entry["nonfinite"].append({"id": row.get("id"), "metric": metric,
                                                   "value": repr(value)})
                        continue
                    result.append(float(value))
                return result
            all_values, complete_values = values(rows), values(completed)
            entry["metrics"][metric] = {
                "denominator_all": len(all_values),
                "denominator_complete": len(complete_values),
                "mean_all": sum(all_values) / len(all_values) if all_values else None,
                "mean_complete": sum(complete_values) / len(complete_values) if complete_values else None}
        per_variant[variant] = entry
    return {"per_variant": per_variant,
            "aggregation_note": "Means are diagnostics only; 11 deterministic cases cannot "
                                "estimate population quality and must not be compared to the paper tables."}


# --- entry point ------------------------------------------------------------

def _order_review(records, variants):
    """Check that an order comparison only changed the order.

    Three things are verified, and nothing else is inferred:

    1. ``planned_order`` is exactly a permutation of ``agenda`` — a policy must
       not add, drop or duplicate a task.
    2. ``executed_order`` follows ``planned_order``. Reflection may stop early,
       so it need not be complete, but it must never reorder what did run.
    3. Across variants of the same case, the ``agenda`` and the candidate tool
       lists are identical. If the diagnosis differed, the variants differ in
       more than the declared variable and the comparison is void.

    The policy recorded in each variant's config is checked against its name,
    because a run labelled ``order_reverse`` that actually executed agenda order
    would otherwise look like a result.
    """
    findings, cases, mismatched = [], [], []
    by_case = defaultdict(dict)
    for record in records:
        entry = record.get("task_order")
        if not isinstance(entry, dict):
            continue
        variant, case = record.get("variant"), record.get("id")
        agenda = entry.get("agenda") or []
        planned = entry.get("planned_order") or []
        executed = entry.get("executed_order") or []
        expected_policy = ABLATIONS.get(variant, {}).get("order_policy")
        if expected_policy is None:
            findings.append(_issue("order_policy_undeclared",
                                   f"{variant}/{case}: variant has no declared order policy"))
        elif entry.get("policy") != expected_policy:
            findings.append(_issue("order_policy_mismatch",
                                   f"{variant}/{case}: summary says {entry.get('policy')!r}, "
                                   f"variant declares {expected_policy!r}"))
        if sorted(planned) != sorted(agenda) or len(set(planned)) != len(planned):
            findings.append(_issue("order_plan_not_a_permutation",
                                   f"{variant}/{case}: planned={planned} is not a permutation of agenda={agenda}"))
        position = {task: index for index, task in enumerate(planned)}
        order_of_execution = [position.get(task) for task in executed]
        if any(index is None for index in order_of_execution):
            findings.append(_issue("order_executed_unknown_task",
                                   f"{variant}/{case}: executed={executed} contains a task outside planned={planned}"))
        elif order_of_execution != sorted(order_of_execution):
            findings.append(_issue("order_executed_reordered",
                                   f"{variant}/{case}: executed={executed} is not a prefix of planned={planned}"))
        if entry.get("policy") == "random" and not isinstance(entry.get("seed"), int):
            findings.append(_issue("order_random_unseeded",
                                   f"{variant}/{case}: random policy without an integer seed"))
        by_case[case][variant] = {"agenda": agenda, "planned": planned,
                                  "executed": executed, "policy": entry.get("policy"),
                                  "seed": entry.get("seed")}
        cases.append({"variant": variant, "id": case, "policy": entry.get("policy"),
                      "planned_order": planned, "executed_order": executed})
    for case, per_variant in by_case.items():
        agendas = {tuple(entry["agenda"]) for entry in per_variant.values()}
        if len(agendas) > 1:
            mismatched.append(case)
            findings.append(_issue("order_agenda_differs_between_variants",
                                   f"{case}: the diagnosis differed between variants "
                                   f"({[list(a) for a in agendas]}), so the orders are not comparable"))
        orders = {tuple(entry["planned"]) for entry in per_variant.values()}
        identical = len(orders) == 1 and len(per_variant) > 1
        if identical:
            findings.append(_issue("order_identical_across_variants",
                                   f"{case}: every variant planned the same order {list(orders)[0]}; "
                                   "this case cannot separate the policies",
                                   severity="warning"))
    declared = sorted({v for v in variants if ABLATIONS.get(v, {}).get("order_policy")})
    return findings, {"declared_variants": declared, "cases": cases,
                      "agenda_mismatch_cases": mismatched,
                      "note": "Order evidence only. A differing agenda voids the comparison; "
                              "identical planned orders make a case uninformative, not wrong."}


def audit_run(run_dir, manifest_path, snapshot_path=None):
    run_dir = Path(run_dir).resolve()
    issues = []
    if not run_dir.is_dir():
        return {"schema_version": SCHEMA_VERSION, "run_dir": str(run_dir),
                "run_integrity": {"status": "no_dir", "issues": [
                    _issue("run_dir_missing", "Run directory does not exist")]},
                "execution_coverage": {}, "metric_coverage": {},
                "limitations": ["Nothing was audited"], "evidence_paths": {},
                "quality_validated": False, "paper_comparable": False}
    protocol = _read_json(run_dir / "protocol.json")
    if "__unreadable__" in protocol:
        issues.append(_issue("protocol_unreadable", protocol["__unreadable__"]))
        protocol = {}
    manifest = _read_json(manifest_path) if manifest_path else {}
    if "__unreadable__" in manifest:
        issues.append(_issue("manifest_unreadable", manifest["__unreadable__"]))
        manifest = {}
    cases = manifest.get("cases") if isinstance(manifest, dict) else None
    manifest_cases = {row["id"]: row for row in (cases or []) if isinstance(row, dict) and row.get("id")}
    if not manifest_cases:
        issues.append(_issue("manifest_empty", "Manifest has no cases to audit against"))
    variants = sorted({p.name for p in run_dir.iterdir() if p.is_dir() and p.name in ABLATIONS}
                      | set(protocol.get("variants") or []))
    if not variants:
        issues.append(_issue("variants_unknown", "No ablation variant directory found"))

    provenance_issues, provenance = _provenance(run_dir, manifest_path, snapshot_path, protocol)
    issues += provenance_issues
    record_issues, by_pair, extra, records = _records(run_dir, set(manifest_cases), set(variants))
    issues += record_issues

    expected, deferred, subset_notes = _expected_pairs(protocol, variants, manifest_cases, by_pair)
    missing = [{"variant": v, "id": c} for v, c in expected if (v, c) not in by_pair]
    duplicates = [{"variant": v, "id": c, "count": len(rows)}
                  for (v, c), rows in sorted(by_pair.items()) if len(rows) > 1]
    for item in subset_notes:
        issues.append(item)
    for item in missing:
        issues.append(_issue("case_missing", f"no record for {item['variant']}/{item['id']}"))
    for item in duplicates:
        issues.append(_issue("case_duplicate",
                             f"{item['count']} records for {item['variant']}/{item['id']}"))
    for item in extra:
        issues.append(_issue("case_extra", f"unexpected record {item['variant']}/{item['id']}: {item['reason']}"))

    per_case, case_findings = [], []
    for variant, case_id in expected:
        rows = by_pair.get((variant, case_id))
        if not rows:
            continue
        record = rows[-1]
        summary_payload = _read_json(record["summary"]) if record.get("summary") else {}
        if "__unreadable__" in summary_payload:
            summary_payload = {}
        case = _case_report(record, run_dir, manifest_cases[case_id])
        config = yaml.safe_load((run_dir / variant / "config.yaml").read_text()) \
            if (run_dir / variant / "config.yaml").is_file() else {}
        candidate_issues, candidate_info = _candidate_review(record)
        transition_issues, transition_info = _transition_review(record)
        interpolation_issues, interpolation_info = _interpolation_review(
            record, summary_payload, manifest_cases[case_id], config)
        case["candidates"] = candidate_info
        case["transitions"] = transition_info
        case["interpolation"] = interpolation_info
        case["mode"] = record.get("mode")
        case["findings"] += candidate_issues + transition_issues + interpolation_issues
        case_findings += case["findings"]
        per_case.append(case)

    # Execution coverage across the whole run (rules 4-7 and 8).
    modes = Counter(case.get("mode") for case in per_case)
    real_model_cases = sum(1 for case in per_case if case.get("mode") == "model_agents")
    multi = [case for case in per_case if (case["candidates"] or {}).get("real_multi_candidate")]
    accepted = [{"variant": case["variant"], "id": case["id"], **trial}
                for case in per_case for trial in (case["candidates"] or {}).get("accepted_trials", [])]
    identifier_ok = [trial for trial in accepted if trial.get("identifier_recheck")]
    rollbacks = [{"variant": case["variant"], "id": case["id"], **entry}
                 for case in per_case for entry in (case["transitions"] or {}).get("rollback", [])]
    # A recovery leaves tool output in the video while the task stays pending.
    # Counting it separately keeps "the run restored the input" and "the run
    # kept a rejected candidate" from reading as the same execution coverage.
    recoveries = [entry for entry in rollbacks if entry.get("action") == "recover_best"]
    reschedules = [{"variant": case["variant"], "id": case["id"], **entry}
                   for case in per_case for entry in (case["transitions"] or {}).get("rescheduled", [])]
    interpolation_cases = [{"variant": case["variant"], "id": case["id"], **case["interpolation"]}
                           for case in per_case if case.get("interpolation")]

    def branch(name, observed, note):
        return {"branch": name, "observed": observed,
                "status": "observed" if observed else "not_observed",
                "note": note,
                "cpu_branch_evidence": [] if observed else CPU_BRANCH_EVIDENCE}

    execution = {
        "cases": per_case,
        "mode_counts": dict(modes),
        "real_model_agent_cases": real_model_cases,
        "branches": {
            "multi_candidate_same_round_task": branch(
                "multi_candidate_same_round_task", bool(multi),
                f"{len(multi)} case(s) scored at least two distinct tools in one round/task"),
            "accepted_with_identifier_recheck": branch(
                "accepted_with_identifier_recheck", bool(identifier_ok),
                f"{len(identifier_ok)} accepted trial(s) carry an Identifier re-evaluation"),
            "rollback": branch("rollback", bool(rollbacks),
                               f"{len(rollbacks)} rollback transition(s) with frame/fps evidence"),
            "recover_best": branch(
                "recover_best", bool(recoveries),
                f"{len(recoveries)} rejected round(s) kept their best candidate instead of "
                "the input snapshot"),
            "reschedule": branch("reschedule", bool(reschedules),
                                 f"{len(reschedules)} reschedule transition(s) with prior/new plan"),
            "frame_interpolation": branch(
                "frame_interpolation", any(c.get("completed") for c in interpolation_cases),
                f"{len(interpolation_cases)} case(s) required interpolation"),
        },
        "multi_candidate_cases": [{k: c[k] for k in ("variant", "id")} for c in multi],
        "accepted_trials": accepted,
        "rollbacks": rollbacks,
        "recoveries": recoveries,
        "reschedules": reschedules,
        "interpolation": interpolation_cases,
    }
    metric_coverage = _metric_coverage(records)
    order_issues, order_evidence = _order_review(records, variants)
    issues += order_issues

    severity_counts = Counter(issue["severity"] for issue in issues + case_findings)
    hard = severity_counts.get("error", 0)
    coverage_complete = not missing and not duplicates and not extra
    integrity_status = ("ok" if hard == 0 and coverage_complete and manifest_cases
                        else "failed")
    integrity = {
        "status": integrity_status,
        "expected_pairs": len(expected), "record_pairs": len(by_pair),
        "missing": missing, "duplicates": duplicates, "extra": extra,
        "outside_declared_subset": deferred,
        "issues": issues + case_findings,
        "issue_counts": dict(severity_counts),
        "references": provenance,
        "note": "Integrity covers files, hashes, records and configuration only. "
                "It does not assert that any branch ran or that quality improved.",
    }
    not_observed = [name for name, entry in execution["branches"].items()
                    if entry["status"] == "not_observed"]
    limitations = [
        "quality_validated=false and paper_comparable=false: this audit inspects evidence, "
        "not restoration quality or paper parity.",
        "Router is the offline ordering proxy; GPT-4o routing and retrieval gains are not exercised.",
        "Local REDS synthetic proxy and FineVD/InternLM3 substitutes, not MoA-VD/Res-VQ.",
        "A run directory can only evidence the branches it actually exercised; "
        "not_observed branches rest on CPU branch tests listed in evidence.",
        "Cross-user GPU preemption cannot be detected from run artifacts alone; consult launch.json.",
    ]
    if deferred:
        limitations.append(
            f"This run covers {len(set(c for _, c in expected))} of {len(manifest_cases)} manifest "
            f"case(s); {len(deferred)} case(s) outside the declared subset are unmeasured, "
            "not failed and not missing.")
    evidence_paths = {
        "run_dir": str(run_dir),
        "protocol": str(run_dir / "protocol.json"),
        "results": str(run_dir / "results.jsonl"),
        "summary": str(run_dir / "summary.json"),
        "existing_acceptance": str(run_dir / "execution_acceptance.json"),
        "manifest": str(manifest_path) if manifest_path else None,
        "snapshot": str(snapshot_path) if snapshot_path else None,
        "launcher": str(Path(str(run_dir) + ".launcher")),
        "cpu_branch_tests": CPU_BRANCH_EVIDENCE,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "run_dir": str(run_dir),
        "run_integrity": integrity,
        "execution_coverage": execution,
        "order_coverage": order_evidence,
        "metric_coverage": metric_coverage,
        "branch_not_observed": not_observed,
        "limitations": limitations,
        "evidence_paths": evidence_paths,
        "quality_validated": False,
        "paper_comparable": False,
    }


def audit_exit_code(report):
    """0 = integrity ok, 2 = integrity failed, 3 = nothing auditable."""
    status = (report.get("run_integrity") or {}).get("status")
    return {"ok": 0, "failed": 2}.get(status, 3)
