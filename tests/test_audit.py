"""CPU fixture tests for the offline reproduction audit; never a real model result."""
import json
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from baseline.audit import audit_exit_code, audit_run
from baseline.media import write_frames
from baseline.reproduction import fingerprint

ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = ROOT / "scripts/eval/audit_reproduction_run.py"

GOOD = {"psnr": 24.0, "ssim": 0.7, "lpips": 0.32, "maniqa": 0.24, "clipiqa": 0.33, "musiq": 36.0}


def metrics(**overrides):
    return {"metrics": {**GOOD, **overrides}, "frame_count": 2, "sample_stride": 1,
            "alignment": "strict", "psnr_infinite": False}


def trial(round_idx=1, task="denoising", tool="vrt_denoise", score=40.0, *, selected=False,
          status="scored", verification=None, checks=None):
    row = {"round": round_idx, "task": task, "tool": tool, "status": status,
           "assessment": {"raw_score": score}}
    if selected:
        row["selected"] = True
    if verification:
        row["verification"] = verification
        row["verification_evaluations"] = checks or [[["noise", "none"]]]
    return row


def build_run(tmp_path, *, cases=("c1",), variants=("reflection",), record_overrides=None,
              transitions=None, trials=None, completed=("denoising",), status="complete",
              fps=24.0, frames=2, input_fps=None, input_frames=None, operations=None,
              summary_extra=None, write_summary=True, manifest_cases=None, protocol_extra=None):
    """Create a minimal but structurally real run directory."""
    manifest_cases = tuple(manifest_cases) if manifest_cases is not None else tuple(cases)
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    (run / "protocol.json").write_text(json.dumps({
        "manifest": str(tmp_path / "manifest.json"), "total_cases": len(manifest_cases),
        "selected_cases": len(cases), "variants": list(variants),
        "planned_runs": len(cases) * len(variants),
        "subset": False, "tools": None, "offline_router": True, "router_type": "offline",
        "training": False, "quality_validated": False, "metric_device": "cpu",
        "alignment": "strict", "sample_stride": 1, "seed": 0, **(protocol_extra or {})}))
    frames_dir = tmp_path / "frames"
    if not frames_dir.exists():
        write_frames(frames_dir, [np.zeros((8, 8, 3), np.uint8)] * 2, 24)
    records = []
    for variant in variants:
        variant_dir = run / variant
        variant_dir.mkdir(exist_ok=True)
        (variant_dir / "config.yaml").write_text(yaml.safe_dump({
            "agents": {"identifier": {"type": "qwen_vl_local", "schema": "video8", "device": "cuda"},
                       "assessor": {"type": "internlm_local", "device": "cuda", "dtype": "bfloat16"},
                       "router": {"type": "offline", "execution_mode": "reflection",
                                  "with_retrieval": False, "with_rollback": True,
                                  "with_reschedule": True}},
            "toolbox": {"image_tools": {"video_denoising": ["vrt_denoise", "rvrt_denoise_davis"]},
                        "models": {"gimmvfi_r_arb": {"target_fps": 24}}}}))
        for case_id in cases:
            case_dir = variant_dir / case_id
            case_dir.mkdir(exist_ok=True)
            work = case_dir / "case"
            work.mkdir(exist_ok=True)
            record = {
                "id": case_id, "variant": variant, "input": str(frames_dir), "gt": str(frames_dir),
                "status": status, "returncode": 0 if status == "complete" else 2,
                "mode": "model_agents", "initial_plan": list(completed),
                "completed_tasks": list(completed) if status == "complete" else [],
                "pending_tasks": [] if status == "complete" else ["denoising"],
                "no_op": not completed,
                "trials": trials if trials is not None else [
                    trial(tool="vrt_denoise", score=40.0),
                    trial(tool="rvrt_denoise_davis", score=50.0, selected=True,
                          status="accepted", verification="identifier")],
                "state_transitions": transitions if transitions is not None else [
                    {"round": 1, "task": "denoising", "action": "accepted",
                     "frame_count_before": 2, "fps_before": 24.0,
                     "frame_count_after": 2, "fps_after": 24.0}],
                "output_metrics": metrics(),
                "input_metrics": metrics(psnr=20.0),
            }
            if record_overrides:
                record.update(record_overrides)
            if write_summary:
                summary = {"status": record["status"], "trials": record["trials"],
                           "state_transitions": record["state_transitions"],
                           "initial_plan": record["initial_plan"],
                           "frame_count": record.get("frame_count", frames),
                           "fps": record.get("fps", fps),
                           "input_fps": record.get("input_fps", fps if input_fps is None else input_fps),
                           "input_frame_count": record.get("input_frame_count",
                                                           frames if input_frames is None else input_frames),
                           "endpoint_span_seconds": (record.get("frame_count", frames) - 1)
                                                    / record.get("fps", fps),
                           "lossless_output": str(work / "result_frames")}
                if summary_extra:
                    summary.update(summary_extra)
                summary_path = work / "summary.json"
                summary_path.write_text(json.dumps(summary))
                record["summary"] = str(summary_path)
            (case_dir / "report.json").write_text(json.dumps(record))
            records.append(record)
    with (run / "results.jsonl").open("w") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"cases": [
        {"id": case_id, "input": str(frames_dir), "gt": str(frames_dir),
         "operations": operations or ["noise"],
         "timing": {"retained_indices": list(range(frames)), "fps": fps}}
        for case_id in manifest_cases]}))
    snapshot = {"schema": 1, "weight_freeze": "full_sha256", "asset_inventory": [],
                "files": [fingerprint(manifest)]}
    snapshot_path = tmp_path / "snapshot.json"
    snapshot_path.write_text(json.dumps(snapshot))
    return {"run": run, "manifest": manifest, "snapshot": snapshot_path, "records": records}


def codes(report):
    return [issue["code"] for issue in report["run_integrity"]["issues"]]


def case_findings(report, case_id="c1"):
    case = next(c for c in report["execution_coverage"]["cases"] if c["id"] == case_id)
    return [issue["code"] for issue in case["findings"]]


# --- structure -------------------------------------------------------------

def test_empty_run_directory_is_not_a_pass(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    report = audit_run(empty, tmp_path / "missing-manifest.json", None)
    assert report["quality_validated"] is False and report["paper_comparable"] is False
    assert report["run_integrity"]["status"] == "failed"
    assert "results_missing" in codes(report)
    assert audit_exit_code(report) == 2
    missing = audit_run(tmp_path / "nope", tmp_path / "missing.json", None)
    assert missing["run_integrity"]["status"] == "no_dir" and audit_exit_code(missing) == 3


def test_missing_duplicate_and_extra_cases_are_all_reported(tmp_path):
    fixture = build_run(tmp_path, cases=("c1", "c2"))
    lines = (fixture["run"] / "results.jsonl").read_text().splitlines()
    duplicate = lines[0]
    (fixture["run"] / "results.jsonl").write_text("\n".join(lines[:1] + [duplicate]) + "\n")
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    integrity = report["run_integrity"]
    assert integrity["status"] == "failed"
    assert {"variant": "reflection", "id": "c2"} in integrity["missing"]
    assert any(item["id"] == "c1" and item["count"] == 2 for item in integrity["duplicates"])
    extra = {"id": "ghost", "variant": "reflection", "status": "complete", "trials": [],
             "output_metrics": metrics()}
    with (fixture["run"] / "results.jsonl").open("a") as stream:
        stream.write(json.dumps(extra) + "\n")
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    assert any(item["id"] == "ghost" for item in report["run_integrity"]["extra"])
    assert "case_extra" in codes(report)


def test_fake_complete_status_is_caught(tmp_path):
    fixture = build_run(tmp_path, status="complete", record_overrides={"returncode": 2})
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    assert "returncode_contradicts_status" in case_findings(report)
    assert report["run_integrity"]["status"] == "failed"


def test_nonfinite_metric_is_never_filled_or_averaged(tmp_path):
    fixture = build_run(tmp_path, record_overrides={
        "output_metrics": {"metrics": {**GOOD, "psnr": float("nan")}}})
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    assert "metric_nonfinite" in case_findings(report)
    coverage = report["metric_coverage"]["per_variant"]["reflection"]
    assert coverage["metrics"]["psnr"]["denominator_complete"] == 0
    assert coverage["metrics"]["psnr"]["mean_complete"] is None
    assert coverage["metrics"]["ssim"]["denominator_complete"] == 1
    assert coverage["nonfinite"] and coverage["nonfinite"][0]["metric"] == "psnr"


def test_null_psnr_perfect_is_reported_as_no_denominator_not_zero(tmp_path):
    fixture = build_run(tmp_path, record_overrides={
        "output_metrics": {"metrics": {**GOOD, "psnr": None}, "psnr_infinite": True}})
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    coverage = report["metric_coverage"]["per_variant"]["reflection"]["metrics"]["psnr"]
    assert coverage["mean_complete"] is None and coverage["denominator_complete"] == 0
    assert "metric_nonfinite" not in case_findings(report)


def test_no_op_case_is_flagged(tmp_path):
    fixture = build_run(tmp_path, trials=[], completed=(), record_overrides={"no_op": True})
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    assert "no_op_case" in case_findings(report)
    assert report["metric_coverage"]["per_variant"]["reflection"]["no_op"] == 1


# --- rule 4/5: candidates and Identifier ------------------------------------

def test_two_tasks_with_one_candidate_each_is_not_a_multi_candidate_group(tmp_path):
    fixture = build_run(tmp_path, trials=[
        trial(round_idx=1, task="denoising", tool="vrt_denoise", score=10, selected=True,
              status="accepted", verification="identifier"),
        trial(round_idx=1, task="brightening", tool="mirnet", score=20, status="accepted",
              verification="identifier")])
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    branch = report["execution_coverage"]["branches"]["multi_candidate_same_round_task"]
    assert branch["status"] == "not_observed"
    assert report["execution_coverage"]["branches"]["accepted_with_identifier_recheck"]["status"] == "observed"


def test_same_tool_twice_is_not_a_second_candidate(tmp_path):
    fixture = build_run(tmp_path, trials=[
        trial(tool="vrt_denoise", score=10), trial(tool="vrt_denoise", score=99, selected=True,
                                                   status="accepted", verification="identifier")])
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    assert "repeated_tool_not_multi_candidate" in case_findings(report)
    assert report["execution_coverage"]["branches"]["multi_candidate_same_round_task"]["status"] == "not_observed"


def test_selecting_a_lower_mos_candidate_fails_the_audit(tmp_path):
    fixture = build_run(tmp_path, trials=[
        trial(tool="vrt_denoise", score=60.0, selected=True, status="accepted",
              verification="identifier"),
        trial(tool="rvrt_denoise_davis", score=70.0)])
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    assert "wrong_candidate_selected" in case_findings(report)
    assert report["run_integrity"]["status"] == "failed"


def test_accepted_without_identifier_recheck_is_reported(tmp_path):
    fixture = build_run(tmp_path, trials=[
        trial(tool="vrt_denoise", score=10), trial(tool="rvrt_denoise_davis", score=20,
                                                   selected=True, status="accepted")])
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    assert "accepted_without_identifier_recheck" in case_findings(report)
    assert report["execution_coverage"]["branches"]["accepted_with_identifier_recheck"]["status"] == "not_observed"


def test_multi_candidate_branch_is_observed_with_two_distinct_tools(tmp_path):
    fixture = build_run(tmp_path)
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    execution = report["execution_coverage"]
    assert execution["branches"]["multi_candidate_same_round_task"]["status"] == "observed"
    group = execution["cases"][0]["candidates"]["multi_candidate_groups"][0]
    assert group["distinct_tools"] == ["rvrt_denoise_davis", "vrt_denoise"]
    assert group["selected"]["tool"] == "rvrt_denoise_davis"
    assert execution["accepted_trials"][0]["identifier_recheck"] is True


# --- rule 6: rollback / reschedule -----------------------------------------

def test_rollback_without_frame_evidence_is_unknown(tmp_path):
    fixture = build_run(tmp_path, transitions=[{"round": 1, "task": "denoising", "action": "rollback"}])
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    assert "rollback_evidence_incomplete" in case_findings(report)
    branch = report["execution_coverage"]["branches"]["rollback"]
    assert branch["status"] == "observed"  # a rollback happened, evidence incomplete


def test_rollback_that_changes_frames_or_fps_is_flagged(tmp_path):
    fixture = build_run(tmp_path, transitions=[{
        "round": 1, "task": "denoising", "action": "rollback",
        "frame_count_before": 2, "frame_count_after": 3,
        "fps_before": 24.0, "fps_after": 30.0}])
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    findings = case_findings(report)
    assert "rollback_frame_change" in findings and "rollback_fps_change" in findings


def test_reschedule_requires_prior_and_new_plan(tmp_path):
    fixture = build_run(tmp_path, transitions=[{
        "round": 1, "task": "denoising", "action": "rescheduled",
        "prior_plan": ["denoising"], "new_plan": ["denoising"],
        "frame_count_before": 2, "fps_before": 24.0, "frame_count_after": 2, "fps_after": 24.0}])
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    assert "reschedule_identical_plan" in case_findings(report)
    assert report["execution_coverage"]["branches"]["reschedule"]["status"] == "observed"


def test_naturally_absent_branches_are_not_observed_with_cpu_evidence(tmp_path):
    fixture = build_run(tmp_path, transitions=[], trials=[])
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    branches = report["execution_coverage"]["branches"]
    assert branches["rollback"]["status"] == "not_observed"
    assert branches["rollback"]["cpu_branch_evidence"]
    assert "rollback" in report["branch_not_observed"]


# --- rule 7: interpolation -------------------------------------------------

def test_interpolation_frame_rule_is_verified_against_actual_fps(tmp_path):
    fixture = build_run(tmp_path, operations=["low frame rate"], fps=24.0, frames=13,
                        input_fps=6.0, input_frames=4, completed=("video_frame_interpolation",))
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    entry = report["execution_coverage"]["interpolation"][0]
    assert entry["factor"] == 4 and entry["expected_frames"] == 13 and entry["frame_rule_ok"] is True
    assert "interpolation_frame_count_rule" not in case_findings(report)
    assert report["execution_coverage"]["branches"]["frame_interpolation"]["status"] == "observed"


def test_interpolation_timing_error_is_flagged(tmp_path):
    fixture = build_run(tmp_path, operations=["low frame rate"], fps=24.0, frames=12,
                        input_fps=6.0, input_frames=4)
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    findings = case_findings(report)
    assert "interpolation_frame_count_rule" in findings
    assert report["run_integrity"]["status"] == "failed"


def test_noninteger_interpolation_factor_is_rejected(tmp_path):
    fixture = build_run(tmp_path, operations=["low frame rate"], fps=24.0, frames=20,
                        input_fps=9.0, input_frames=10)
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    entry = report["execution_coverage"]["interpolation"][0]
    assert "factor" not in entry, "24/9 is not an integer frame-rate multiple"
    assert "interpolation_noninteger_factor" in case_findings(report)


def test_dense_gt_endpoint_mismatch_is_flagged(tmp_path):
    fixture = build_run(tmp_path, operations=["low frame rate"], fps=24.0, frames=13,
                        input_fps=6.0, input_frames=4)
    gt = tmp_path / "dense_gt"
    write_frames(gt, [np.zeros((8, 8, 3), np.uint8)] * 10, 24)
    manifest = json.loads(fixture["manifest"].read_text())
    manifest["cases"][0]["gt"] = str(gt)
    manifest["cases"][0]["timing"]["retained_indices"] = list(range(4))
    fixture["manifest"].write_text(json.dumps(manifest))
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    assert "gt_dense_endpoint_mismatch" in case_findings(report)


# --- integrity vs coverage vs quality separation ---------------------------

def test_normal_record_passes_integrity_but_never_claims_quality(tmp_path):
    fixture = build_run(tmp_path)
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    assert report["run_integrity"]["status"] == "ok", report["run_integrity"]["issues"]
    assert report["quality_validated"] is False and report["paper_comparable"] is False
    assert report["run_integrity"]["references"]["snapshot"]["ok"] is True
    assert audit_exit_code(report) == 0
    assert all(entry["denominator_complete"] == 1
               for entry in report["metric_coverage"]["per_variant"]["reflection"]["metrics"].values())


def test_changed_snapshot_file_fails_integrity(tmp_path):
    fixture = build_run(tmp_path)
    fixture["manifest"].write_text(fixture["manifest"].read_text() + "\n")
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    assert "snapshot_verify_failed" in codes(report)
    assert report["run_integrity"]["status"] == "failed"


def test_variant_config_must_match_its_ablation(tmp_path):
    fixture = build_run(tmp_path)
    config_path = fixture["run"] / "reflection" / "config.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["agents"]["router"]["with_rollback"] = False
    config_path.write_text(yaml.safe_dump(config))
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    assert "variant_router_mismatch" in codes(report)


def test_subset_protocol_is_recorded_as_a_limitation(tmp_path):
    fixture = build_run(tmp_path)
    protocol = json.loads((fixture["run"] / "protocol.json").read_text())
    protocol.update(subset=True, tools=["vrt_denoise"])
    (fixture["run"] / "protocol.json").write_text(json.dumps(protocol))
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    assert {"protocol_subset", "protocol_tools_reduced"} <= set(codes(report))
    assert report["run_integrity"]["references"]["cli_overlay"]["subset"] is True


def test_declared_subset_does_not_manufacture_missing_cases(tmp_path):
    """A real --max-samples 1 smoke covers 1 of 11 cases; that is not 10 failures."""
    fixture = build_run(tmp_path, cases=("c1",),
                        manifest_cases=("c1", "c2", "c3", "c4", "c5"),
                        protocol_extra={"subset": True, "total_cases": 5, "selected_cases": 1,
                                        "planned_runs": 1})
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    integrity = report["run_integrity"]
    assert integrity["status"] == "ok", integrity["issues"]
    assert audit_exit_code(report) == 0
    assert integrity["missing"] == [] and integrity["expected_pairs"] == 1
    assert integrity["outside_declared_subset"] == ["c2", "c3", "c4", "c5"]
    assert "case_missing" not in codes(report)
    assert "protocol_subset" in codes(report)
    codes_and_severity = {i["code"]: i["severity"] for i in integrity["issues"]}
    assert codes_and_severity["subset_deferred_cases"] == "info"
    assert any("unmeasured, not failed" in note for note in report["limitations"])


def test_subset_still_reports_the_case_it_actually_missed(tmp_path):
    fixture = build_run(tmp_path, cases=("c1",), manifest_cases=("c1", "c2"),
                        protocol_extra={"subset": True, "total_cases": 2, "selected_cases": 2,
                                        "planned_runs": 2})
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    integrity = report["run_integrity"]
    assert integrity["status"] == "failed"
    assert integrity["missing"] == [{"variant": "reflection", "id": "c2"}]
    assert "case_missing" in codes(report)
    assert integrity["outside_declared_subset"] == []


def test_subset_without_usable_count_falls_back_to_full_manifest_with_a_warning(tmp_path):
    fixture = build_run(tmp_path, cases=("c1",), manifest_cases=("c1", "c2"),
                        protocol_extra={"subset": True, "total_cases": 2,
                                        "selected_cases": None, "planned_runs": 1})
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    assert "subset_plan_unknown" in codes(report)
    assert report["run_integrity"]["status"] == "failed"
    assert {item["id"] for item in report["run_integrity"]["missing"]} == {"c2"}


def test_subset_record_outside_the_plan_is_audited_not_dropped(tmp_path):
    """Extra coverage beyond --max-samples must be inspected, not treated as noise."""
    fixture = build_run(tmp_path, cases=("c1", "c2"), manifest_cases=("c1", "c2", "c3"),
                        protocol_extra={"subset": True, "total_cases": 3, "selected_cases": 1,
                                        "planned_runs": 1})
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    integrity = report["run_integrity"]
    assert integrity["outside_declared_subset"] == ["c3"]
    assert "subset_record_outside_plan" in codes(report)
    assert "case_extra" not in codes(report)
    assert {case["id"] for case in report["execution_coverage"]["cases"]} == {"c1", "c2"}
    assert integrity["status"] == "ok", integrity["issues"]


def test_subset_plan_that_contradicts_planned_runs_is_a_warning(tmp_path):
    fixture = build_run(tmp_path, cases=("c1",), manifest_cases=("c1", "c2", "c3"),
                        protocol_extra={"subset": True, "total_cases": 3, "selected_cases": 1,
                                        "planned_runs": 3})
    report = audit_run(fixture["run"], fixture["manifest"], fixture["snapshot"])
    issues = {i["code"]: i["severity"] for i in report["run_integrity"]["issues"]}
    assert issues["subset_plan_mismatch"] == "warning"
    assert report["run_integrity"]["status"] == "ok"


# --- CLI -------------------------------------------------------------------

def test_cli_writes_report_and_refuses_overwrite(tmp_path):
    spec = importlib.util.spec_from_file_location("audit_cli", AUDIT_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fixture = build_run(tmp_path)
    output = tmp_path / "audit.json"
    argv = ["audit_reproduction_run.py", "--run-dir", str(fixture["run"]),
            "--manifest", str(fixture["manifest"]), "--snapshot", str(fixture["snapshot"]),
            "--output", str(output)]
    sys.argv = argv
    assert module.main() == 0
    report = json.loads(output.read_text())
    assert {"schema_version", "run_integrity", "execution_coverage", "metric_coverage",
            "limitations", "evidence_paths", "quality_validated", "paper_comparable"} <= set(report)
    sys.argv = argv
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
