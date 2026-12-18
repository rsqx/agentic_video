"""P2 audit helpers: the re-run may only claim what its own records show."""
import json
from pathlib import Path

from importlib import import_module
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "eval"))

audit_p2 = import_module("audit_p2_rerun")


def write_results(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in records) + "\n")


def test_failure_resolution_requires_the_same_tool_to_stop_failing(tmp_path):
    baseline = tmp_path / "before"
    write_results(baseline / "results.jsonl", [{
        "id": "c1", "variant": "reflection", "status": "incomplete",
        "trials": [
            {"round": 1, "task": "brightening", "tool": "fastllve",
             "status": "error", "error_type": "OutOfMemoryError",
             "error": "torch.cuda.OutOfMemoryError: CUDA out of memory."},
            {"round": 1, "task": "brightening", "tool": "mirnet", "status": "scored"},
        ]}])
    # The re-run succeeds, but through a different tool: not evidence of a fix.
    after = [{"id": "c1", "variant": "reflection", "status": "complete", "trials": [
        {"round": 1, "task": "brightening", "tool": "mirnet", "status": "accepted"}]}]
    report = audit_p2.original_failure_resolution(baseline, after, ["c1"])
    case = report["cases"][0]
    assert case["status_resolved"] is True
    assert case["resolved_tools"] == []           # fastllve never ran here
    assert case["untested_tools"] == ["fastllve"]
    assert case["new_failing_tools"] == []


def test_failure_resolution_credits_a_tool_that_now_runs_clean(tmp_path):
    baseline = tmp_path / "before"
    write_results(baseline / "results.jsonl", [{
        "id": "c1", "variant": "reflection", "status": "incomplete",
        "trials": [{"round": 1, "task": "brightening", "tool": "fastllve",
                    "status": "error", "error_type": "OutOfMemoryError",
                    "error": "CUDA out of memory. Process 203019 has 33.03 GiB"}]}])
    after = [{"id": "c1", "variant": "reflection", "status": "complete", "trials": [
        {"round": 1, "task": "brightening", "tool": "fastllve", "status": "accepted"}]}]
    case = audit_p2.original_failure_resolution(baseline, after, ["c1"])["cases"][0]
    assert case["resolved_tools"] == ["fastllve"]
    assert case["untested_tools"] == []
    assert case["rerun_failing_tools"] == []


def test_failure_resolution_reports_a_new_failure_honestly(tmp_path):
    baseline = tmp_path / "before"
    write_results(baseline / "results.jsonl", [{"id": "c1", "status": "complete", "trials": []}])
    after = [{"id": "c1", "status": "incomplete", "trials": [
        {"tool": "rvrt_deblur", "status": "error", "error_type": "RuntimeError",
         "error": "boom"}]}]
    case = audit_p2.original_failure_resolution(baseline, after, ["c1"])["cases"][0]
    assert case["new_failing_tools"] == ["rvrt_deblur"]
    assert case["status_resolved"] is False


def test_case_absent_from_the_baseline_is_not_compared(tmp_path):
    baseline = tmp_path / "before"
    write_results(baseline / "results.jsonl", [])
    case = audit_p2.original_failure_resolution(
        baseline, [{"id": "c9", "status": "complete", "trials": []}], ["c9"])["cases"][0]
    assert case == {"id": "c9", "compared": False,
                    "reason": "missing baseline or re-run record"}


def test_cleanup_evidence_counts_only_trials_that_actually_spawned():
    records = [{"id": "c1", "variant": "reflection", "trials": [
        {"tool": "fastllve", "status": "accepted",
         "worker_cleanup": {"tool": "fastllve", "pgid": 10, "process_group_leftovers": [],
                            "gpu_release_confirmed": True, "gpu_release_reason": "released",
                            "gpu_release_pids": []}},
        {"tool": "fastllve", "status": "error",
         "worker_cleanup": {"tool": "fastllve", "pgid": 11, "process_group_leftovers": [12],
                            "gpu_release_confirmed": False, "gpu_release_reason": "timeout",
                            "gpu_release_pids": [11]}},
        {"tool": "mirnet", "status": "cached_failure"},   # never spawned
    ]}]
    evidence = audit_p2.worker_cleanup_evidence(records)
    assert evidence["trials_with_cleanup_record"] == 2
    assert evidence["trials_without_cleanup_record"] == 1
    assert evidence["gpu_release_confirmed"] == 1
    assert evidence["process_group_leftovers"] == [{"id": "c1", "tool": "fastllve", "pids": [12]}]
    assert evidence["gpu_release_unconfirmed"][0]["reason"] == "timeout"


def test_dstnet_evidence_reads_extents_and_fps_from_the_run(tmp_path):
    run = tmp_path / "run"
    work = run / "reflection" / "c1" / "c1"
    (work / "result_frames").mkdir(parents=True)
    (work / "result_frames" / "metadata.json").write_text(
        json.dumps({"fps": 24.0, "frame_count": 64, "shape": [72, 128, 3]}))
    (work / "summary.json").write_text(json.dumps({"input_fps": 24.0, "fps": 24.0}))
    clip = tmp_path / "clip"
    clip.mkdir()
    import numpy as np
    from PIL import Image
    Image.fromarray(np.zeros((72, 128, 3), np.uint8)).save(clip / "000000.png")
    records = [{"id": "c1", "variant": "reflection", "trials": [
        {"tool": "dstnet_gopro", "status": "accepted", "input_fps": 24.0, "output_fps": 24.0}]}]
    evidence = audit_p2.dstnet_evidence(run, records, {"c1": {"input": str(clip)}})
    case = evidence["cases"][0]
    assert case["input_extent_wh"] == [128, 72]
    assert case["final_output_extent_wh"] == [128, 72]   # crop back to the input
    assert case["final_output_fps"] == 24.0
    assert case["trials"][0]["status"] == "accepted"


def test_dstnet_evidence_ignores_cases_that_never_used_it(tmp_path):
    records = [{"id": "c1", "variant": "reflection", "trials": [{"tool": "vrt_deblur"}]}]
    assert audit_p2.dstnet_evidence(tmp_path, records, {})["cases"] == []
