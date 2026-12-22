"""Offline GT oracle: what it may and may not claim.

The oracle answers a question the online loop cannot ("did the picture actually
get better, against GT?"). These tests pin the three ways it could lie:

* a change smaller than the tie band counted as an improvement;
* a per-tool effect inferred from a per-pipeline measurement;
* a finding attributed to the accepted path when a *rejected* candidate was
  what the final frames came from.
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _oracle():
    spec = importlib.util.spec_from_file_location("tool_oracle", ROOT / "scripts/eval/tool_oracle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ORACLE = _oracle()
THRESHOLDS = {"psnr": 0.05, "ssim": 0.0005, "lpips": 0.0005}


def _delta(psnr=0.0, ssim=0.0, lpips=0.0):
    return {"psnr": psnr, "ssim": ssim, "lpips": lpips}


@pytest.mark.parametrize("delta, expected", [
    (_delta(psnr=0.01, ssim=0.00001), "tie"),          # below every tie band
    (_delta(psnr=0.5), "improved"),
    (_delta(psnr=-0.5), "regressed"),
    (_delta(lpips=-0.01), "improved"),                  # lower LPIPS is better
    (_delta(psnr=0.5, lpips=0.5), "mixed"),
])
def test_verdict_uses_an_explicit_tie_band(delta, expected):
    assert ORACLE._verdict(delta, THRESHOLDS) == expected


def test_a_sub_threshold_change_is_never_reported_as_an_improvement():
    """Without a band, round-off becomes a "GT improved but was rejected" row."""
    assert ORACLE._verdict(_delta(psnr=0.0003), THRESHOLDS) == "tie"


def test_a_rejected_coordination_attempt_does_not_count_as_an_accepted_output():
    trial = {"status": "accepted", "marginal_verdict": "regressed"}
    assert ORACLE._trial_finding(trial) == "accepted_but_marginal_regressed"
    assert ORACLE._trial_finding({**trial, "coordination_committed": False}) is None


def _row(**overrides):
    row = {"id": "c", "operations": ["rain"], "gt_verdict": "improved",
           "pipeline_status": "complete", "pending_tasks": [], "completed_tasks": [],
           "actions": ["accepted"], "gt_delta": _delta(psnr=1.0)}
    row.update(overrides)
    return row


def test_an_improvement_with_a_pending_task_is_called_not_accepted():
    row = _row(pipeline_status="incomplete", pending_tasks=["deraining"])
    assert ORACLE._case_finding(row) == "improved_but_not_accepted"


def test_a_case_with_some_accepted_and_some_pending_gets_no_finding():
    """Neither "the gate took it" nor "the gate refused it" describes the outcome."""
    row = _row(gt_verdict="regressed", pending_tasks=["deraining"],
               completed_tasks=["brightening"], gt_delta=_delta(psnr=-2.0))
    assert ORACLE._case_finding(row) is None


def test_a_mixed_verdict_is_not_filed_under_regressed():
    row = _row(gt_verdict="mixed", gt_delta=_delta(psnr=3.0, lpips=0.05))
    assert ORACLE._case_finding(row) == "metric_conflict_after_acceptance"


def test_mechanism_separates_the_accepted_path_from_the_fallback():
    """An improvement carried by a rejected candidate is not evidence about the gate."""
    assert ORACLE._mechanism({"actions": ["accepted"]}) == "accepted"
    assert ORACLE._mechanism({"actions": ["recover_best"]}) == "rejected kept"
    assert ORACLE._mechanism({"actions": ["accepted", "recover_best"]}) == \
        "accepted + rejected kept"
    assert ORACLE._mechanism({"actions": []}) == "no round ran"


def test_findings_are_exclusive_so_the_breakdown_sums_to_the_table():
    summary = ORACLE._summarise([
        _row(id="a", actions=["recover_best"], gt_verdict="improved",
             pipeline_status="incomplete", pending_tasks=["deraining"]),
        _row(id="b", actions=["accepted", "recover_best"], gt_verdict="improved",
             pipeline_status="incomplete", pending_tasks=["deraining"]),
    ])
    findings = summary["findings"]["improved_but_not_accepted"]
    assert len(findings) == 2
    assert sum(summary["mechanisms"]["improved_but_not_accepted"].values()) == len(findings)


def test_attribution_keeps_cumulative_and_marginal_apart():
    """10 -> (round input 20) -> 18: +8 overall, but -2 for this round."""
    after = _delta(psnr=18.0, ssim=0.80, lpips=0.30)
    original = _delta(psnr=10.0, ssim=0.60, lpips=0.50)
    snapshot = _delta(psnr=20.0, ssim=0.75, lpips=0.35)
    cumulative, marginal, status = ORACLE._attribution(after, original, snapshot)
    assert cumulative["psnr"] == pytest.approx(8.0)
    assert marginal["psnr"] == pytest.approx(-2.0)
    assert status is None


def test_a_missing_round_snapshot_leaves_marginal_unavailable():
    cumulative, marginal, status = ORACLE._attribution(
        _delta(psnr=18.0), _delta(psnr=10.0), None,
        snapshot_reason="round_snapshot_hash_mismatch")
    assert cumulative["psnr"] == pytest.approx(8.0)
    assert marginal is None
    assert status == "round_snapshot_hash_mismatch"


def test_round_snapshot_is_verified_before_it_is_scored(tmp_path):
    import numpy as np

    pipeline = tmp_path / "run/work/c/pipeline/run"
    pipeline.mkdir(parents=True)
    (pipeline / "summary.json").write_text("{}")
    np.savez_compressed(pipeline / "round_1_before.npz",
                        frames=np.zeros((2, 4, 4, 3), np.uint8))
    record = {"path": "round_1_before.npz", "sha256": "0" * 64}
    path, reason = ORACLE._round_before(tmp_path / "run", "c", {"round_before": record})
    assert path is None and reason == "round_snapshot_hash_mismatch"
    record["sha256"] = ORACLE.hashlib.sha256(
        (pipeline / record["path"]).read_bytes()).hexdigest()
    path, reason = ORACLE._round_before(tmp_path / "run", "c", {"round_before": record})
    assert path == pipeline / "round_1_before.npz" and reason is None


def test_a_run_without_snapshot_records_says_so(tmp_path):
    assert ORACLE._round_before(tmp_path, "c", {}) == (None, "round_snapshot_not_recorded")


def test_two_rounds_attribute_each_trial_to_its_own_snapshot(tmp_path, monkeypatch):
    """10 -> (round 1 input 4.0) -> 8.0, (round 2 input 6.0) -> 7.0.

    Cumulative says the run improved; marginal says round 1 helped and round 2
    did not. Reading both is the point: one number cannot say it.
    """
    import numpy as np

    from baseline.media import write_frames

    run, dataset = tmp_path / "run", tmp_path / "ds"
    pipeline = run / "work/c1/pipeline/clip"
    (pipeline / "candidates").mkdir(parents=True)
    write_frames(dataset / "cases/c1/gt",
                 [np.full((4, 4, 3), 100, np.uint8) for _ in range(2)], 24)
    write_frames(dataset / "cases/c1/input",
                 [np.full((4, 4, 3), 50, np.uint8) for _ in range(2)], 24)
    (dataset / "manifest.jsonl").write_text(json.dumps({
        "case_id": "c1", "operations": ["noise"],
        "degraded_path": "cases/c1/input", "gt_path": "cases/c1/gt"}) + "\n")
    output = tmp_path / "out"
    write_frames(output, [np.full((4, 4, 3), 100, np.uint8) for _ in range(2)], 24)

    def blob(name, value):
        path = pipeline / name
        np.savez_compressed(path, frames=np.full((2, 4, 4, 3), value, np.uint8))
        return {"path": str(path.relative_to(pipeline)),
                "sha256": ORACLE.hashlib.sha256(path.read_bytes()).hexdigest(),
                "frame_count": 2, "shape": [4, 4, 3]}

    round_1, round_2 = blob("round_1_before.npz", 40), blob("round_2_before.npz", 60)
    candidate_1 = blob("candidates/round_1_denoising_a.npz", 80)
    candidate_2 = blob("candidates/round_2_deblurring_b.npz", 70)
    (pipeline / "summary.json").write_text(json.dumps({
        "lossless_output": str(output), "completed_tasks": [], "pending_tasks": ["x"],
        "status": "incomplete",
        "state_transitions": [{"action": "rollback"}, {"action": "rollback"}],
        "trials": [
            {"tool": "a", "round": 1, "task": "denoising", "status": "rejected",
             "candidate_frames": candidate_1, "round_before": round_1},
            {"tool": "b", "round": 2, "task": "deblurring", "status": "rejected",
             "candidate_frames": candidate_2, "round_before": round_2},
        ]}))
    (run / "cases.jsonl").write_text(json.dumps({
        "id": "c1", "operations": ["noise"], "pipeline_status": "incomplete"}) + "\n")

    def fake_score(frames, gt_dir, *, device, seed):
        value = float(np.mean(frames))
        return {"psnr": value / 10.0, "ssim": 0.9, "lpips": 0.1}

    monkeypatch.setattr(ORACLE, "_score_frames", fake_score)
    report = ORACLE.oracle(run, dataset, rescore=True, thresholds=THRESHOLDS)
    trials = {trial["tool"]: trial for trial in report["cases"][0]["trials"]}
    assert trials["a"]["cumulative_delta"]["psnr"] == pytest.approx(3.0)
    assert trials["a"]["marginal_delta"]["psnr"] == pytest.approx(4.0)
    assert trials["b"]["marginal_delta"]["psnr"] == pytest.approx(1.0)
    assert report["summary"]["trial_marginal_scored"] == 2


@pytest.mark.parametrize("legacy_paths", [False, True])
def test_window_artifacts_are_scored_against_matching_core_frames(tmp_path, monkeypatch, legacy_paths):
    import numpy as np

    from baseline.config import load_config
    from baseline.media import write_frames
    from baseline.orchestrator.factory import build_loop

    def frames(values):
        return [np.full((16, 24, 3), value, np.uint8) for value in values]

    run, dataset = tmp_path / "run", tmp_path / "dataset"
    source = dataset / "input"
    write_frames(source, frames([10, 20, 30, 40]), 24)
    write_frames(dataset / "gt", frames([100, 110, 120, 130]), 24)
    (dataset / "manifest.jsonl").write_text(json.dumps({
        "case_id": "c", "degraded_path": "input", "gt_path": "gt"}) + "\n")
    cfg = load_config(ROOT / "configs/baseline_p0.yaml")
    cfg["orchestrator"] = {"type": "local_restoration", "planning_scope": "local",
                           "window_frames": 2, "halo_frames": 1}
    cfg["agents"]["identifier"].update(type="stub", stub_degradations=[["noise", "medium"]])
    cfg["agents"]["router"].update(type="offline", execution_mode="reflection",
                                   with_rollback=True, with_reschedule=False, with_retrieval=False)
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    cfg["inference"].update(save_lossless=True, save_intermediates=True)

    class Assessor:
        def assess(self, frames, focus):
            return {"raw_score": 40.0, "severity": "medium"}

        def close(self):
            pass

    class Tool:
        tool_name = "test_tool"

        def run(self, window):
            values = [int(frame[0, 0, 0]) for frame in window]
            return frames([11, 22, 230] if values[0] == 10 else [220, 33, 44])

    loop = build_loop(cfg, assessor=Assessor(), toolbox={"denoising": [Tool()]})
    try:
        output = loop.run(source, run / "work/c/pipeline")
    finally:
        loop.close()
    if legacy_paths:
        summary_path = output.parent / "summary.json"
        summary = json.loads(summary_path.read_text())
        for trial in summary["trials"]:
            for key in ("candidate_frames", "round_before"):
                artifact = trial[key]
                artifact["path"] = str(Path(artifact["path"]).relative_to(f"window_{trial['window']:04d}"))
        summary_path.write_text(json.dumps(summary))
    (run / "cases.jsonl").write_text(json.dumps({
        "id": "c", "input_metrics": {"metrics": {"psnr": -999.0}},
        "output_metrics": {"metrics": {"psnr": -999.0}}}) + "\n")

    def score(candidate, reference, **kwargs):
        return {"psnr": -float(np.abs(np.asarray(candidate, dtype=float) - reference).mean()),
                "ssim": None, "lpips": None}

    monkeypatch.setattr(ORACLE, "_score_frames", score)
    result = ORACLE.oracle(run, dataset)
    assert result["summary"]["trial_marginal_scored"] == 2
    first, second = result["cases"][0]["trials"]
    assert [first["core_range"], second["core_range"]] == [[0, 2], [2, 4]]
    for trial, expected in ((first, 1.5), (second, 3.5)):
        assert trial["cumulative_delta"]["psnr"] == pytest.approx(expected)
        assert trial["marginal_delta"]["psnr"] == pytest.approx(expected)


def test_a_candidate_path_outside_the_run_directory_is_refused(tmp_path):
    """Evidence must come from this run; a path can escape through ".." or an absolute record."""
    import numpy as np

    run = tmp_path / "run"
    pipeline = run / "work/c/pipeline/clip"
    pipeline.mkdir(parents=True)
    (pipeline / "summary.json").write_text("{}")
    outside = tmp_path / "elsewhere.npz"
    np.savez_compressed(outside, frames=np.zeros((1, 4, 4, 3), np.uint8))
    record = {"path": str(outside),
              "sha256": ORACLE.hashlib.sha256(outside.read_bytes()).hexdigest(),
              "frame_count": 1, "shape": [4, 4, 3]}
    path, reason = ORACLE._candidate_frames(run, "c", {"candidate_frames": record})
    assert path is None and reason == "candidate_frames_outside_run_dir"


def test_a_persisted_candidate_is_validated_against_its_record():
    import numpy as np

    good = [np.zeros((4, 4, 3), np.uint8) for _ in range(2)]
    assert ORACLE._payload_problem(good, {"frame_count": 2, "shape": [4, 4, 3]}) is None
    assert ORACLE._payload_problem([], {}) == "candidate_frames_empty"
    wrong_dtype = [frame.astype(np.float64) for frame in good]
    assert ORACLE._payload_problem(wrong_dtype, {}) == "candidate_frames_corrupt"
    assert ORACLE._payload_problem(good, {"frame_count": 999}) == \
        "candidate_frames_unaligned"


def test_candidate_unavailability_has_distinct_reasons(tmp_path):
    run = tmp_path / "run"
    pipeline = run / "work/c/pipeline/clip"
    pipeline.mkdir(parents=True)
    (pipeline / "summary.json").write_text("{}")
    path, reason = ORACLE._candidate_frames(run, "c", {})
    assert reason == "candidate_frames_not_recorded"
    path, reason = ORACLE._candidate_frames(
        run, "c", {"candidate_frames": {"path": "candidates/x.npz"}})
    assert reason == "candidate_frames_missing"
    (pipeline / "candidates").mkdir()
    (pipeline / "candidates/x.npz").write_bytes(b"not an npz")
    path, reason = ORACLE._candidate_frames(
        run, "c", {"candidate_frames": {"path": "candidates/x.npz"}})
    assert reason == "candidate_frames_hash_missing"


def test_trial_availability_has_a_denominator_and_marginal_findings():
    row = _row(trials=[
        {"tool": "a", "status": "accepted", "gt_delta": _delta(psnr=1.0),
         "marginal_delta": _delta(psnr=-0.5), "marginal_verdict": "regressed"},
        {"tool": "b", "status": "rejected", "gt_delta": None,
         "gt_verdict": "candidate_frames_missing"},
        {"status": "no_candidates"},
    ])
    summary = ORACLE._summarise([row])
    assert summary["trial_gt_expected"] == 2
    assert summary["trial_gt_scored"] == 1
    assert summary["trial_gt_available"] is False
    assert summary["candidate_unavailable"] == {"candidate_frames_missing": 1}
    assert summary["trial_findings"] == {"accepted_but_marginal_regressed": 1}


def test_per_trial_gt_is_reported_unavailable_not_estimated():
    """The loop keeps no per-tool frames; a number here would be a fabrication."""
    summary = ORACLE._summarise([_row()])
    assert summary["trial_gt_available"] is False
    assert summary["trial_gt_scored"] == 0
    assert "not an upper bound" in summary["scope_note"]


def test_runs_without_a_cases_file_are_rejected_cleanly(tmp_path):
    """A missing run must fail before any model import, not midway through."""
    with pytest.raises(FileNotFoundError):
        ORACLE.oracle(tmp_path / "nope", ROOT / "data/benchmark/gt-composite-v1")


def test_stored_metrics_are_reused_unless_rescoring_is_requested():
    """Scoring is deterministic; re-running it per case buys nothing.

    The stored value is read when both sides exist, and ``--rescore`` exists for
    a run whose provenance is in doubt -- not as the default path.
    """
    case = {"input_metrics": {"metrics": {"psnr": 18.0, "ssim": 0.5, "lpips": 0.6}},
            "output_metrics": {"metrics": {"psnr": 21.0, "ssim": 0.7, "lpips": 0.4}}}
    assert ORACLE._stored_metrics(case) == ({"psnr": 18.0, "ssim": 0.5, "lpips": 0.6},
                                            {"psnr": 21.0, "ssim": 0.7, "lpips": 0.4})
    assert ORACLE._stored_metrics({"input_metrics": None, "output_metrics": None}) is None


def test_manifest_paths_are_resolved_against_the_dataset_root(tmp_path):
    """The manifest stores relative paths so the dataset stays movable."""
    dataset = tmp_path / "ds"
    (dataset / "cases/a/input").mkdir(parents=True)
    (dataset / "cases/a/gt").mkdir()
    (dataset / "manifest.jsonl").write_text(json.dumps(
        {"case_id": "a", "degraded_path": "cases/a/input", "gt_path": "cases/a/gt"}) + "\n")
    rows = ORACLE._load_manifest(dataset)
    assert Path(rows["a"]["degraded_path"]) == dataset / "cases/a/input"
    assert Path(rows["a"]["gt_path"]).is_dir()


def test_reflection_manifest_aliases_keep_validation_provenance(tmp_path):
    sample = {"id": "source-val", "input": "clips/in", "gt": "clips/gt",
              "split": "val", "source_id": "001"}
    (tmp_path / "manifest.jsonl").write_text(json.dumps(sample))
    row = ORACLE._load_manifest(tmp_path)["source-val"]
    assert row["degraded_path"] == str(tmp_path / "clips/in")
    assert row["gt_path"] == str(tmp_path / "clips/gt")
    assert (row["split"], row["source_id"]) == ("val", "001")
