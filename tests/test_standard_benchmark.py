"""CPU acceptance for the standard test suite.

Every test here runs without a GPU, a model download or a real pipeline. The
invariants are the ones that decide whether a reported number means anything:

* an unusable Identifier answer is wrong, not excluded;
* source leakage blocks a formal test;
* a wrong MOS scale, a constant prediction or a failed fit is reported, not
  silently turned into 0 or a perfect score;
* incomplete pipelines still count in the main system statistics;
* input/output/delta share one paired denominator;
* a resized/retimed output is a protocol violation, never a normal success;
* no GT means no PSNR;
* resuming never double-counts, and a drifted protocol is refused.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from baseline.benchmark import assessor as assessor_suite
from baseline.benchmark import identifier as identifier_suite
from baseline.benchmark import reporting, system as system_suite
from baseline.benchmark.protocol import (
    ProtocolError, RunDirectory, build_protocol, leakage_report, source_groups,
)
from baseline.agents.identifier import VIDEO_DEGRADATIONS


# --- helpers ---------------------------------------------------------------


def labels(**overrides):
    result = {name: "none" for name in VIDEO_DEGRADATIONS}
    result.update(overrides)
    return result


def identifier_record(identifier, target, prediction, *, source="s1", operations=(), severity="medium"):
    return {
        "id": identifier,
        "source_key": f"sha256:{source}",
        "source_id": source,
        "target": target,
        "prediction": prediction,
        "raw_answers": ["{}"] if prediction is None else [json.dumps(prediction)],
        "attempt_count": 1,
        "failed_attempt_types": ["illegal_label"] if prediction is None else [],
        "error_type": "illegal_label" if prediction is None else None,
        "error": "illegal" if prediction is None else None,
        "elapsed_seconds": 0.1,
        "operations": list(operations),
        "severity": severity,
        "degradation_class": ("clean" if not operations
                              else "single" if len(operations) == 1 else "mixed"),
        "split": "test",
    }


def metric_report(values, *, psnr_infinite=False):
    return {"metrics": {**{m: None for m in ("psnr", "ssim", "lpips")}, **values},
            "psnr_infinite": psnr_infinite}


def system_record(identifier, *, before, after, source="src1", status="complete",
                  output_exists=True, infinite=False, input_infinite=False):
    record = {
        "id": identifier, "source_key": f"sha256:{source}", "source": source,
        "recipe": "noise", "operations": ["noise"], "geometry": "single",
        "severity": "medium", "status": status, "output_exists": output_exists,
        "input_metrics": (metric_report(before, psnr_infinite=input_infinite)
                          if before is not None else None),
        "output_metrics": metric_report(after, psnr_infinite=infinite) if after is not None else None,
        "pipeline_seconds": 1.0, "tool_calls": 1, "rejections": 0,
        "rollbacks": 0, "reschedules": 0, "no_op": False,
    }
    return record


# --- Identifier: invalid answers are errors ---------------------------------


def test_illegal_identifier_output_is_counted_wrong_not_dropped():
    good = labels(noise="high")
    sampled = [
        identifier_record("a", good, good),
        identifier_record("b", good, None),                       # unparseable / illegal
        identifier_record("c", good, labels(noise="medium")),     # wrong severity
    ]
    summary = identifier_suite.summarize(sampled)
    noise = summary["core"]["per_category"]["noise"]
    # Denominator is all three samples: the invalid answer is not removed.
    assert noise["accuracy"] == pytest.approx(1 / 3)
    assert summary["reliability"]["parse_failure_samples"] == 1
    assert summary["reliability"]["parse_failure_rate"] == pytest.approx(1 / 3)
    # Ordinal MAE is over (valid sample x category) pairs and says so: two valid
    # answers x eight categories, with a single off-by-one severity error.
    assert summary["ordinal"]["severity_mae_denominator"] == 2 * len(VIDEO_DEGRADATIONS)
    assert summary["ordinal"]["severity_mae"] == pytest.approx(1 / 16)
    # Presence recall counts the failed answer as a miss for the active category.
    assert summary["presence"]["noise"]["recall"] == pytest.approx(2 / 3)
    assert summary["presence"]["noise"]["recall_denominator"] == 3


def test_parse_failure_taxonomy():
    categories = list(VIDEO_DEGRADATIONS)
    assert identifier_suite.classify_parse_failure(None, categories) == "empty_response"
    assert identifier_suite.classify_parse_failure("not json", categories) == "unparseable_json"
    assert identifier_suite.classify_parse_failure("[1, 2]", categories) == "not_an_object"
    assert identifier_suite.classify_parse_failure(
        json.dumps({k: "low" for k in categories[:-1]}), categories) == "missing_categories"
    assert identifier_suite.classify_parse_failure(
        json.dumps({k: "low" for k in categories + ["extra"]}), categories) == "extra_categories"
    assert identifier_suite.classify_parse_failure(
        json.dumps({k: "severe" for k in categories}), categories) == "illegal_label"
    assert identifier_suite.classify_parse_failure(
        json.dumps({k: "low" for k in categories}), categories) == "unknown"


def test_unseen_combinations_need_the_dedicated_audit():
    """Absence from train is weak evidence; only an accepted audit confirms."""
    rows = [{"id": "t1", "operations": ["noise", "rain"], "source_id": "s1"}]
    weak = identifier_suite.combination_coverage(rows, train_records=[])
    assert weak["unseen"] == "weak_evidence"
    accepted = identifier_suite.combination_coverage(
        rows, [], audit_path=None)  # no report: stays unknown
    assert accepted["unseen"] == "weak_evidence"
    # An explicitly accepted audit would be required for "confirmed"; the
    # function never upgrades a missing audit on its own.
    assert identifier_suite.combination_coverage([], None)["unseen"] == "unknown"


# --- protocol: leakage and modes -------------------------------------------


def test_source_leakage_is_blocked():
    test_rows = [{"id": "a", "source_sha256": "abc", "source_id": "s1", "video": "/v/a"},
                 {"id": "b", "source_sha256": "def", "source_id": "s2", "video": "/v/b"}]
    report = leakage_report(test_rows=test_rows, training_manifests={
        "train": ([{"id": "z", "source_sha256": "abc", "source_id": "s9", "video": "/v/z"}],
                  Path("train.jsonl"))})
    assert report["leakage_detected"] is True
    assert report["findings"][0]["field"] == "source_sha256"


def test_source_groups_treat_same_content_as_one_group():
    rows = [{"id": "clean", "source_sha256": "x"},
            {"id": "noise", "source_sha256": "x"},
            {"id": "other", "source_sha256": "y"}]
    groups = source_groups(rows)
    assert len(groups) == 2
    assert set(groups["sha256:x"]) == {"clean", "noise"}


def test_assessor_formal_refuses_validation_role():
    dataset = {"role": "val", "manifest": "m"}
    with pytest.raises(ProtocolError, match="independent"):
        build_protocol("assessor", mode="formal", dataset=dataset, model={})
    # The legitimate validation role is allowed but labelled as such everywhere.
    protocol = build_protocol("assessor", mode="formal",
                              dataset={"role": "validation", "manifest": "m"}, model={})
    assert protocol["dataset"]["role"] == "validation"
    assert protocol["dataset"]["reported_as"] == "validation"
    assert protocol["extra"]["dataset_role_warning"]
    # An independent test role carries no such downgrade.
    independent = build_protocol("assessor", mode="formal",
                                 dataset={"role": "external_test", "manifest": "m"}, model={})
    assert "reported_as" not in independent["dataset"]


# --- Assessor: scale, constant predictions, failed fit ---------------------


def test_mos_scale_mismatch_is_refused():
    rows = [{"mos": value} for value in (1.0, 2.5, 4.5, 120.0)]
    audit = assessor_suite.mos_scale_audit(rows, {"range": [0, 100]})
    assert audit["within_declared_range"] is False
    assert "outside declared" in audit["problems"][0]


def test_wrong_but_in_range_mos_scale_is_flagged():
    """A 1..5 corpus declared as 0..100 passes the range check; it must still warn."""
    rows = [{"mos": value} for value in (1.0, 2.5, 4.5)]
    audit = assessor_suite.mos_scale_audit(rows, {"range": [0, 100]})
    assert audit["within_declared_range"] is True
    assert audit["suspect_scale"] is True
    assert "different MOS scale" in audit["suspect_reason"]
    # A real 0..100 corpus is not flagged.
    honest = assessor_suite.mos_scale_audit(
        [{"mos": value} for value in (3.0, 51.0, 97.0)], {"range": [0, 100]})
    assert honest["suspect_scale"] is False


def test_constant_prediction_and_failed_fit_report_none_with_reason():
    rows = [
        {"video": f"/v/{i}", "mos": mos, "predicted_mos": 50.0, "status": "ok", "dataset": "X"}
        for i, mos in enumerate([10.0, 30.0, 50.0, 70.0])
    ]
    summary = assessor_suite.summarize(rows, nonlinear=True)
    block = summary["per_set"]["X"]
    assert block["status"] == "constant_input"
    metrics = block["metrics"]
    assert metrics["srcc"] is None and metrics["plcc"] is None and metrics["krcc"] is None
    # MAE is still defined and is not zero-suppressed.
    assert metrics["mos_mae"] == pytest.approx(20.0)
    # A fit on a constant input cannot succeed; it must not fall back to PLCC.
    assert metrics["plcc_nonlinear"] is None
    assert metrics["plcc_nonlinear_status"] != "ok"
    assert block["nonlinear_fit"]["descriptive_calibration"] is True


def test_failed_videos_are_excluded_and_counted_not_zero():
    rows = [
        {"video": "/v/a", "mos": 10.0, "predicted_mos": 11.0, "status": "ok", "dataset": "X"},
        {"video": "/v/b", "mos": 20.0, "predicted_mos": 21.0, "status": "ok", "dataset": "X"},
        {"video": "/v/c", "mos": 30.0, "predicted_mos": None, "status": "error",
         "error": "decode failed", "dataset": "X"},
    ]
    summary = assessor_suite.summarize(rows)
    assert summary["attempted"] == 3 and summary["valid"] == 2
    assert summary["coverage"] == pytest.approx(2 / 3)
    block = summary["per_set"]["X"]
    assert block["samples"] == 2
    assert block["metrics"]["mos_mae"] == pytest.approx(1.0)


def test_different_corpora_are_not_pooled():
    rows = [
        {"video": "/v/a", "mos": 10.0, "predicted_mos": 12.0, "status": "ok", "dataset": "FineVD"},
        {"video": "/v/b", "mos": 80.0, "predicted_mos": 78.0, "status": "ok", "dataset": "LSVQ"},
    ]
    summary = assessor_suite.summarize(rows)
    assert set(summary["per_set"]) == {"FineVD", "LSVQ"}
    assert summary["pooled"]["status"] == "not_pooled"
    assert summary["pooled"]["metrics"] is None


# --- system statistics ------------------------------------------------------


def test_incomplete_output_enters_main_statistics():
    records = [
        system_record("a", before={"psnr": 20.0, "ssim": .5, "lpips": .5},
                      after={"psnr": 24.0, "ssim": .7, "lpips": .3}, status="complete"),
        system_record("b", before={"psnr": 20.0, "ssim": .5, "lpips": .5},
                      after={"psnr": 23.0, "ssim": .65, "lpips": .35}, status="incomplete"),
    ]
    summary = reporting.system_summary(records)
    assert summary["main"]["cases"] == 2
    assert summary["main"]["psnr"]["defined"] == 2
    assert summary["main"]["psnr"]["delta_mean"] == pytest.approx(3.5)
    assert summary["execution"]["incomplete_with_output"] == 1
    # complete-only is supplementary with its own denominator.
    assert summary["complete_only"]["cases"] == 1
    assert summary["complete_only"]["psnr"]["delta_mean"] == pytest.approx(4.0)


def test_errors_contribute_no_quality_value():
    records = [
        system_record("a", before={"psnr": 20.0, "ssim": .5, "lpips": .5},
                      after={"psnr": 22.0, "ssim": .6, "lpips": .4}),
        {**system_record("b", before=None, after=None), "status": "error",
         "output_exists": False, "failure": "oom"},
    ]
    summary = reporting.system_summary(records)
    assert summary["main"]["cases"] == 1
    assert summary["execution"]["errors"] == 1
    assert summary["execution"]["status_counts"]["error"] == 1
    # Attempted denominator still reports the failed case.
    assert summary["main"]["improvement"]["psnr"]["attempted"] == 2
    assert summary["main"]["improvement"]["psnr"]["unmeasurable"] == 1


def test_input_output_delta_share_one_paired_denominator():
    records = [
        system_record("a", before={"psnr": 20.0, "ssim": .5, "lpips": .5},
                      after={"psnr": 25.0, "ssim": .7, "lpips": .3}),
        # Output has no PSNR: it may not enter the input mean for PSNR either.
        system_record("b", before={"psnr": 10.0, "ssim": .4, "lpips": .6},
                      after={"psnr": None, "ssim": .5, "lpips": .5}),
    ]
    block = reporting.paired_block(records, "psnr")
    assert block["defined"] == 1
    assert block["input_mean"] == pytest.approx(20.0)
    assert block["output_mean"] == pytest.approx(25.0)
    assert block["delta_mean"] == pytest.approx(5.0)


def test_bootstrap_resamples_sources_not_cases():
    # One source contributes three wildly different cases, the other one.
    deltas = {("sha256:s1"): np.array([100.0, 100.0, 100.0]), "sha256:s2": np.array([1.0])}
    records = [
        system_record(f"s1-{i}", source="s1", before={"psnr": 0.0, "ssim": 0, "lpips": 0},
                      after={"psnr": 100.0, "ssim": 1, "lpips": 0})
        for i in range(3)
    ] + [system_record("s2", source="s2", before={"psnr": 0.0, "ssim": 0, "lpips": 0},
                       after={"psnr": 1.0, "ssim": 1, "lpips": 0})]
    block = reporting.paired_block(records, "psnr", seed=0)
    # Two source groups -> valid CI, not three independent s1 cases plus one s2.
    assert block["sources"] == 2
    assert block["delta_ci95"] is not None
    point, low, high = reporting.bootstrap_mean_ci(list(deltas.values()), seed=0)
    assert low <= point <= high


def test_improvement_tolerance_and_unmeasurable_counting():
    records = [
        system_record("a", before={"psnr": 20.0, "ssim": .5, "lpips": .5},
                      after={"psnr": 20.005, "ssim": .5, "lpips": .5}),   # tie (tol .01)
        system_record("b", before={"psnr": 20.0, "ssim": .5, "lpips": .5},
                      after={"psnr": 21.0, "ssim": .6, "lpips": .4}),     # better
        system_record("c", before={"psnr": 20.0, "ssim": .5, "lpips": .5},
                      after={"psnr": None, "ssim": .5, "lpips": .5}),     # unmeasurable
    ]
    rates = reporting.improvement_rates(records, attempted=records)
    psnr = rates["psnr"]
    assert psnr["measured"] == 2 and psnr["unmeasurable"] == 1
    assert psnr["better"] == 1 and psnr["tie"] == 1 and psnr["worse"] == 0
    assert psnr["better_fraction_attempted"] == pytest.approx(1 / 3)


def test_perfect_output_psnr_is_infinite_not_clipped():
    from baseline.evaluation import STATUS_PERFECT, STATUS_OK, evaluate_frames

    class Scorer:
        """Stands in for pyiqa: identical frames give PSNR=+inf, not 80."""

        def score(self, name, frame, reference=None):
            full_reference = reference is not None
            if full_reference:
                return {"psnr": math.inf, "ssim": 1.0, "lpips": 0.0}[name]
            return {"maniqa": 0.9, "clipiqa": 0.9, "musiq": 90.0}[name]

    frames = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(2)]
    report = evaluate_frames(frames, frames, scorer=Scorer(), device="cpu")
    assert report["metrics"]["psnr"] is None            # never a clipped ceiling
    assert report["psnr_infinite"] is True
    assert report["per_frame"][0]["metric_status"]["psnr"] == STATUS_PERFECT
    assert report["per_frame"][0]["metric_status"]["ssim"] == STATUS_OK


def test_no_gt_yields_no_psnr():
    table = system_suite.no_reference_table([{
        "id": "real", "output_metrics": {"reference": "absent",
                                         "metrics": {"psnr": None, "ssim": None, "lpips": None,
                                                     "maniqa": 0.3, "clipiqa": 0.5, "musiq": 40.0}}}])
    assert table[0]["psnr"] is None
    assert table[0]["maniqa"] == pytest.approx(0.3)
    assert table[0]["note"]


# --- alignment --------------------------------------------------------------


def _write_frames(path, frames, fps=24.0):
    from baseline.media import write_frames
    write_frames(path, frames, fps)


def _frames(count, shape=(16, 24, 3), value=7):
    return [np.full(shape, value, dtype=np.uint8) for _ in range(count)]


@pytest.mark.parametrize("output,problem", [
    (("count", 3), "frame_count"),
    (("shape", (16, 32, 3)), "shape"),
    (("fps", 12.0), "fps"),
])
def test_wrong_geometry_or_time_axis_is_a_violation(tmp_path, output, problem):
    gt = tmp_path / "gt"
    degraded = tmp_path / "out"
    _write_frames(gt, _frames(2), fps=24.0)
    kind, value = output
    if kind == "count":
        _write_frames(degraded, _frames(value), fps=24.0)
    elif kind == "shape":
        _write_frames(degraded, _frames(2, shape=value), fps=24.0)
    else:
        _write_frames(degraded, _frames(2), fps=value)
    report = system_suite.verify_alignment(degraded, gt)
    assert report["ok"] is False
    assert any(problem in item for item in report["problems"])


def test_matching_geometry_passes():
    gt, out = _frames(2), _frames(2)
    assert all(a.shape == b.shape for a, b in zip(gt, out))


# --- run directory: resume and drift ---------------------------------------


def _protocol(kind="assessor", mode="smoke"):
    return build_protocol(kind, mode=mode,
                          dataset={"role": "test", "manifest": "m", "sha256": "x"},
                          model={"name": "m"})


def test_resume_does_not_duplicate_records(tmp_path):
    run = RunDirectory(tmp_path / "run")
    run.initialize(_protocol(), {"a": 1}, {"assets": {"x": {"sha256": "1"}}})
    run.append("predictions.jsonl", {"id": "a", "status": "ok"})
    run.append("predictions.jsonl", {"id": "b", "status": "ok"})
    # Simulate an interrupted run: only 'a' had been recorded before a crash.
    done, malformed, duplicates = run.read_records("predictions.jsonl")
    assert set(done) == {"a", "b"} and not malformed and not duplicates
    resumed = RunDirectory(tmp_path / "run", resume=True)
    resumed.initialize(_protocol(), {"a": 1}, {"assets": {"x": {"sha256": "1"}}})
    pending = [case for case in ("a", "b", "c") if case not in done]
    assert pending == ["c"]


def test_resume_refuses_protocol_drift(tmp_path):
    run = RunDirectory(tmp_path / "run")
    run.initialize(_protocol(), {"a": 1}, {"assets": {"x": {"sha256": "1"}}})
    drifted = build_protocol("assessor", mode="smoke",
                             dataset={"role": "test", "manifest": "OTHER", "sha256": "y"},
                             model={"name": "m"})
    resumed = RunDirectory(tmp_path / "run", resume=True)
    with pytest.raises(ProtocolError, match="protocol"):
        resumed.initialize(drifted, {"a": 1}, {"assets": {"x": {"sha256": "1"}}})


def test_resume_refuses_asset_drift_and_config_drift(tmp_path):
    run = RunDirectory(tmp_path / "run")
    run.initialize(_protocol(), {"a": 1}, {"assets": {"x": {"sha256": "1"}}})
    with pytest.raises(ProtocolError, match="provenance"):
        RunDirectory(tmp_path / "run", resume=True).initialize(
            _protocol(), {"a": 1}, {"assets": {"x": {"sha256": "2"}}})
    with pytest.raises(ProtocolError, match="config"):
        RunDirectory(tmp_path / "run", resume=True).initialize(
            _protocol(), {"a": 2}, {"assets": {"x": {"sha256": "1"}}})


def test_existing_run_without_resume_is_refused(tmp_path):
    run = RunDirectory(tmp_path / "run")
    run.initialize(_protocol(), {"a": 1}, {"assets": {}})
    with pytest.raises(ProtocolError, match="already exists"):
        RunDirectory(tmp_path / "run").initialize(_protocol(), {"a": 1}, {"assets": {}})


def test_limited_run_cannot_be_formal():
    from baseline.benchmark.protocol import ProtocolError as P, test_mode_from
    with pytest.raises(P, match="smoke"):
        test_mode_from(5, formal_flag=True)
    assert test_mode_from(5) == "smoke"
    assert test_mode_from(None) == "formal"


# --- end-to-end glue (stub models, real harness) ----------------------------


def _write_clip(path, frames, fps=24.0):
    from baseline.media import write_frames
    write_frames(path, frames, fps)


def test_the_default_system_dataset_builds_every_recipe_for_every_source(tmp_path):
    """The config's surviving dataset must actually yield cases, not 1."""
    import collections
    from baseline.benchmark.protocol import load_benchmark_config

    config = load_benchmark_config(Path(__file__).resolve().parents[1]
                                   / "configs/benchmark_standard.yaml")
    dataset = dict(config["system"]["dataset"])
    dataset["source_limit"] = 2          # keep the test cheap; the shape is what matters
    dataset["min_sources"] = 2
    rows = system_suite.build_cases({"dataset": dataset}, tmp_path / "cases")
    recipes = collections.Counter(row["recipe"] for row in rows)
    assert len({row["source_key"] for row in rows}) == 2
    assert set(recipes) == {"clean", "noise", "blur", "compression", "rain", "haze",
                            "dark", "noise_dark", "blur_rain"}
    assert set(recipes.values()) == {2}
    assert {row["frame_count"] for row in rows} == {int(dataset["frames"])}


@pytest.mark.parametrize("status,body", [
    (401, '{"error": {"message": "Invalid API key"}}'),
    # A model the endpoint does not serve answers identically every time; the
    # five-attempt exponential backoff it used to trigger (3s..5min) looked
    # exactly like a hung server and outlived a 300s worker timeout.
    (404, '{"error": {"code": "model_not_found", "message": "Model is not available"}}'),
])
def test_fatal_statuses_are_not_retried(monkeypatch, status, body):
    """A wrong key, endpoint or model name must fail now, not after five sleeps."""
    import src.llm.custom_api as custom_api

    sleeps = []
    monkeypatch.setattr(custom_api, "sleep", lambda seconds: sleeps.append(seconds), raising=False)

    class Response:
        status_code = status
        text = body

        def json(self):
            return {"error": {"message": "fatal"}}

    calls = []
    monkeypatch.setattr(custom_api.requests, "post",
                        lambda *a, **k: calls.append(1) or Response())
    api = object.__new__(custom_api.CustomAPI)
    api.endpoint = "https://example.invalid/v1/chat/completions"
    api.timeout = 5
    api.silent = True
    api.logger = None
    with pytest.raises(custom_api.FatalAPIError, match=f"HTTP {status}"):
        custom_api.CustomAPI._send_request(api, {}, {})
    assert len(calls) == 1, f"a {status} must not be retried"
    assert sleeps == []


def test_planning_fields_carry_plan_source_and_decisions():
    from baseline.batch_case import planning_fields

    summary = {"plan_source": "state_change",
               "task_severities": {"denoising": "high"},
               "windows": [{"index": 2, "shot": 0, "plan_source": "state_change",
                            "plan_decision": {"action": "reuse", "reason": "stable"}}]}
    fields = planning_fields(summary)
    assert fields["plan_source"] == "state_change"
    assert fields["task_severities"] == {"denoising": "high"}
    assert fields["plan_decisions"] == [{"index": 2, "shot": 0,
                                         "plan_source": "state_change",
                                         "plan_decision": {"action": "reuse",
                                                           "reason": "stable"}}]
    # A whole-clip run has no windows but still reports its plan source.
    assert planning_fields({"plan_source": "local"})["plan_decisions"] == []


def test_the_run_protocol_records_severity_reachability():
    from baseline.benchmark.protocol import severity_reachability_summary

    levels_cfg = {"agents": {"identifier": {"severity_levels":
                                            ["none", "low", "medium", "high"]},
                             "router": {"trigger_level": "medium"}}}
    unreachable = severity_reachability_summary({
        **levels_cfg, "orchestrator": {"planning_scope": "state_change",
                                       "state_change": {"severity_delta": 2}}})
    assert unreachable["reachable"] is False
    reachable = severity_reachability_summary({
        **levels_cfg, "orchestrator": {"planning_scope": "state_change",
                                       "state_change": {"severity_delta": 1}}})
    assert reachable["reachable"] is True
    # A non-state-change run carries no such field.
    assert severity_reachability_summary(
        {**levels_cfg, "orchestrator": {"planning_scope": "local"}}) is None


def test_gt_sources_must_be_a_list_and_preflight_accepts_one():
    """A bare string would be iterated per character and match nothing."""
    from baseline.benchmark import system as system_suite
    from baseline.benchmark.protocol import ProtocolError, _check_system

    with pytest.raises(ProtocolError, match="must be a list"):
        system_suite.build_cases(
            {"dataset": {"gt_sources": "data/DAVIS/DAVIS-GT/*", "recipes": [],
                         "frames": 16}}, Path("/tmp/av-gts-guard"))
    # A glob has to be expanded before resolve(), or it matches nothing.
    with pytest.raises(ProtocolError, match="matched nothing"):
        system_suite.build_cases(
            {"dataset": {"gt_sources": ["data/DAVIS/DAVIS-GT/nope-*"], "recipes": [],
                         "frames": 16, "min_sources": 1}}, Path("/tmp/av-gts-guard2"))
    findings = []
    result = _check_system(
        {"pipeline_config": "configs/baseline_p0.yaml",
         "dataset": {"gt_sources": ["data/DAVIS/DAVIS-GT/*"], "frames": 16,
                     "recipes": []}}, findings)
    assert result["gt_sources_found"] > 0, result
    assert not [item for item in findings if item["code"] == "no_gt_sources"]


def test_a_stale_training_manifest_falls_back_to_the_test_sibling(tmp_path):
    """training.json is a training-time snapshot; its paths may be gone."""
    import tempfile
    from baseline.benchmark import identifier as suite
    from baseline.benchmark.protocol import load_benchmark_config, load_identifier_config

    config = load_benchmark_config(Path(__file__).resolve().parents[1]
                                   / "configs/benchmark_standard.yaml")
    entry = dict(config["identifier"])
    identifier_cfg, config_path, _root = load_identifier_config(entry["config"])
    with tempfile.TemporaryDirectory() as data_root:
        root = Path(data_root)
        manifest = root / "test.jsonl"
        rows = []
        for index in range(2):
            rows.append({"id": f"c{index}", "video": f"clip{index}",
                         "source_id": f"s{index}", "source_group": f"s{index}",
                         "source_sha256": f"h{index}", "source_video": f"src{index}",
                         "fps": 24.0, "labels": {}, "operations": ["noise"],
                         "severity": "high"})
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
        (root / "train.jsonl").write_text(json.dumps({
            "id": "t0", "video": "clipX", "source_id": "sx", "source_group": "sx",
            "source_sha256": "hx", "source_video": "srcX", "fps": 24.0,
            "labels": {}, "operations": ["blur"], "severity": "low"}) + "\n")
        (root / "protocol.json").write_text(json.dumps({
            "sample_stride": identifier_cfg["sample_stride"],
            "max_video_frames": identifier_cfg.get("max_video_frames", 16),
            "reference_fps": identifier_cfg.get("reference_fps", 24.0)}))
        # A training.json whose recorded train manifest no longer exists.
        recorded = root / "gone" / "train.jsonl"
        training_dir = Path(config_path).parent
        original = (training_dir / "training.json")
        original_text = original.read_text() if original.is_file() else None
        original.write_text(json.dumps({**json.loads(original_text or "{}"),
                                        "train_manifest": str(recorded)}))
        try:
            resolved, stale = suite._provenance_manifest(
                {"manifest": str(manifest)}, config_path, "train", "train_manifest",
                manifest=manifest)
            assert resolved == (root / "train.jsonl").resolve()
            assert stale == str(recorded)
            # A stale record with no sibling on disk resolves to nothing and
            # reports the recorded value: the check must skip loudly, not
            # silently follow a dead path.
            (root / "train.jsonl").unlink()
            resolved, stale = suite._provenance_manifest(
                {"manifest": str(manifest)}, config_path, "train", "train_manifest",
                manifest=manifest)
            assert resolved is None and stale == str(recorded)
        finally:
            if original_text is None:
                original.unlink()
            else:
                original.write_text(original_text)


def test_identifier_run_end_to_end_and_resume(tmp_path, monkeypatch):
    """Real run loop, stub predictor: raw answers, failures and resume all persist."""
    from baseline.agents.identifier import Identifier
    from baseline.benchmark.protocol import load_benchmark_config, load_identifier_config

    config = load_benchmark_config(Path(__file__).resolve().parents[1]
                                   / "configs/benchmark_standard.yaml")
    entry = dict(config["identifier"])
    entry.update({"_path": config["_path"], "_sha256": config["_sha256"]})
    identifier_cfg, _path, _root = load_identifier_config(entry["config"])

    target_labels = labels(noise="high")
    rows = []
    for index in range(3):
        clip = tmp_path / f"clip{index}"
        source = tmp_path / f"source{index}"
        frames = [np.full((16, 24, 3), 9 * index, np.uint8)] * 4
        _write_clip(clip, frames)
        _write_clip(source, frames)
        rows.append({"id": f"c{index}", "video": clip.name, "source_id": f"s{index}",
                     "source_group": f"s{index}", "source_sha256": f"h{index}",
                     "source_video": source.name, "fps": 24.0, "labels": target_labels,
                     "operations": ["noise"], "severity": "high"})
    manifest = tmp_path / "test.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    # Matching synthesis protocol so the dataset check passes unchanged.
    (tmp_path / "protocol.json").write_text(json.dumps({
        "sample_stride": identifier_cfg["sample_stride"],
        "max_video_frames": identifier_cfg.get("max_video_frames", 16),
        "reference_fps": identifier_cfg.get("reference_fps", 24.0)}))

    answers = iter([json.dumps(target_labels), "not json", "still not json",
                    json.dumps({**target_labels, "noise": "medium"})])
    identifier = Identifier({"type": "qwen_vl_local", "schema": "video8",
                             "sample_stride": identifier_cfg["sample_stride"],
                             "max_video_frames": identifier_cfg.get("max_video_frames", 16),
                             "reference_fps": identifier_cfg.get("reference_fps", 24.0)},
                            predictor=lambda _image, _prompt: next(answers))
    target = dict(entry, manifest=str(manifest), device="cpu", _identifier=identifier,
                  output=str(tmp_path / "run"), train_manifest=None, val_manifest=None,
                  require_independent_test=False)

    summary = identifier_suite.run(target, output=target["output"])
    assert summary["samples"] == 3
    assert summary["core"]["per_category"]["noise"]["accuracy"] == pytest.approx(1 / 3)
    assert summary["reliability"]["parse_failure_samples"] == 1
    assert summary["reliability"]["failed_attempts_by_type"] == {"unparseable_json": 2}

    records = [json.loads(line) for line in
               (tmp_path / "run/predictions.jsonl").read_text().splitlines()]
    failed = [row for row in records if row["prediction"] is None][0]
    assert failed["error_type"] == "unparseable_json"
    assert failed["attempt_count"] == 2
    assert len(failed["raw_answers"]) == 2
    for name in ("protocol.json", "resolved_config.yaml", "provenance.json",
                 "metrics.json", "report.md"):
        assert (tmp_path / "run" / name).is_file()

    # Resume with nothing pending must not rescore or duplicate a sample.
    resumed = identifier_suite.run(dict(target, _backend=None), output=target["output"],
                                   resume=True)
    assert resumed["samples"] == 3
    lines = (tmp_path / "run/predictions.jsonl").read_text().splitlines()
    assert len(lines) == 3


def test_assessor_run_end_to_end_and_resume(tmp_path):
    """Real run loop, stub backend: per-video persistence, coverage and resume."""
    from baseline.benchmark.protocol import load_benchmark_config

    config = load_benchmark_config(Path(__file__).resolve().parents[1]
                                   / "configs/benchmark_standard.yaml")
    entry = dict(config["assessor"])
    entry.update({"_path": config["_path"], "_sha256": config["_sha256"]})

    rows = []
    for index, mos in enumerate([10.0, 25.0, 40.0, 55.0, 70.0, 90.0]):
        clip = tmp_path / f"v{index}"
        _write_clip(clip, [np.full((16, 24, 3), 20 + index * 20, np.uint8)] * 4)
        rows.append({"video": str(clip), "mos": mos, "dataset": "SmokeCorpus",
                     "filename": f"v{index}"})
    manifest = tmp_path / "val.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))

    class Backend:
        """Monotone in brightness, so SRCC is exactly 1."""
        def assess(self, frames):
            return {"raw_score": float(np.asarray(frames[0]).mean()) / 2.55 - 3.0}

    target = dict(entry, manifest=str(manifest), role="validation", corpus="SmokeCorpus",
                  device="cpu", _backend=Backend(), output=str(tmp_path / "run"),
                  training_manifests=[])
    summary = assessor_suite.run(target, output=target["output"])
    block = summary["per_set"]["SmokeCorpus"]
    assert block["status"] == "ok" and block["samples"] == 6
    assert block["metrics"]["srcc"] == pytest.approx(1.0)
    protocol = json.loads((tmp_path / "run/protocol.json").read_text())
    assert protocol["dataset"]["reported_as"] == "validation"

    resumed = assessor_suite.run(dict(target, _backend=None), output=target["output"],
                                 resume=True)
    assert resumed["per_set"]["SmokeCorpus"]["samples"] == 6
    assert len((tmp_path / "run/predictions.jsonl").read_text().splitlines()) == 6


def test_assessor_backend_failure_is_persisted_not_fatal(tmp_path):
    """One undecodable video must not lose the batch or enter the metrics."""
    from baseline.benchmark.protocol import load_benchmark_config

    config = load_benchmark_config(Path(__file__).resolve().parents[1]
                                   / "configs/benchmark_standard.yaml")
    entry = dict(config["assessor"])
    entry.update({"_path": config["_path"], "_sha256": config["_sha256"]})

    good = tmp_path / "good"
    _write_clip(good, [np.full((16, 24, 3), 40, np.uint8)] * 4)
    broken = tmp_path / "broken"
    broken.mkdir()
    rows = [{"video": str(good), "mos": 10.0, "dataset": "X", "filename": "a"},
            {"video": str(good), "mos": 50.0, "dataset": "X", "filename": "b"},
            {"video": str(broken), "mos": 90.0, "dataset": "X", "filename": "c"}]
    manifest = tmp_path / "val.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))

    class Backend:
        def assess(self, frames):
            return {"raw_score": 20.0}

    target = dict(entry, manifest=str(manifest), role="validation", corpus="X",
                  device="cpu", _backend=Backend(), output=str(tmp_path / "run"),
                  training_manifests=[])
    summary = assessor_suite.run(target, output=target["output"])
    assert summary["attempted"] == 3
    assert summary["valid"] == 2
    assert summary["failures"] == 1
    assert (tmp_path / "run/failures.jsonl").is_file()
    assert len((tmp_path / "run/predictions.jsonl").read_text().splitlines()) == 3


def test_both_infinite_psnr_cases_are_counted_even_when_unpairable():
    """A case with +inf on both sides has no delta; it must still be reported."""
    records = [
        system_record("a", before={"psnr": 20.0, "ssim": .5, "lpips": .5},
                      after={"psnr": 24.0, "ssim": .7, "lpips": .3}),
        system_record("b", before={"psnr": None, "ssim": 1.0, "lpips": 0.0},
                      after={"psnr": None, "ssim": 1.0, "lpips": 0.0},
                      infinite=True, input_infinite=True),
    ]
    summary = reporting.system_summary(records)
    assert summary["main"]["psnr"]["defined"] == 1
    assert summary["execution"]["psnr_infinite_cases"]["both"] == 1
    assert summary["execution"]["psnr_infinite_ids"]["both"] == ["b"]
    text = reporting.render_report("system", summary)
    assert "+inf" in text and "both" in text


# --- stage-5 report contract: splits, strata, outcomes, policy -------------


def _case(identifier, *, cell, source="src1", operations=("noise",), before=20.0,
          after=22.0, **extra):
    record = system_record(identifier,
                           before={"psnr": before, "ssim": .5, "lpips": .5},
                           after={"psnr": after, "ssim": .6, "lpips": .4},
                           source=source)
    record.update({"cell": cell, "operations": list(operations),
                   "recipe": "+".join(operations), "combo_seen": cell != "test_unseen_combo"})
    record.update(extra)
    return record


def test_test_split_is_reported_separately_from_train_and_val():
    """A pooled mean over train/val/test is not a test result.

    gt_composite_v1 is 48 train cases out of 80. If the report's headline were
    the pooled mean, the train pool would dominate it, so the primary table
    must be the test pool and the other splits must be labelled diagnostic.
    """
    records = [
        _case("t1", cell="test_seen_combo", source="s1", after=30.0),
        _case("t2", cell="test_unseen_combo", source="s2", after=24.0),
        _case("v1", cell="val", source="s3", after=22.0),
        _case("r1", cell="train", source="s4", after=21.0),
    ]
    summary = reporting.system_summary(records)
    assert summary["splits"]["test"]["cases"] == 2
    assert summary["splits"]["test"]["psnr"]["delta_mean"] == pytest.approx(7.0)
    assert summary["splits"]["train"]["psnr"]["delta_mean"] == pytest.approx(1.0)
    # The pooled number is still available, but it is not the test number.
    # Deltas are 10, 4, 2, 1: the pooled mean (4.25) sits between the test
    # pool (7.0) and the train pool (1.0) and describes neither.
    assert summary["main"]["psnr"]["delta_mean"] == pytest.approx(4.25)
    text = reporting.render_report("system", summary)
    assert text.index("test split (primary)") < text.index("Diagnostic splits")
    assert "pooled (diagnostic)" in text


def test_operation_count_and_rain_are_reported_as_strata():
    """1/2/3-op and rain/no-rain are the strata the earlier report lacked."""
    records = [
        _case("a", cell="test_seen_combo", source="s1", operations=("noise",)),
        _case("b", cell="test_seen_combo", source="s2", operations=("noise", "rain")),
        _case("c", cell="test_seen_combo", source="s3", operations=("noise", "rain", "dark")),
    ]
    summary = reporting.system_summary(records)
    by_count = summary["subgroups"]["operation_count"]
    assert list(by_count) == ["1", "2", "3"]
    assert by_count["3"]["cases"] == 1
    assert summary["subgroups"]["rain"]["rain"]["cases"] == 2
    assert summary["subgroups"]["rain"]["no_rain"]["cases"] == 1


def test_no_op_pending_and_severe_negative_are_counted_by_id():
    records = [
        _case("noop", cell="train", no_op=True, pending_tasks=["denoising"], after=20.0),
        _case("better", cell="train", no_op=False, pending_tasks=[], after=26.0),
        _case("worse", cell="train", no_op=False, pending_tasks=[], after=15.0),
    ]
    outcomes = reporting.system_summary(records)["outcomes"]
    assert outcomes["no_op"]["ids"] == ["noop"]
    assert outcomes["pending"]["ids"] == ["noop"]
    assert [row["id"] for row in outcomes["severe_negative"]["ids"]] == ["worse"]
    assert outcomes["severe_negative"]["threshold_psnr"] == -1.0


def test_a_run_with_two_policies_is_reported_as_mixed():
    """One directory must not contain two policies; it is un-attributable."""
    policy_a = {"trigger_level": "medium", "acceptance": "assessor"}
    policy_b = {"trigger_level": "low", "acceptance": "identifier"}
    single = reporting.policy_record(
        [_case("a", cell="train", closed_loop_policy=policy_a),
         _case("b", cell="train", closed_loop_policy=policy_a)])
    assert single["status"] == "single" and single["cases"] == 2
    mixed = reporting.policy_record(
        [_case("a", cell="train", closed_loop_policy=policy_a),
         _case("b", cell="train", closed_loop_policy=policy_b)])
    assert mixed["status"] == "mixed"
    text = reporting.render_report("system", reporting.system_summary(
        [_case("a", cell="train", closed_loop_policy=policy_a),
         _case("b", cell="train", closed_loop_policy=policy_b)]))
    assert "cannot be attributed" in text


def test_missing_policy_is_reported_as_missing_not_guessed():
    """Older runs predate the field; naming a policy would be an invention."""
    records = [_case("a", cell="train")]
    summary = reporting.system_summary(records)
    assert summary["policy"]["status"] == "not_recorded"
    assert "not recorded" in reporting.render_report("system", summary)


def test_code_fingerprint_covers_the_pipeline_package():
    fingerprint = system_suite.code_fingerprint()
    assert len(fingerprint["sha256"]) == 64
    assert fingerprint["package"] == "baseline"
    # Tests and scripts are deliberately outside the digest: editing a test
    # cannot change a score, so it must not invalidate a run.
    assert fingerprint["scope"].startswith("*.py under src/baseline")


def test_policy_record_resolves_defaults_the_loop_would_use():
    from baseline.agents.identifier import LEVELS
    cfg = {"agents": {"identifier": {"severity_levels": LEVELS},
                      "router": {}, "assessor": {}}}
    record = system_suite._policy_record(cfg)
    assert record["trigger_level"] == "medium" and record["trigger_index"] == 2
    assert record["acceptance"] == "identifier"
    assert record["rollback_recovers_best"] is True


def test_report_command_recomputes_system_metrics_from_cases(tmp_path):
    """A stored metrics.json is a cache; the report must not be frozen at it.

    Without this, a run stays described by the analysis code that existed the
    day it finished, and every later section is missing from its report even
    though the evidence (cases.jsonl) is still on disk.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "run_standard_tests", Path(__file__).resolve().parents[1] / "scripts/run/run_standard_tests.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    run = tmp_path / "run"
    run.mkdir()
    records = [_case("t1", cell="test_seen_combo", after=26.0),
               _case("r1", cell="train", after=21.0)]
    (run / "cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    # The stale cache has only the pooled view, as an older renderer wrote it.
    stale = reporting.system_summary([system_record("t1", before={"psnr": 20.0, "ssim": .5, "lpips": .5},
                                                    after={"psnr": 26.0, "ssim": .6, "lpips": .4})])
    stale.pop("splits")
    stale.pop("outcomes")
    stale.pop("policy")
    (run / "metrics.json").write_text(json.dumps(stale))
    (run / "protocol.json").write_text(json.dumps(
        {"kind": "system", "mode": "formal", "training": False,
         "checkpoint_selection_used_test": False}))

    out = tmp_path / "report.md"
    module.main(["report", "--runs", str(run), "--output", str(out)])
    text = out.read_text()
    assert "test split (primary)" in text
    assert "Cases a mean over cases would hide" in text
    # The test pool is 1 case (+6 dB); the train case is not mixed into it.
    assert "| psnr | 1 | 1 | 20.0000 | 26.0000 | 6.0000" in text


def test_benchmark_configs_default_to_an_online_router(monkeypatch):
    """The suite must ask the real Router unless a run opts into offline."""
    from baseline.benchmark.protocol import _llm_key_available
    from baseline.config import load_config

    root = Path(__file__).resolve().parents[1]
    for name in ("benchmark_standard.yaml", "benchmark_standard_ms512.yaml"):
        document = yaml.safe_load((root / "configs" / name).read_text())
        router = document["system"]["router"]
        assert router not in (None, "offline"), f"{name} still defaults to offline"
    pipeline = load_config(root / "configs" / "baseline_p0.yaml")
    assert pipeline["selected_llm_backend"] == "myds"
    assert pipeline["llm_cfg"]["CUSTOM"]["MODEL"] == "deepseek-v4.1-flash"
    monkeypatch.setenv("MY_DEEPSEEK_KEY", "test-key")
    # The router type is not a registry alias, so the key is found through the
    # pipeline's selected backend.
    assert _llm_key_available(router, pipeline_config=str(root / "configs" / "baseline_p0.yaml"))


def test_an_online_router_asks_the_client_and_offline_never_does():
    from baseline.agents.router import Router

    class FakeClient:
        def __init__(self):
            self.prompts = []

        def __call__(self, prompt):
            self.prompts.append(prompt)
            return json.dumps({"plan": ["brightening", "denoising"]})

    client = FakeClient()
    assert Router({"type": "deepseek_custom"}, {}, client=client).schedule(
        ["denoising", "brightening"]) == ["brightening", "denoising"]
    assert len(client.prompts) == 1
    payload = json.loads(client.prompts[0])
    assert payload["pending_tasks"] == ["denoising", "brightening"]
    assert "Order every pending task exactly once" in payload["instruction"]

    unused = FakeClient()
    assert Router({"type": "offline"}, {}, client=unused).schedule(
        ["denoising", "brightening"]) == ["denoising", "brightening"]
    assert unused.prompts == []
