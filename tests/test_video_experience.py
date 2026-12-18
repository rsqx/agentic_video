"""Protocol tests for video experience records.

The tests here are mostly negative, because the failure mode this module guards
against is not a crash — it is a record that *looks* fine while asserting more
than its evidence shows. Concretely:

* a tool that crashed must not be recorded as a tool that did not help;
* one ordering of one clip must not yield an ordering preference;
* image-domain history must not be usable as video experience;
* a library must not change underneath the evaluation it was frozen for.
"""
import json
from pathlib import Path

import pytest

from baseline.experience import (SCHEMA_VERSION, ExperienceError, QUALITY_BEARING_FAILURES,
                                 attempts_from_trial_log, classify_failure, exploration_record,
                                 image_history_record, load_library, write_library)
from baseline.experience_audit import append_refused, assert_usable, audit_library, freeze
from baseline.experience_distill import (DistillError, build_request, distill,
                                         offline_stand_in)
from baseline.orchestrator.experience import PairedOrderExperience


def _summary(trials, *, plan=("denoising", "brightening"), executed=("denoising",),
             sha="sha-a"):
    return {"input": f"/data/{sha}.mp4", "source_sha256": sha, "status": "complete",
            "initial_plan": list(plan),
            "task_order": {"policy": "router", "seed": 0, "agenda": list(plan),
                           "planned_order": list(plan), "executed_order": list(executed)},
            "completed_tasks": list(executed), "trials": trials}


def _tool_error(error_type="RuntimeError"):
    return {"round": 1, "task": "denoising", "tool": "fastdvd",
            "status": "error", "error_type": error_type, "error": "boom",
            "seconds": {"tool": 1.5}}


def _ineffective():
    return {"round": 1, "task": "denoising", "tool": "fastdvd", "status": "rejected",
            "severity": "high", "assessment": {"raw_score": 71.0, "severity": "high"},
            "verification": "identifier", "verification_evaluations": [[["noise", "high"]]],
            "seconds": {"tool": 2.0, "assessor": 0.4}}


def test_paired_proxy_experience_requires_val_and_matches_current_state(tmp_path):
    path = tmp_path / "paired.json"
    current = {"brightening": "high", "denoising": "medium"}
    record = {"source_key": "case-1", "source_id": "174", "split": "val",
              "state": current, "half": "second", "psnr_delta": 1.25,
              "ssim_delta": 0.03, "ab_seconds": 0.4, "ba_seconds": 0.6}
    payload = {"schema_version": 2, "kind": "paired_proxy_order_prior",
               "source_split": "val", "records": [
                   record, {**record, "half": "first", "psnr_delta": -2,
                            "state": {**current, "brightening": "low"}}]}
    payload["content_sha256"] = PairedOrderExperience.checksum(payload)
    path.write_text(json.dumps(payload))
    store = PairedOrderExperience(path)
    evidence = store.retrieve(list(current), {"current_state": current})
    assert evidence["AB_minus_BA_psnr"] == 1.25 and evidence["regions"] == 1
    assert not store.retrieve(["brightening"], {"current_state": current})
    record["psnr_delta"] = 100
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="checksum"):
        PairedOrderExperience(path)
    payload["source_split"] = "test"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="val-derived"):
        PairedOrderExperience(path)

def _accepted():
    return {"round": 1, "task": "denoising", "tool": "fastdvd", "status": "accepted",
            "severity": "none", "assessment": {"raw_score": 92.0, "severity": "none"},
            "seconds": {"tool": 2.0}}


# --- failure taxonomy -------------------------------------------------------

def test_tool_error_and_ineffective_are_different_evidence():
    tool = classify_failure(_tool_error())
    weak = classify_failure(_ineffective())
    assert tool == "tool_error"
    assert weak == "restoration_ineffective"
    assert tool in {"tool_error", "invalid_output"}
    assert QUALITY_BEARING_FAILURES == {"restoration_ineffective"}
    assert weak in QUALITY_BEARING_FAILURES and tool not in QUALITY_BEARING_FAILURES


def test_contract_violation_is_not_a_quality_statement():
    assert classify_failure(_tool_error("ValueError")) == "invalid_output"
    assert classify_failure(_tool_error("FrameContractError")) == "invalid_output"
    assert classify_failure({"status": "verification_error"}) == "invalid_output"
    assert classify_failure({"status": "assessment_error"}) == "invalid_output"


def test_missing_tool_is_a_coverage_gap_not_a_quality_verdict():
    assert classify_failure({"status": "no_candidates"}) == "no_candidate"
    assert classify_failure({"status": "unavailable"}) == "no_candidate"


def test_success_is_not_a_failure():
    assert classify_failure(_accepted()) is None
    assert classify_failure({"status": "scored"}) is None
    assert classify_failure({"status": "executed"}) is None


def test_unmapped_status_is_refused_rather_than_guessed():
    with pytest.raises(ExperienceError, match="Unmapped trial status"):
        classify_failure({"status": "weird"})


def test_attempts_keep_task_order_tool_timing_and_recheck():
    record = attempts_from_trial_log(_summary([_accepted(), _ineffective(), _tool_error()]),
                                     source_key="sha-a")
    assert record["evidence_kind"] == "single_path"
    assert record["source_kind"] == "video_trial_log"
    assert [a["failure_kind"] for a in record["attempts"]] == [
        None, "restoration_ineffective", "tool_error"]
    first, weak, tool = record["attempts"]
    assert first["plan_position"] == 0 and weak["tool"] == "fastdvd"
    assert weak["quality"]["raw_score"] == 71.0
    assert weak["quality"]["rechecked"] is True and weak["quality"]["recheck_frames"] == 1
    assert weak["quality_bearing"] is True
    assert tool["quality_bearing"] is False
    assert tool["quality"]["rechecked"] is False
    assert weak["timing_seconds"] == {"tool": 2.0, "assessor": 0.4}
    assert record["quality_validated"] is False and record["paper_comparable"] is False


def test_attempt_without_status_is_refused():
    with pytest.raises(ExperienceError, match="without a status"):
        attempts_from_trial_log(_summary([{"round": 1, "task": "denoising"}]), source_key="sha-a")


# --- single path vs exploration --------------------------------------------

def test_one_ordering_is_not_an_exploration():
    record = attempts_from_trial_log(_summary([_accepted()]), source_key="sha-a")
    with pytest.raises(ExperienceError, match="at least two orderings"):
        exploration_record([record], expected_orderings=None)


def test_exploration_refuses_records_from_different_inputs():
    a = attempts_from_trial_log(_summary([_accepted()], sha="sha-a"), source_key="sha-a")
    b = attempts_from_trial_log(_summary([_accepted()], sha="sha-b"), source_key="sha-b")
    with pytest.raises(ExperienceError, match="must share one input"):
        exploration_record([a, b], expected_orderings=None)


def test_exploration_refuses_a_duplicated_ordering():
    same = attempts_from_trial_log(_summary([_accepted()]), source_key="sha-a")
    with pytest.raises(ExperienceError, match="repeats an ordering"):
        exploration_record([same, dict(same)], expected_orderings=None)


def test_exploration_refuses_orderings_that_differ_from_the_declared_set():
    a = attempts_from_trial_log(_summary([_accepted()]), source_key="sha-a")
    b = attempts_from_trial_log(_summary([_accepted()], plan=("brightening", "denoising")),
                               source_key="sha-a")
    with pytest.raises(ExperienceError, match="declared set"):
        exploration_record([a, b], expected_orderings=[("denoising", "brightening")])


def test_exploration_records_both_orderings_of_one_input():
    a = attempts_from_trial_log(_summary([_accepted()]), source_key="sha-a")
    b = attempts_from_trial_log(_summary([_accepted()], plan=("brightening", "denoising")),
                               source_key="sha-a")
    record = exploration_record([a, b], expected_orderings=None)
    assert record["evidence_kind"] == "order_exploration"
    assert len(record["orderings"]) == 2
    assert audit_library({"schema_version": SCHEMA_VERSION, "records": [record]})["ok"] is True


# --- image history is never video experience -------------------------------

def test_image_history_is_domain_image_and_excluded_from_video_records():
    record = image_history_record("dark before noise", origin="src/memory/schedule_experience.json")
    assert record["domain"] == "image" and record["source_kind"] == "image_history"
    report = audit_library({"schema_version": SCHEMA_VERSION, "records": [record]})
    assert report["ok"] is True
    assert report["counts"]["video_records"] == 0
    assert report["counts"]["image_history_records"] == 1
    assert any("must not be counted as video" in item for item in report["limitations"])


def test_image_history_alone_cannot_be_distilled():
    record = image_history_record("rules", origin="legacy")
    with pytest.raises(DistillError, match="image history does not count"):
        build_request([record])


def test_image_history_needs_an_origin():
    with pytest.raises(ExperienceError, match="origin"):
        image_history_record("rules", origin="")


def test_audit_rejects_image_history_that_claims_to_be_video():
    record = image_history_record("rules", origin="legacy")
    record["domain"] = "video"
    report = audit_library({"schema_version": SCHEMA_VERSION, "records": [record]})
    assert report["ok"] is False
    assert any("domain='image'" in error for error in report["errors"])


# --- audit ---------------------------------------------------------------

def test_audit_names_tool_errors_separately_from_ineffective_attempts():
    record = attempts_from_trial_log(_summary([_ineffective(), _tool_error(), _tool_error()]),
                                     source_key="sha-a")
    report = audit_library({"schema_version": SCHEMA_VERSION, "records": [record]})
    assert report["ok"] is True
    text = " ".join(report["warnings"])
    assert "2 tool error(s)" in text and "say nothing about restoration quality" in text
    assert "1 ineffective-but-valid attempt(s)" in text


def test_audit_rejects_a_tool_error_that_claims_to_be_quality_bearing():
    record = attempts_from_trial_log(_summary([_tool_error()]), source_key="sha-a")
    record["attempts"][0]["quality_bearing"] = True
    report = audit_library({"schema_version": SCHEMA_VERSION, "records": [record]})
    assert report["ok"] is False
    assert any("contradicts failure_kind" in error for error in report["errors"])


def test_audit_rejects_a_record_that_claims_quality_was_validated():
    record = attempts_from_trial_log(_summary([_accepted()]), source_key="sha-a")
    record["quality_validated"] = True
    report = audit_library({"schema_version": SCHEMA_VERSION, "records": [record]})
    assert report["ok"] is False
    assert any("quality_validated must be False" in error for error in report["errors"])


def test_audit_rejects_an_exploration_with_one_ordering():
    record = exploration_record([
        attempts_from_trial_log(_summary([_accepted()]), source_key="sha-a"),
        attempts_from_trial_log(_summary([_accepted()], plan=("brightening", "denoising")),
                                source_key="sha-a")], expected_orderings=None)
    record["orderings"] = record["orderings"][:1]
    report = audit_library({"schema_version": SCHEMA_VERSION, "records": [record]})
    assert report["ok"] is False
    assert any("at least two orderings" in error for error in report["errors"])


# --- freezing -----------------------------------------------------------

def _library(tmp_path, *, evaluation=None):
    record = attempts_from_trial_log(_summary([_accepted(), _ineffective()]), source_key="sha-a")
    path = tmp_path / "library.json"
    write_library([record], path)
    if evaluation:
        freeze(load_library(path, allow_unfrozen=True), evaluation=evaluation, path=path)
    return path


def test_unfrozen_library_is_not_loadable_by_default(tmp_path):
    path = _library(tmp_path)
    with pytest.raises(ExperienceError, match="not frozen"):
        load_library(path)
    assert load_library(path, allow_unfrozen=True)["frozen_for"] is None


def test_library_edited_after_writing_is_refused(tmp_path):
    path = _library(tmp_path, evaluation="eval-1")
    payload = json.loads(path.read_text())
    payload["records"][0]["attempts"][0]["quality_bearing"] = True
    path.write_text(json.dumps(payload))
    with pytest.raises(ExperienceError, match="was edited"):
        load_library(path)


def test_library_frozen_for_another_evaluation_is_refused(tmp_path):
    path = _library(tmp_path, evaluation="eval-1")
    with pytest.raises(ExperienceError, match="not 'eval-2'"):
        assert_usable(path, evaluation="eval-2")


def test_library_changed_mid_evaluation_is_detected(tmp_path):
    path = _library(tmp_path, evaluation="eval-1")
    started = load_library(path)["content_sha256"]
    # Backflow: a record is added and the freeze is *repaired* for the same
    # evaluation, so the file is internally consistent but no longer the one the
    # evaluation started with. Only the recorded digest can catch that.
    data = load_library(path)
    data["records"][0]["attempts"].append(
        data["records"][0]["attempts"][0] | {"status": "accepted", "failure_kind": None})
    freeze(data, evaluation="eval-1", path=path)
    assert load_library(path)["content_sha256"] != started
    with pytest.raises(ExperienceError, match="changed during the evaluation"):
        assert_usable(path, evaluation="eval-1", expected_sha256=started)


def test_append_to_a_frozen_library_is_refused(tmp_path):
    path = _library(tmp_path, evaluation="eval-1")
    refused, reason = append_refused(path, evaluation="eval-1")
    assert refused is True and "flow back" in reason
    # A different evaluation cannot silently reopen it either.
    assert append_refused(path, evaluation="eval-9")[0] is True
    # An unfrozen library is appendable.
    unfrozen = _library(tmp_path / "other", evaluation=None)
    assert append_refused(unfrozen, evaluation="eval-1")[0] is False


def test_write_library_refuses_to_overwrite(tmp_path):
    path = _library(tmp_path)
    record = attempts_from_trial_log(_summary([_accepted()]), source_key="sha-a")
    with pytest.raises(FileExistsError):
        write_library([record], path)


# --- distillation -------------------------------------------------------

def test_single_path_evidence_may_not_yield_an_ordering_rule():
    record = attempts_from_trial_log(_summary([_accepted(), _ineffective()]), source_key="sha-a")
    request = build_request([record])
    assert request["may_state_ordering_preference"] is False
    assert request["evidence_kind"] == "single_path"
    assert "may NOT state an ordering preference" in request["caveat"]
    assert request["record_count"] == 1 and request["input_sha256"]


def test_exploration_evidence_permits_ordering_comparison():
    a = attempts_from_trial_log(_summary([_accepted()]), source_key="sha-a")
    b = attempts_from_trial_log(_summary([_ineffective()], plan=("brightening", "denoising")),
                               source_key="sha-a")
    request = build_request([exploration_record([a, b], expected_orderings=None)])
    assert request["may_state_ordering_preference"] is True
    assert "do not compare orderings across different inputs" in request["caveat"]


def test_distill_records_provenance_with_an_offline_stand_in():
    record = attempts_from_trial_log(_summary([_ineffective()]), source_key="sha-a")
    request = build_request([record])
    call = offline_stand_in("Prefer denoising first.")
    response = distill(request, call, model="offline-stand-in")
    assert len(call.calls) == 1 and call.calls[0] == request["prompt"]
    assert response["rules"] == "Prefer denoising first."
    assert response["request_schema_version"] == request["schema_version"]
    assert response["prompt_version"] == request["prompt_version"]
    assert response["input_sha256"] == request["input_sha256"]
    assert response["quality_validated"] is False


def test_distill_refuses_an_empty_answer():
    record = attempts_from_trial_log(_summary([_accepted()]), source_key="sha-a")
    with pytest.raises(DistillError, match="no text"):
        distill(build_request([record]), lambda prompt: "   ")


def test_distill_output_is_fresh_file_only(tmp_path):
    record = attempts_from_trial_log(_summary([_accepted()]), source_key="sha-a")
    request = build_request([record])
    out = tmp_path / "rules.json"
    distill(request, offline_stand_in("rule"), out_path=out)
    assert json.loads(out.read_text())["rules"] == "rule"
    with pytest.raises(FileExistsError):
        distill(request, offline_stand_in("rule"), out_path=out)


def test_evidence_truncation_is_recorded_not_hidden():
    record = attempts_from_trial_log(
        _summary([_ineffective() for _ in range(5)]), source_key="sha-a")
    request = build_request([record], max_chars=20)
    assert request["truncated"] is True
    assert request["evidence_chars"] == 20


def test_degradation_filter_keeps_evidence_when_nothing_matches():
    record = attempts_from_trial_log(_summary([_ineffective()]), source_key="sha-a")
    request = build_request([record], degradations=["not_a_task"])
    assert "task=denoising" in request["prompt"]


# --- orchestrator store ---------------------------------------------------

def test_experience_store_refuses_image_history_unless_requested():
    from baseline.orchestrator.experience import DEFAULT_IMAGE_HISTORY, ExperienceStore
    if not DEFAULT_IMAGE_HISTORY.is_file():
        pytest.skip("legacy image history not present")
    with pytest.raises(ValueError, match="image-domain history"):
        ExperienceStore()
    store = ExperienceStore(use_image_history=True)
    assert store.domain == "image" and store.provenance["kind"] == "image_history"


def test_configured_experience_is_marked_as_image_history():
    """The shipped config opts into image history explicitly, and says so."""
    from baseline.config import load_config
    from baseline.orchestrator.experience import ExperienceStore
    router = load_config()["agents"]["router"]
    assert router["use_image_history"] is True
    store = ExperienceStore(router["schedule_experience_path"],
                            use_image_history=router["use_image_history"])
    assert store.domain == "image"
    assert store.provenance["kind"] == "image_history"


def test_experience_store_reads_a_video_library(tmp_path):
    from baseline.orchestrator.experience import ExperienceStore
    path = _library(tmp_path, evaluation="eval-1")
    store = ExperienceStore(path)
    assert store.domain == "video"
    assert store.provenance["content_sha256"] and store.provenance["frozen_for"] == "eval-1"
    assert "fastdvd:restoration_ineffective" in store.experience_text
    assert Path(path).is_file()
