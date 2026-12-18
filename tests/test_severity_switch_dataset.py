"""The severity-switch set must change levels without changing the task set.

That is the whole point of it: every event in the existing temporal dataset adds
or removes an operator, so a severity rule cannot be exercised there. These
tests pin the two properties a report depends on -- the task set is constant and
the cut lands where the labels say it does.
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _builder():
    spec = importlib.util.spec_from_file_location(
        "prepare_severity_switch", ROOT / "scripts" / "data" /
        "prepare_severity_switch_dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BUILDER = _builder()
FRAMES = list(range(100))


def _parent_rows():
    rows = []
    for index, (source, split) in enumerate(
            [("001", "test"), ("002", "test"), ("174", "val"), ("175", "val")]):
        rows.append({"id": f"{source}-test-01", "split": split,
                     "same_geometry": True, "source_id": source,
                     "source_path": f"/reds/{source}", "source_sha256": f"h{source}",
                     "gt": f"clips/{source}/gt_100", "fps": 24.0,
                     "frame_count": 100, "input_shape": [720, 1280, 3],
                     "height": 720, "width": 1280,
                     "retained_indices": list(range(100)),
                     "operations": ["dark", "noise"],
                     "severities": {"dark": "medium", "noise": "medium"}})
    return rows


def test_a_flat_case_claims_no_event_and_a_switching_case_claims_one():
    for scenario, expect_event in (("flat", False), ("dark_up", True),
                                   ("noise_up", True), ("opposite", True)):
        record = BUILDER.segments_record(
            FRAMES, BUILDER.SCENARIOS[scenario], 24.0)
        assert bool(record["degradation_events"]) is expect_event, scenario
        if expect_event:
            event = record["degradation_events"][0]
            assert event["frame"] == 50
            assert event["added"] == [] and event["removed"] == []
            assert event["changed_levels"], scenario
        else:
            assert record["expected_degradation_boundaries"] == []


def test_the_task_set_is_identical_inside_every_scenario():
    for scenario, plan in BUILDER.SCENARIOS.items():
        record = BUILDER.segments_record(FRAMES, plan, 24.0)
        for segment in record["segments"]:
            assert set(segment["operations"]) == {"dark", "noise"}, scenario


def test_the_declared_change_matches_the_levels_that_moved():
    record = BUILDER.segments_record(FRAMES, BUILDER.SCENARIOS["opposite"], 24.0)
    event = record["degradation_events"][0]
    assert event["before"] == {"dark": "low", "noise": "high"}
    assert event["after"] == {"dark": "high", "noise": "low"}
    assert set(event["changed_levels"]) == {"dark", "noise"}

    record = BUILDER.segments_record(FRAMES, BUILDER.SCENARIOS["dark_up"], 24.0)
    assert record["degradation_events"][0]["changed_levels"] == ["dark"]


def test_plan_keeps_each_source_on_its_parent_split():
    cases, split_of = BUILDER.build_plan(_parent_rows(), seed=1, parent_root=ROOT)
    assert all(Path(c["gt"]) == ROOT / c["full_gt"] for c in cases)
    assert split_of == {"001": "test", "002": "test", "174": "val", "175": "val"}
    assert {row["source_id"] for row in cases if row["split"] == "val"} == {"174", "175"}
    assert len(cases) == 4 * len(BUILDER.SCENARIOS)


def test_limit_applies_after_the_eligibility_filter():
    rows = _parent_rows()
    rows.append({"id": "999-test-01", "split": "test", "same_geometry": True,
                 "source_id": "999", "source_path": "/reds/999",
                 "source_sha256": "h999", "gt": "clips/999/gt_100", "fps": 24.0,
                 "frame_count": 100, "input_shape": [720, 1280, 3],
                 "height": 720, "width": 1280, "retained_indices": list(range(100)),
                 "operations": ["rain"], "severities": {"rain": "low"}})
    cases, _ = BUILDER.build_plan(rows, seed=1, limit=2, parent_root=ROOT)
    assert {row["source_id"] for row in cases} == {"001", "002"}
    assert all({"dark", "noise"} <= set(row["operations"]) for row in cases)


def test_too_few_eligible_sources_is_refused():
    rows = [row for row in _parent_rows() if row["source_id"] == "001"]
    with pytest.raises(ValueError, match="at least 4 sources"):
        BUILDER.build_plan(rows, seed=1, parent_root=ROOT)
