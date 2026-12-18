"""The loop must record what order it actually ran, not what it intended.

These tests drive the real ``ThreeAgentLoop`` with injected agents and tools so
the recording path is exercised end to end, then check the audit accepts the
result and rejects a tampered one.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from baseline.config import load_config
from baseline.media import write_frames
from baseline.orchestrator.loop import ThreeAgentLoop
from baseline.audit import _order_review

ROOT = Path(__file__).resolve().parents[1]


class Identify:
    """Stub identifier returning a fixed multi-task diagnosis."""

    def __init__(self, degradations):
        self.degradations = degradations
        self.calls = 0

    def evaluate(self, frames, *, sample_stride, fps):
        self.calls += 1
        return [[(name, level) for name, level in self.degradations]]


class Tool:
    def __init__(self, name):
        self.tool_name = name

    def run(self, frames):
        return [frame.copy() for frame in frames]


def _loop(tmp_path, policy, *, degradations, order_seed=None, max_rounds=1):
    source = tmp_path / f"source-{policy}"
    write_frames(source, [np.zeros((16, 24, 3), np.uint8) for _ in range(4)], 6)
    cfg = load_config(ROOT / "configs/baseline_p0.yaml")
    cfg["agents"]["assessor"]["type"] = "stub"
    cfg["agents"]["router"].update(type="offline", execution_mode="reflection",
                                   with_rollback=True, with_reschedule=True, with_retrieval=False,
                                   order_policy=policy, max_reflection_rounds=max_rounds)
    if order_seed is not None:
        cfg["agents"]["router"]["order_seed"] = order_seed
    cfg["inference"]["save_lossless"] = True
    toolbox = {task: [Tool(f"{task}_tool")] for task in
               ("denoising", "deraining", "brightening", "motion deblurring")}
    assessor = SimpleNamespace(assess=lambda *a, **k: {"raw_score": 50},
                               evaluate=lambda *a, **k: "medium",   # always rejected
                               last_assessment=None)
    loop = ThreeAgentLoop(cfg, identifier=Identify(degradations), assessor=assessor, toolbox=toolbox)
    loop.run(source, tmp_path / f"out-{policy}")
    return loop.last_summary


DEGRADATIONS = [("noise", "high"), ("rain", "high"), ("dark", "high")]


def test_summary_records_policy_agenda_and_planned_order(tmp_path):
    summary = _loop(tmp_path, "router", degradations=DEGRADATIONS)
    order = summary["task_order"]
    assert order["policy"] == "router"
    assert order["agenda"] == ["denoising", "deraining", "brightening"]
    assert order["planned_order"] == order["agenda"]


def test_reverse_policy_changes_only_the_order(tmp_path):
    straight = _loop(tmp_path, "router", degradations=DEGRADATIONS)["task_order"]
    flipped = _loop(tmp_path, "reverse", degradations=DEGRADATIONS)["task_order"]
    assert flipped["planned_order"] == list(reversed(straight["agenda"]))
    # Same diagnosis and same task set: that is the whole claim of the baseline.
    assert flipped["agenda"] == straight["agenda"]
    assert sorted(flipped["planned_order"]) == sorted(straight["planned_order"])


def test_expert_policy_follows_the_declared_rules(tmp_path):
    summary = _loop(tmp_path, "expert", degradations=DEGRADATIONS)
    # Rules put deraining before denoising and brightening dead last.
    assert summary["task_order"]["planned_order"] == ["deraining", "denoising", "brightening"]


def test_random_policy_records_its_seed(tmp_path):
    summary = _loop(tmp_path, "random", degradations=DEGRADATIONS, order_seed=4242)
    assert summary["task_order"]["policy"] == "random"
    assert summary["task_order"]["seed"] == 4242


def test_executed_order_is_a_prefix_of_the_plan(tmp_path):
    """Nothing is accepted here, so a record must not claim otherwise."""
    summary = _loop(tmp_path, "expert", degradations=DEGRADATIONS)
    order = summary["task_order"]
    assert order["executed_order"] == []
    assert summary["completed_tasks"] == []


def test_audit_accepts_a_consistent_order_record(tmp_path):
    summary = _loop(tmp_path, "reverse", degradations=DEGRADATIONS)
    records = [{"variant": "order_reverse", "id": "case", "task_order": summary["task_order"]}]
    findings, evidence = _order_review(records, ["order_reverse"])
    assert [issue["code"] for issue in findings] == []
    assert evidence["agenda_mismatch_cases"] == []


def test_audit_rejects_a_record_whose_diagnosis_differs(tmp_path):
    """Tamper with the agenda to imitate two variants that saw different inputs."""
    left = _loop(tmp_path, "router", degradations=DEGRADATIONS)["task_order"]
    right = dict(_loop(tmp_path, "reverse", degradations=DEGRADATIONS)["task_order"])
    right["agenda"] = ["denoising", "brightening"]  # tampered
    findings, _ = _order_review(
        [{"variant": "order_router", "id": "case", "task_order": left},
         {"variant": "order_reverse", "id": "case", "task_order": right}],
        ["order_router", "order_reverse"])
    assert "order_agenda_differs_between_variants" in [issue["code"] for issue in findings]
