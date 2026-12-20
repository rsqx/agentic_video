"""Validation-only gains, fallback and actual engineering reflection decisions."""
import json
from pathlib import Path

import numpy as np
import pytest

from baseline.config import load_config
from baseline.orchestrator.budget import ToolBudget
from baseline.orchestrator.factory import build_loop
from baseline.orchestrator.reflection.experience import ReflectionExperience, extract, state
from baseline.orchestrator.reflection.lookahead import select_repair

LEVELS = ["none", "low", "medium", "high"]
CONTEXT = state([[("dark", "high"), ("noise", "none")]], LEVELS, [])


def cases(gains):
    return [{"id": f"clip-{i}", "source_id": str(i), "split": "val",
             "trials": [{"tool": "gain", "task": "brightening", "round": 1,
                         "reflection_state": CONTEXT, "status": "rejected", "retained": False,
                         "risk": {"status": "measured", "temporal_risk": 0.01},
                         "marginal_delta": {"psnr": gain}}]}
            for i, gain in enumerate(gains)]


def library(tmp_path, rows):
    path = tmp_path / "experience.json"
    path.write_text(json.dumps(extract(rows)))
    return {"experience_path": str(path), "early_stop": True}


def test_balanced_sources_and_history(tmp_path):
    rows = cases([1, 2, 3])
    rows[0]["trials"] *= 10
    db = ReflectionExperience(library(tmp_path, rows))
    result = db.predict(CONTEXT, "brightening", "gain")
    assert result["gain_db"] == 2 and result["sources"] == 3
    assert db.predict(dict(CONTEXT, history=["previous"]), "brightening", "gain") is None
    assert db.predict(CONTEXT, "brightening", "unknown") is None
    assert db.limits(CONTEXT, rows[0]["trials"][0],
                     {"temporal_risk": 0.4, "content_risk": 0.2}) == {
                         "temporal_risk": 0.01, "content_risk": 0.2}


def test_validation_only_and_digest(tmp_path):
    rows = cases([1])
    rows[0]["split"] = "test"
    with pytest.raises(ValueError, match="validation"):
        extract(rows)
    policy = library(tmp_path, cases([1]))
    path = Path(policy["experience_path"])
    payload = json.loads(path.read_text())
    payload["records"][0]["gain_db"] = 100
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="checksum"):
        ReflectionExperience(policy)


class Tool:
    tool_name = "gain"

    def run(self, frames):
        return [frame + 40 for frame in frames]


class Probe:
    def evaluate(self, frames, **kwargs):
        dark = "high" if frames[0].mean() < 50 else "none"
        return [[("dark", dark), ("noise", "none")]]


class Ranker:
    def assess(self, frames, focus):
        return {"raw_score": 55., "severity": "low"}


def run(policy, budget=2):
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/baseline_p0.yaml")
    cfg["agents"]["identifier"].update(type="stub")
    cfg["agents"]["assessor"].update(type="internlm_local")
    cfg["agents"]["router"].update(type="offline", execution_mode="reflection",
                                   with_retrieval=False, with_rollback=True, with_reschedule=False)
    cfg["orchestrator"] = {"reflection_policy": policy}
    loop = build_loop(cfg, identifier=Probe(), assessor=Ranker(), toolbox={"brightening": [Tool()]})
    return loop.restore_frames([np.full((24, 32, 3), 20, np.uint8)] * 4,
                               24, budget=ToolBudget(budget)).summary


def test_prediction_stops_before_charging_and_respects_budget(tmp_path):
    policy = library(tmp_path, cases([-1, -1, -1]))
    result = run(policy)
    assert result["state_transitions"][0]["reason"] == "predicted_low_gain"
    assert result["budget"]["used"] == 0 and result["pending_tasks"] == ["brightening"]
    assert run(policy, 0)["state_transitions"][0]["action"] == "budget_exhausted"


@pytest.mark.parametrize("gains", [[-1], [-3, -1, 3], [1, 1, 1]])
def test_low_support_uncertainty_or_positive_gain_preserves_tool(tmp_path, gains):
    policy = library(tmp_path, cases(gains))
    result = run(dict(policy, risk_gate=True, adaptive_limits=True,
                      risk_limits={"temporal_risk": 0.4}))
    assert result["budget"]["used"] == 1 and result["status"] == "complete"
    assert result["trials"][0]["reflection_state"] == CONTEXT
    assert result["trials"][0]["effective_limits"]["temporal_risk"] == (
        0.01 if gains == [1, 1, 1] else 0.4)


def test_missing_file_and_unknown_action_preserve_rules(tmp_path):
    with pytest.warns(RuntimeWarning, match="Missing reflection"):
        result = run({"experience_path": str(tmp_path / "none"), "early_stop": True})
    assert result["budget"]["used"] == 1
    db = ReflectionExperience(library(tmp_path, cases([-1, -1, -1])))
    assert db.stop(CONTEXT, ["brightening", "denoising"], lambda task: [Tool()]) is None


def test_branch_uses_paired_gain(tmp_path):
    rows = cases([1, 1, 1])
    for row in rows:
        row["trials"][0].update(tool="repair", lookahead={
            "parent_tool": "gain", "repair_task": "denoising"})
    db = ReflectionExperience(library(tmp_path, rows))
    parent = {"tool": "gain", "task": "brightening", "reflection_state": CONTEXT,
              "effects": {"worsened": ["noise"]}}
    repair = Tool()
    repair.tool_name = "repair"
    choice = select_repair([([], parent)], lambda task: [Tool(), repair],
                           lambda category: "denoising", {}, db)
    assert choice[-1] is repair
    assert parent["repair_selection"]["prediction"]["gain_db"] == 1
