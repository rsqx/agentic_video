"""Validation-only gains, fallback and actual engineering reflection decisions."""
import json
from pathlib import Path

import numpy as np
import pytest

from baseline.config import load_config
from baseline.orchestrator.budget import ToolBudget
from baseline.orchestrator.factory import build_loop
from baseline.orchestrator.reflection.experience import (
    ReflectionExperience,
    extract,
    state,
)
from baseline.orchestrator.reflection.lookahead import select_repair

LEVELS = ["none", "low", "medium", "high"]
CONTEXT = state([[("dark", "high"), ("noise", "none")]], LEVELS, [])


def cases(gains):
    return [{"id": f"clip-{i}", "source_id": str(i), "split": "val",
             "trials": [{"tool": "gain", "task": "brightening", "round": 1,
                         "reflection_state": CONTEXT, "status": "rejected", "retained": False,
                         "risk": {"status": "measured", "temporal_risk": 0.01,
                                  "source_motion": 0., "alignment_coverage": 1.},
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


def test_forecast_only_charges_affordable_pairs_and_unknowns_abstain(tmp_path):
    rows = cases([-1] * 3)
    for row in rows:
        row["trials"].append(dict(row["trials"][0], tool="repair",
                                  marginal_delta={"psnr": 0.3},
                                  lookahead={"parent_tool": "gain", "repair_task": "denoising"}))
    policy = library(tmp_path, rows)
    repair = Tool()
    repair.tool_name = "repair"
    tools = {"brightening": [Tool()], "denoising": [repair]}

    def decision(cost, budget):
        db = ReflectionExperience(dict(policy, call_cost_db=cost))
        return db.forecast(CONTEXT, ["brightening"], tools.get, remaining=budget,
                           task_for={"noise": "denoising", "dark": "brightening"}.get)["decision"]

    assert decision(0.1, 2) == "continue"
    assert decision(0.1, 1) == "stop"
    assert decision(0.2, 2) == "stop"
    assert decision(0.1, 0) == "abstain"
    repair.tool_name = "unseen"
    assert decision(0.1, 2) == "abstain"


def test_risk_penalty_and_different_motion_regime(tmp_path):
    policy = library(tmp_path, cases([1, 1, 1]))
    db = ReflectionExperience(dict(policy, risk_limits={"temporal_risk": 0.005}, risk_cost_db=2))
    prediction = db.predict(CONTEXT, "brightening", "gain")
    assert prediction["net_db"] == -1 and prediction["risk_rate"] == 1
    trial = {"task": "brightening", "tool": "gain", "risk": {"source_motion": 0.2}}
    assert db.limits(CONTEXT, trial, {"temporal_risk": 0.5}) == {"temporal_risk": 0.5}


def test_cli_round_trip_and_invalid_state(tmp_path):
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    report, output = tmp_path / "oracle.json", tmp_path / "library.json"
    rows = cases([-1, -1, -1])
    report.write_text(json.dumps({"cases": rows}))
    subprocess.run([sys.executable, "-B", str(root / "scripts/eval/build_reflection_experience.py"),
                    str(report), "--output", str(output)], check=True)
    result = run({"experience_path": str(output), "early_stop": True})
    assert result["state_transitions"][0]["reason"] == "predicted_low_gain"
    rows[0]["trials"][0]["reflection_state"] = dict(CONTEXT, severity={"noise": -1})
    with pytest.raises(ValueError, match="invalid reflection state"):
        extract(rows)


def evaluate_rows(rows, **kwargs):
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts/eval/eval_reflection_experience.py"
    spec = importlib.util.spec_from_file_location("eval_reflection_experience", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.evaluate(extract(rows), **kwargs)


def test_source_holdout_excludes_every_view_and_reports_empty_metrics():
    rows = cases([1, 1, 1, 1])
    rows[-1]["source_group"] = "0"
    result = evaluate_rows(rows)
    assert result["source_count"] == 3
    assert result["overall"]["coverage"] == 0
    assert result["overall"]["gain_mae_db"] is None
    assert result["overall"]["fallback_rate"] == 1
    assert result["overall"]["false_stop_rate"] is None
    with pytest.raises(ValueError, match="two independent"):
        evaluate_rows(rows[:1])


def test_source_holdout_false_stop_missed_gain_and_risk_gate(tmp_path):
    import subprocess
    import sys

    rows = cases([-1, -1, -1, 2])
    rows[-1]["trials"][0]["risk"]["temporal_risk"] = 0.2
    data = library(tmp_path, rows)
    out = tmp_path / "report.json"
    script = Path(__file__).resolve().parents[1] / "scripts/eval/eval_reflection_experience.py"
    subprocess.run([sys.executable, "-B", str(script), data["experience_path"], "--output",
                    str(out), "--risk-limits", '{"temporal_risk": 0.1}', "--adaptive",
                    "--call-cost-db", "0.25"], check=True)
    report = json.loads(out.read_text())
    result = report["overall"]
    assert result["coverage"] == 1 and result["gain_mae_db"] == 1.5
    assert result["sign_accuracy"] == 0.75 and result["fallback_rate"] == 0.75
    assert result["false_stop_rate"] == 1 and result["missed_gain_db"] == 1.75
    assert result["risk_miss_rate"] == result["false_reject_rate"] == 1
    assert report["by_source"]["3"]["counts"]["false_stops"] == 1


def test_joint_and_marginal_decisions_are_separate_and_incomplete_windows_excluded():
    rows = cases([-1] * 4)
    rows[0]["complete"] = False
    for row in rows:
        root = row["trials"][0]
        row["trials"].append(dict(
            root, status="explored", round=2, tool="repair", task="denoising",
            reflection_state=dict(CONTEXT, history=["gain"]), marginal_delta={"psnr": 2},
            branch={"task": "brightening", "reflection_state": CONTEXT, "parent_tool": "gain",
                        "risk": root["risk"], "marginal_delta": {"psnr": 1}}))
    result = evaluate_rows(rows)["overall"]
    assert result["counts"]["actions"] == 12
    assert result["counts"]["incomplete_decisions"] == 2
    assert result["counts"]["decisions"] == result["counts"]["continue"] == 6
    assert result["false_stop_rate"] is None
    assert result["missed_gain_db"] == 0
