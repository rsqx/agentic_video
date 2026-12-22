"""CPU-only validation for frozen innovation-3 ablation designs."""
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs/ablations/innovation3"
SPEC = importlib.util.spec_from_file_location(
    "run_innovation3_ablation", ROOT / "scripts/run/run_innovation3_ablation.py")
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def test_all_generated_configs_are_loadable_and_groups_change_only_named_modules():
    from baseline.config import load_config
    from baseline.orchestrator.reflection import resolve_policy

    suite = yaml.safe_load((CONFIG_DIR / "v4.yaml").read_text())
    assert len(list(CONFIG_DIR.glob("*_*.yaml"))) == 16
    for suite_name, block in suite["suites"].items():
        policies = {}
        tools = {}
        for group in block["groups"]:
            path = CONFIG_DIR / f"{suite_name}_{group}.yaml"
            cfg = load_config(path)
            policy = resolve_policy(cfg["orchestrator"])
            policies[group] = policy
            tools[group] = cfg["toolbox"]["image_tools"]
            meta = cfg["innovation3_experiment"]
            assert meta["group"] == group and meta["suite"] == suite_name
            assert meta["max_tool_calls_per_window"] == suite["budget_per_window"] == 5
            assert meta["window_frames"] == suite["window_frames"] == 10
            assert cfg["agents"]["router"]["execution_mode"] == "reflection"
            assert cfg["agents"]["router"]["with_rollback"] is True
            assert all(names for names in tools[group].values())
        for a, b, changed in block["contrasts"]:
            assert a in policies and b in policies
            assert set(changed).issubset(set(block["modules"]))
        assert len({json.dumps(value, sort_keys=True) for value in tools.values()}) == 1
        for a, b, changed in block["contrasts"]:
            left = {k: v for k, v in policies[a].items() if k != "experience_path"}
            right = {k: v for k, v in policies[b].items() if k != "experience_path"}
            assert left != right or suite_name == "feedback"
            if set(changed) == {"prior"}:
                assert policies[b]["experience_path"].endswith("experience/library.json")
            if suite_name == "feedback" and b == "F1":
                assert policies[b]["failure_feedback"] is True
    config = yaml.safe_load((CONFIG_DIR / "main_R0.yaml").read_text())
    assert config["innovation3_experiment"]["seed"] == 0


def test_cpu_plan_is_paired_and_experience_reports_small_subset():
    suite = yaml.safe_load((CONFIG_DIR / "v4.yaml").read_text())
    selected = RUNNER.windows(suite, 96, "main")
    main = RUNNER.plan(suite, selected, "main")["main"]
    assert main["window_count"] == 96
    assert main["source_count"] == 24
    assert set(main["distribution"]["sources"].values()) == {4}
    assert main["budget_per_window"] == 5
    assert len(main["contrasts"]) == 10

    pairs = RUNNER.windows(suite, 96, "experience")
    experience = RUNNER.plan(suite, pairs, "experience")["experience"]
    assert experience["window_count"] == 14
    assert experience["source_count"] == 12
    assert set(experience["distribution"]["operations"]) == {"blur+noise"}
    assert experience["groups"] == ["E0", "E1", "E2"]
    feedback = RUNNER.plan(suite, selected, "feedback")["feedback"]
    assert feedback["paired_window_ids"] == main["paired_window_ids"]
    assert feedback["budget_per_window"] == main["budget_per_window"]


def test_contrasts_are_calculated_on_matched_windows(tmp_path):
    records = {
        "R0": [{"id": "x", "window": [0, 10], "quality": {"psnr": 20., "ssim": .5},
                "tool_calls": 2, "tool_seconds": 1.}],
        "R1": [{"id": "x", "window": [0, 10], "quality": {"psnr": 21., "ssim": .6},
                "tool_calls": 3, "tool_seconds": 1.2}],
    }
    for name, rows in records.items():
        folder = tmp_path / name
        folder.mkdir()
        (folder / "windows.json").write_text(json.dumps(rows))
    result = RUNNER.contrast_report(tmp_path, {}, [("R0", "R1", ("gate",))])[0]
    assert result["paired_windows"] == 1
    assert result["mean_delta_psnr_db"] == 1
    assert result["mean_delta_ssim"] == pytest.approx(.1)
    assert result["mean_delta_tool_calls"] == 1
    assert result["mean_delta_tool_seconds"] == pytest.approx(.2)
