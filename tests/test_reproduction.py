"""CPU-only P0 provenance and P1 execution regressions; no GPU evidence implied."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pytest
import yaml
from baseline.config import load_config
from baseline.experiments import aggregate, run_experiments
from baseline.reproduction import fingerprint, verify, acceptance
from baseline.tools.local import LocalTool
from baseline.tools.video_models import interpolation_factor, run_video_worker, probe_video_model
from baseline.media import read_media, write_frames
from baseline.orchestrator.loop import ThreeAgentLoop

ROOT = Path(__file__).resolve().parents[1]


def test_fingerprint_detects_content_change_even_same_size(tmp_path):
    p = tmp_path / "asset"
    p.write_bytes(b"abc")
    frozen = {"files": [fingerprint(p)], "weight_freeze": "full_sha256"}
    assert verify(frozen)["ok"]
    p.write_bytes(b"xyz")
    assert not verify(frozen)["ok"]
    p.unlink()
    assert not verify(frozen)["ok"]


@pytest.mark.parametrize("fps,factor", [(6, 4), (12, 2), (3, 8)])
def test_target_fps_resolves_frame_count(fps, factor):
    cfg = {"target_fps": 24}
    assert interpolation_factor(cfg, fps) == factor
    assert LocalTool("gimmvfi_r_arb", cfg).expected_frame_count(5, fps=fps) == 4*factor+1
    assert cfg == {"target_fps": 24}


@pytest.mark.parametrize("fps", [None, 0, True, float("nan"), 24, 30, 10])
def test_target_fps_rejects_unsupported_ratio(fps):
    with pytest.raises(ValueError):
        interpolation_factor({"target_fps": 24}, fps)


def test_worker_and_probe_use_real_fps_without_mutating_config(tmp_path, monkeypatch):
    from baseline.tools import video_models
    calls = []
    def restore(name, cfg, frames):
        factor = interpolation_factor(cfg)
        calls.append(factor)
        return [f.copy() for f in frames[:-1] for _ in range(factor)] + [frames[-1].copy()]
    monkeypatch.setattr(video_models, "restore_video", restore)
    cfg = {"target_fps": 24, "probe_size": 8}
    result = probe_video_model("gimmvfi_r_arb", cfg)
    assert calls == [4] and result["fps"] == 24 and result["frames"] == 5
    assert cfg == {"target_fps": 24, "probe_size": 8}


def test_video8_uses_video_candidates_not_image_proxy():
    cfg = load_config(ROOT / "configs/baseline_p0.yaml")
    video, image = [object()], [object()]
    loop = ThreeAgentLoop(cfg, identifier=object(), assessor=object(), toolbox={
        "denoising": image, "video_denoising": video,
        "brightening": image, "low_light_enhancement": video})
    assert loop._candidates("denoising") is video
    assert loop._candidates("brightening") is video
    loop.cfg["agents"]["identifier"]["schema"] = "legacy_image8"
    assert loop._candidates("denoising") is image


def test_backend_selection_survives_experiment_config(tmp_path):
    from baseline.experiments import experiment_config
    cfg = load_config(ROOT / "configs/baseline_p0.yaml", backend="glm")
    exported = experiment_config(cfg, "reflection")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(exported))
    restored = load_config(path)
    assert restored["selected_llm_backend"] == "glm"
    assert restored["llm_cfg"]["CUSTOM"]["MODEL"] == cfg["llm_cfg"]["CUSTOM"]["MODEL"]
    assert "llm_cfg" not in exported


def test_incomplete_scores_have_separate_completion_denominator():
    rows = [{"variant": "reflection", "status": status, "no_op": no_op,
             "output_metrics": {"metrics": {"psnr": score}}}
            for status, score, no_op in [("complete", 30, True), ("incomplete", 10, False), ("error", 0, False)]]
    report = aggregate(rows)["variants"]["reflection"]
    assert report["metrics"]["psnr"] == 40/3
    assert report["complete_metrics"]["psnr"] == 30
    assert report["complete_videos"] == 1 and report["no_op_videos"] == 1
    assert not acceptance(rows)["execution_evidence_complete"]


def test_cli_preserves_assessor_when_overlay_omitted(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("run_exp", ROOT / "scripts/run/run_experiments.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    seen = {}
    def load(*args, **kwargs):
        seen.update(kwargs)
        return load_config(ROOT / "configs/baseline_p0.yaml")
    monkeypatch.setattr(module, "fingerprint", lambda _: {"sha256": "test-digest"})
    monkeypatch.setattr(module, "load_config", load)
    monkeypatch.setattr(module, "load_manifest", lambda _: [{"id": "sample"}])
    monkeypatch.setattr(sys, "argv", ["run_experiments.py", "--manifest", "unused", "--output", str(tmp_path), "--plan-only"])
    assert module.main() == 0
    assert seen["assessor_path"] is None


def test_batch_retains_initialization_error_and_writes_acceptance(tmp_path):
    source = tmp_path / "frames"
    write_frames(source, [np.zeros((8, 8, 3), np.uint8)]*2, 24)
    def runner(command, log, timeout):
        out = Path(command[command.index("--output")+1]) / source.stem
        out.mkdir()
        (out / "summary.json").write_text(json.dumps({"status": "error", "trials": [],
            "error_type": "ValueError", "error": "specific model problem"}))
        return 1
    cfg = load_config(ROOT / "configs/baseline_p0.yaml")
    output = tmp_path / "run"
    records = run_experiments(cfg, [{"id": "sample", "input": str(source), "gt": str(source)}], output,
                              variants=["reflection"], command_runner=runner, evaluate_input=False)
    assert "specific model problem" in records[0]["error"]
    assert (output / "execution_acceptance.json").exists()


def test_freeze_excludes_credentials_and_checks_input_content(tmp_path):
    from baseline.reproduction import freeze
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/llm.yaml").write_text("secret-value")
    (tmp_path / "configs/run.yaml").write_text("public config")
    video = tmp_path / "frames"
    write_frames(video, [np.zeros((8, 8, 3), np.uint8)]*2, 24)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("[]")
    cfg = {"agents": {"identifier": {}, "assessor": {}}, "llm_cfg": {"API_KEY": "secret-value"},
           "toolbox": {"image_tools": {}, "models": {}}}
    frozen = freeze(cfg, [{"input": str(video), "gt": str(video)}], tmp_path, manifest=manifest, hash_assets=True)
    assert "secret-value" not in json.dumps(frozen)
    assert all(not r["path"].endswith("llm.yaml") for r in frozen["files"])
    assert verify(frozen)["ok"]
    (video / "000000.png").write_bytes(b"changed")
    # Change one of the actual PNG assets rather than adding a new file.
    image = next(Path(r["path"]) for r in frozen["files"] if r["path"].endswith(".png"))
    image.write_bytes(b"changed")
    assert not verify(frozen)["ok"]


def test_missing_candidates_allow_other_pending_task_then_remain_incomplete(tmp_path):
    source = tmp_path / "frames"
    write_frames(source, [np.zeros((8, 8, 3), np.uint8)]*2, 24)
    cfg = load_config(ROOT / "configs/baseline_p0.yaml")
    cfg["agents"]["identifier"].update(type="stub", stub_degradations=[["noise", "high"], ["dark", "high"]])
    cfg["agents"]["router"].update(type="offline", execution_mode="reflection", with_retrieval=False,
                                   with_rollback=True, with_reschedule=True)
    cfg["agents"]["assessor"]["type"] = "stub"
    cfg["inference"]["save_lossless"] = True
    class Judge:
        def evaluate(self, *args, **kwargs): return "none"
    class Tool:
        tool_name = "light"
        def run(self, frames): return [f+10 for f in frames]
    loop = ThreeAgentLoop(cfg, assessor=Judge(), toolbox={"brightening": [Tool()]})
    loop.run(source, tmp_path / "out")
    report = loop.last_summary
    assert report["status"] == "incomplete" and report["pending_tasks"] == ["denoising"]
    assert report["completed_tasks"] == ["brightening"]
    assert any(t["action"] == "rescheduled" for t in report["state_transitions"])
    frames, fps = read_media(report["lossless_output"])
    assert fps == 24 and frames[0].mean() == 10


def test_acceptance_does_not_confuse_two_tasks_with_two_candidates():
    trials = [{"round": i, "task": task, "assessment": {"raw_score": 10},
               "status": "accepted", "verification": "identifier"}
              for i, task in enumerate(("denoising", "brightening"), 1)]
    row = {"mode": "model_agents", "status": "complete", "output_metrics": {}, "trials": trials,
           "state_transitions": [{"action": "rollback"}]}
    result = acceptance([row])
    assert not result["execution_evidence_complete"]
    assert "No task in one round scored multiple candidates" in result["reasons"]
    row["trials"] = [trials[0], {**trials[0], "tool": "another"}]
    assert acceptance([row])["execution_evidence_complete"]
