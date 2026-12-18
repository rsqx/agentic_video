"""Non-training regression checks for exported overlays, reports and local workers."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import yaml

from baseline.agents.identifier import Identifier, VIDEO_DEGRADATIONS
from baseline.config import load_config
from baseline.media import read_media, write_frames
from baseline.orchestrator.loop import ThreeAgentLoop
from baseline.tools.local import LocalTool, infer_frames, load_model

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def evaluation_files(tmp_path):
    video = tmp_path / "frames"
    write_frames(video, [np.full((16, 24, 3), 20, np.uint8)] * 3, 24)
    labels = dict.fromkeys(VIDEO_DEGRADATIONS, "none")
    def row(index, source):
        return dict(id=str(index), source_id=source, source_group=source,
                    source_sha256=source, source_video=str(tmp_path / source),
                    video=str(video), fps=24, labels=labels)
    # Separate paths and provenance for the train/evaluation isolation check.
    train_video = tmp_path / "train-frames"
    write_frames(train_video, [np.zeros((16, 24, 3), np.uint8)] * 3, 24)
    train = tmp_path / "train.jsonl"
    train.write_text(json.dumps({**row(0, "train-source"), "video": str(train_video)}) + "\n")
    test = tmp_path / "test.jsonl"
    test.write_text("".join(json.dumps(row(i, "test-source")) + "\n" for i in (1, 2)))
    config = tmp_path / "identifier.yaml"
    config.write_text(yaml.safe_dump({"project_root": str(tmp_path), "identifier": {
        "type": "qwen_vl_local", "schema": "video8", "lora_path": "adapter"}}))
    spec = importlib.util.spec_from_file_location("evaluate_identifier_cli", ROOT / "scripts/eval/evaluate_identifier.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, config, train, test, labels


@pytest.mark.parametrize("training_smoke,limit,expected", [
    (True, None, True), (False, None, False), (False, 1, True),
    (None, None, False), (None, 1, True),
])
def test_evaluation_cli_preserves_provenance_without_training(
        evaluation_files, tmp_path, monkeypatch, training_smoke, limit, expected):
    module, config, train, test, labels = evaluation_files
    metadata = {"train_manifest": str(train)}
    if training_smoke is not None:
        metadata["smoke_run"] = training_smoke
    (tmp_path / "training.json").write_text(json.dumps(metadata))
    from baseline.agents import identifier as identifier_module
    monkeypatch.setattr(identifier_module, "Identifier", lambda cfg: Identifier(
        cfg, predictor=lambda *_: json.dumps(labels)))
    output = tmp_path / "report"
    args = ["evaluate_identifier.py", "--config", str(config), "--manifest", str(test),
            "--output", str(output)]
    if limit is not None:
        args += ["--max-samples", str(limit)]
    monkeypatch.setattr(sys, "argv", args)
    module.main()
    report = json.loads((output / "metrics.json").read_text())
    assert report["smoke_run"] is expected
    assert report["training_smoke_run"] is training_smoke
    assert report["evaluation_subset"] is (limit is not None)
    assert report["source_isolation_checked"] is True
    assert report["samples"] == (limit or 2)
    assert report["exact_match"] == 1
    assert len((output / "predictions.jsonl").read_text().splitlines()) == report["samples"]


@pytest.mark.parametrize("limit", [0, -1])
def test_evaluation_rejects_nonpositive_subset_before_loading(evaluation_files, tmp_path, monkeypatch, limit):
    module, config, train, test, _ = evaluation_files
    monkeypatch.setattr(sys, "argv", ["evaluate_identifier.py", "--config", str(config),
        "--manifest", str(test), "--train-manifest", str(train),
        "--output", str(tmp_path / "report"), "--max-samples", str(limit)])
    from baseline.agents import identifier as identifier_module
    monkeypatch.setattr(identifier_module, "Identifier", lambda *_: pytest.fail("Model must not load"))
    with pytest.raises(ValueError, match="max_samples"):
        module.main()
    assert not (tmp_path / "report").exists()


@pytest.mark.parametrize("mode", ["linear", "reflection", "mos"])
@pytest.mark.parametrize("accepted", [True, False])
def test_exported_identifier_overlay_runs_without_severity_levels(tmp_path, mode, accepted):
    overlay = tmp_path / "identifier.yaml"
    overlay.write_text(yaml.safe_dump({"identifier": {
        "type": "qwen_vl_local", "schema": "video8", "sample_stride": 1}}))
    cfg = load_config(ROOT / "configs/baseline_p0.yaml", identifier_path=overlay)
    assert "severity_levels" not in cfg["agents"]["identifier"]
    cfg["agents"]["router"].update(type="offline", execution_mode="linear" if mode == "linear" else "reflection",
        with_rollback=mode != "linear", with_retrieval=False, with_reschedule=False)
    cfg["agents"]["assessor"]["type"] = "finevq_local" if mode == "mos" else "stub"
    def predict(video, prompt):
        level = "none" if accepted and video.frames.mean() > 40 else "high"
        return json.dumps({**dict.fromkeys(VIDEO_DEGRADATIONS, "none"), "noise": level})
    identifier = Identifier(cfg["agents"]["identifier"], predictor=predict)
    class Scorer:
        def evaluate(self, *args, **kwargs): return "none" if accepted else "high"
        def assess(self, *args, **kwargs): return {"raw_score": 90.}
    class Tool:
        tool_name = "candidate"
        def run(self, frames): return [frame + 30 for frame in frames]
    frames = [np.full((16, 24, 3), 20, np.uint8)] * 3
    source = tmp_path / "source"
    write_frames(source, frames, 24)
    loop = ThreeAgentLoop(cfg, identifier=identifier, assessor=Scorer(), toolbox={"denoising": [Tool()]})
    loop.run(source, tmp_path / "out")
    summary = loop.last_summary
    assert summary["initial_plan"] == ["denoising"]
    assert summary["trials"][0]["status"] == ("executed" if mode == "linear" else "accepted" if accepted else "rejected")
    assert summary["status"] == ("complete" if mode == "linear" or accepted else "incomplete")
    output, fps = read_media(summary["lossless_output"])
    assert fps == 24 and len(output) == 3
    if mode == "linear" or accepted:
        # Linear mode never gated acceptance; an accepted round keeps the tool's
        # output.
        assert np.array_equal(output[0], frames[0] + 30)
    else:
        # A rejected round keeps the snapshot unless the candidate measurably
        # beats it. This Scorer reports no band for the snapshot, so the gain is
        # unknown and the reliable state wins. The tool still ran -- that is
        # recorded in the trial -- but its output did not replace the video.
        assert np.array_equal(output[0], frames[0])
        assert summary["state_transitions"][0]["action"] == "rollback"


def test_explicit_custom_severity_order_is_preserved(tmp_path):
    cfg = load_config(ROOT / "configs/baseline_p0.yaml")
    cfg["agents"]["identifier"]["severity_levels"] = ["none", "trace", "action", "bad", "worst"]
    cfg["agents"]["router"].update(type="offline")
    loop = ThreeAgentLoop(cfg, identifier=object(), assessor=object(), toolbox={})
    assert loop._eval_to_agenda(loop._aggregate_eval([[("noise", "action"), ("dark", "trace")]])) == ["denoising"]
    assert loop._verification_severity([[("noise", "none")], [("noise", "bad")]], "denoising") == "bad"
    with pytest.raises(ValueError, match="Unknown severity"):
        loop._aggregate_eval([[("noise", "high")]])


@pytest.fixture
def local_architecture(tmp_path):
    # External-style model with a late-registered query codebook, as in RQLLIE.
    architecture = tmp_path / "network.py"
    architecture.write_text('''import torch
from torch import nn
class Network(nn.Module):
    def __init__(self, stage, depth):
        super().__init__()
        assert stage == 2
        self.depth = depth
        self.bias = nn.Parameter(torch.zeros(3))
    def set_query_codebook(self):
        self.query = nn.Parameter(torch.zeros(self.depth, 3))
    def forward(self, x):
        if self.bias[0] < 0:
            raise RuntimeError("deliberate forward failure")
        return x + self.query.mean(0)[None, :, None, None], None
''')
    return architecture


@pytest.mark.parametrize("name", ["rqllie_lolv1", "rqllie_lolv2_real", "rqllie_lolv2_syn"])
def test_rqllie_strict_late_codebook_loading_and_lossless_worker(tmp_path, local_architecture, name):
    cfg = load_config(ROOT / "configs/baseline_p0.yaml")["toolbox"]["models"][name].copy()
    checkpoint = tmp_path / "weights.pt"
    depth = cfg["model_kwargs"]["depth"]
    torch.save({"module.bias": torch.zeros(3), "module.query": torch.zeros(depth, 3)}, checkpoint)
    cfg.update(repo=str(tmp_path), architecture=local_architecture.name, checkpoint=str(checkpoint),
               python=sys.executable, device="cpu")
    model = load_model(name, cfg)
    assert model.query.shape == (depth, 3) and not model.training
    tool = LocalTool(name, cfg)
    assert tool.probe()["status"] == "available"
    frames = [np.full((9, 11, 3), color, np.uint8) for color in ([10, 80, 180], [30, 100, 200])]
    assert all(np.array_equal(a, b) for a, b in zip(tool.run(frames, fps=7.5), frames))
    torch.save({"bias": torch.zeros(3)}, checkpoint)
    with pytest.raises(RuntimeError, match="query"):
        load_model(name, cfg)
    torch.save({"bias": torch.zeros(3), "query": torch.zeros(depth + 1, 3)}, checkpoint)
    with pytest.raises(RuntimeError, match="size mismatch"):
        load_model(name, cfg)
    torch.save({"bias": torch.zeros(3), "query": torch.zeros(depth, 3), "extra": torch.zeros(1)}, checkpoint)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        load_model(name, cfg)


def test_generic_probe_rejects_forward_failure(tmp_path, local_architecture):
    checkpoint = tmp_path / "weights.pt"
    torch.save({"bias": -torch.ones(3), "query": torch.zeros(6, 3)}, checkpoint)
    cfg = dict(repo=str(tmp_path), architecture=local_architecture.name, class_name="Network",
               model_kwargs=dict(stage=2, depth=6), checkpoint=str(checkpoint), python=sys.executable, device="cpu")
    report = LocalTool("rqllie_test", cfg).probe()
    assert report["status"] == "unavailable" and "deliberate forward failure" in report["reason"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_generic_inference_rejects_nonfinite_pixels(value):
    class Model(torch.nn.Module):
        def forward(self, x):
            output = x.clone()
            output[0, 0, 0, 0] = value
            return output
    with pytest.raises(ValueError, match="nonfinite pixels"):
        infer_frames("rqllie_test", dict(device="cpu"), Model(), [np.zeros((9, 11, 3), np.uint8)])
