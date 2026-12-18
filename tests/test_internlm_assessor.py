"""Offline tests: actual tiny torch modules, no pretrained models or GPU."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest
import torch
from torch import nn
from baseline.agents.assessor import Assessor
from baseline.agents.internlm_quality import InternLMQualityModel, LocalInternLMBackend, motion_clips
from baseline.config import load_config
from baseline.orchestrator.loop import ThreeAgentLoop


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(12, 4)
        self.decoder = nn.Linear(4, 12)
        self.config = SimpleNamespace(max_position_embeddings=256)
        self.seen_labels = None

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, inputs_embeds, attention_mask, labels, **kwargs):
        # Causal accumulation ensures visual and motion tokens influence prediction.
        hidden = (inputs_embeds * attention_mask.unsqueeze(-1)).cumsum(1)
        loss = None
        if labels is not None:
            self.seen_labels = labels
            loss = nn.functional.cross_entropy(self.decoder(hidden[:, :-1]).reshape(-1, 12),
                                                labels[:, 1:].reshape(-1), ignore_index=-100)
        return SimpleNamespace(hidden_states=(hidden,), loss=loss)


class TinySpatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=3)

    def forward(self, pixel_values, **kwargs):
        return SimpleNamespace(last_hidden_state=pixel_values.mean((-1, -2)).unsqueeze(1))


class TinyMotion(nn.Module):
    def forward(self, pathways):
        return pathways[1].mean((2, 3, 4))


def tiny_model():
    torch.manual_seed(11)
    return InternLMQualityModel(TinyLM(), TinySpatial(), TinyMotion(), spatial_dim=3,
                               motion_dim=3, projector_hidden=5, regressor_hidden=5)


def test_sparse_rgb_and_complete_motion_input():
    frames = [np.full((4, 6, 3), [i, 20, 90], np.uint8) for i in range(11)]
    calls = []
    def predict(spatial, temporal, focus):
        calls.append((spatial, temporal, focus))
        return 73.5
    assessor = Assessor({"type": "internlm_local", "sample_frames": 3}, predictor=predict)
    assert assessor.evaluate(frames, sample_stride=8, focus="denoising") == "low"
    result = assessor.last_assessment
    assert result["spatial_frame_indices"] == [0, 5, 10]
    assert result["motion_frame_count"] == 11 and result["proxy"] is False
    assert result["raw_score"] == 73.5
    assert calls[0][0][1][0, 0].tolist() == [90, 20, 5]
    assert len(calls[0][1]) == 11 and calls[0][2] == "denoising"
    assert assessor.backend is None  # injected predictor never loads models


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "75", [75]])
def test_invalid_mos_clears_previous_assessment(value):
    assessor = Assessor({"type": "internlm_local"}, predictor=lambda *a: value)
    assessor.last_assessment = {"old": True}
    with pytest.raises(ValueError, match="finite scalar"):
        assessor.assess([np.zeros((4, 4, 3), np.uint8)])
    assert assessor.last_assessment is None


def test_regression_range_retains_raw_score():
    assessor = Assessor({"type": "internlm_local"}, predictor=lambda *a: 112.0)
    result = assessor.assess([np.zeros((4, 4, 3), np.uint8)])
    assert result["raw_score"] == 112 and result["quality_0_100"] == 100
    assert result["severity_is_quality_proxy"]


def test_slowfast_covers_tail_and_rgb_channels():
    frames = [np.full((4, 6, 3), [i, 20, 90], np.uint8) for i in range(7)]
    cfg = dict(motion_frames=4, slowfast_alpha=2, motion_size=4,
               motion_mean=[0, 0, 0], motion_std=[1, 1, 1])
    clips = list(motion_clips(frames, cfg))
    assert len(clips) == 2
    assert clips[0][0].shape == (1, 3, 2, 4, 4)
    assert clips[0][1].shape == (1, 3, 4, 4, 4)
    assert clips[-1][1][0, 0, :, 0, 0].tolist() == pytest.approx(np.array([4, 5, 6, 6]) / 255)
    assert clips[0][1][0, 2, 0, 0, 0].item() == pytest.approx(90 / 255)
    with pytest.raises(ValueError, match="divisible"):
        list(motion_clips(frames, {**cfg, "slowfast_alpha": 3}))


def test_regression_uses_pre_numeric_state_and_combined_loss():
    model = tiny_model()
    visual = model.encode_spatial(torch.ones(2, 3, 2, 2))
    motion = model.encode_motion([torch.ones(1, 3, 2, 2, 2)] * 2)
    ids = torch.tensor([[1, 2, 3, 4]])
    kwargs = dict(visual_tokens=visual, motion_tokens=motion, input_ids=ids,
                  attention_mask=torch.ones_like(ids), labels=torch.tensor([[-100, -100, 3, 4]]),
                  score_positions=torch.tensor([1]), mos=torch.tensor([55.0]))
    result = model(**kwargs)
    assert result["loss"].item() == pytest.approx((result["language_loss"] + result["quality_loss"]).item())
    assert model.language_model.seen_labels.tolist() == [[-100] * 5 + [3, 4]]
    # Future numeric tokens must not change the quality-regression state.
    changed = model(**{**kwargs, "input_ids": torch.tensor([[1, 2, 10, 11]])})
    assert torch.equal(result["scores"], changed["scores"])
    altered = model(**{**kwargs, "visual_tokens": visual * 0, "motion_tokens": motion * 0})
    assert not torch.equal(result["scores"], altered["scores"])
    result["loss"].backward()
    assert model.quality_head[0].weight.grad.abs().sum() > 0
    assert model.spatial_projector[0].weight.grad.abs().sum() > 0
    assert model.motion_projector[0].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="pre-numeric"):
        model(**{**kwargs, "score_positions": None})


def test_regression_checkpoint_requires_all_trained_modules():
    source, target = tiny_model(), tiny_model()
    state = source.regression_state_dict()
    target.load_regression_state_dict(state)
    with pytest.raises(ValueError, match="exactly"):
        target.load_regression_state_dict({"quality_head": state["quality_head"]})
    state["quality_head"]["0.weight"] = torch.ones(2, 2)
    with pytest.raises(RuntimeError, match="size mismatch"):
        target.load_regression_state_dict(state)


def test_local_loader_and_full_backend_prediction(tmp_path, monkeypatch):
    calls = []
    class Factory:
        def __init__(self, value): self.value = value
        def from_pretrained(self, path, **kwargs):
            calls.append((path, kwargs))
            assert kwargs["local_files_only"] is True
            return self.value
    class Processor:
        def __call__(self, images, **kwargs):
            return {"pixel_values": torch.tensor(np.stack(images)).permute(0, 3, 1, 2).float() / 255}
    class Tokenizer:
        def __call__(self, text, **kwargs):
            assert text.endswith("The quality score is") and "denoising" in text
            return {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2, dtype=torch.long)}
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=Factory(TinyLM()), AutoTokenizer=Factory(Tokenizer()),
        AutoImageProcessor=Factory(Processor()), CLIPVisionModel=Factory(TinySpatial()),
        AutoModel=Factory(TinySpatial())))
    (tmp_path / "lm").mkdir()
    (tmp_path / "vision").mkdir()
    script = torch.jit.trace(TinyMotion(), ([torch.ones(1, 3, 2, 4, 4)] * 2,))
    script.save(str(tmp_path / "slowfast.ts"))
    model = tiny_model()
    torch.save(model.regression_state_dict(), tmp_path / "regression.pt")
    cfg = dict(model_path=str(tmp_path / "lm"), spatial_model_path=str(tmp_path / "vision"),
               motion_model_path=str(tmp_path / "slowfast.ts"), regression_checkpoint=str(tmp_path / "regression.pt"),
               motion_dim=3, projector_hidden=5, regressor_hidden=5, device="cpu", dtype="float32",
               motion_frames=4, slowfast_alpha=2, motion_size=4)
    backend = LocalInternLMBackend(cfg)
    frames = [np.full((4, 4, 3), 45, np.uint8)] * 7
    assert np.isfinite(backend.predict(frames[:2], frames, "denoising"))
    assert len(calls) == 4
    calls.clear()
    with pytest.raises(FileNotFoundError, match="regression_checkpoint"):
        LocalInternLMBackend({**cfg, "regression_checkpoint": str(tmp_path / "missing")})
    assert calls == []  # no large model allocation before all assets are present


def test_config_resolves_all_assessor_assets():
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/baseline_p0.yaml")
    assessor = cfg["agents"]["assessor"]
    assert assessor["type"] == "internlm_local"
    for key in ("model_path", "spatial_model_path", "motion_model_path", "regression_checkpoint"):
        assert Path(assessor[key]).is_absolute()


def test_reflection_ranks_mos_then_identifier_decides():
    frames = [np.zeros((4, 4, 3), np.uint8)]
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/baseline_p0.yaml")
    class Identifier:
        def __init__(self): self.calls = 0
        def evaluate(self, frames, **kwargs):
            self.calls += 1
            # Reject the first candidate examined, accept the second.
            return [[("noise", "high" if self.calls == 1 else "none")]]
    class Scorer:
        def assess(self, frames, **kwargs): return {"raw_score": float(frames[0][0, 0, 0])}
    class Tool:
        def __init__(self, name, score): self.tool_name, self.score = name, score
        def run(self, frames): return [np.full_like(frame, self.score) for frame in frames]
    loop = ThreeAgentLoop(cfg, identifier=Identifier(), router=object(), assessor=Scorer(), toolbox={})
    tools = [Tool("weak", 90), Tool("best", 95)]
    # Ranking is still the Assessor's: the higher MOS is tried first.
    output, accepted, trials = loop._execute_quality_candidates(frames, tools, "denoising", 8, 1, set(), 0)
    assert [t["tool"] for t in trials] == ["weak", "best"]
    assert trials[1]["rank"] == 1
    # The top-ranked candidate failed the Identifier, so the next one is
    # verified too instead of abandoning the round. Here it passes.
    assert accepted and output[0][0, 0, 0] == 90
    assert [t["status"] for t in trials] == ["accepted", "rejected"]
    assert all(t["verification"] == "identifier" for t in trials)
    assert all(t["selected"] == (t["status"] == "accepted") for t in trials)


def test_reflection_all_candidates_rejected_still_returns_the_top_ranked():
    """When nothing passes, the caller gets the best-scoring output, not None.

    ``accepted`` is False either way; the output is returned so the recovery
    logic can compare it against the snapshot instead of silently discarding
    every tool result.
    """
    frames = [np.zeros((4, 4, 3), np.uint8)]
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/baseline_p0.yaml")

    class Identifier:
        def evaluate(self, frames, **kwargs):
            return [[("noise", "high")]]

    class Scorer:
        def assess(self, frames, **kwargs):
            return {"raw_score": float(frames[0][0, 0, 0])}

    class Tool:
        def __init__(self, name, score):
            self.tool_name, self.score = name, score

        def run(self, frames):
            return [np.full_like(frame, self.score) for frame in frames]

    loop = ThreeAgentLoop(cfg, identifier=Identifier(), router=object(),
                          assessor=Scorer(), toolbox={})
    output, accepted, trials = loop._execute_quality_candidates(
        frames, [Tool("weak", 90), Tool("best", 95)], "denoising", 8, 1, set(), 0)
    assert not accepted
    assert output[0][0, 0, 0] == 95
    assert [t["status"] for t in trials] == ["rejected", "rejected"]
    assert not any(t.get("selected") for t in trials)


@pytest.mark.parametrize("kind", ["internlm_local", "finevq_local"])
def test_reflection_internlm_integration(tmp_path, kind):
    from baseline.media import write_frames
    source = tmp_path / "source"
    write_frames(source, [np.full((16, 24, 3), 20, np.uint8)] * 3, 8)
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/baseline_p0.yaml")
    cfg["agents"]["assessor"]["type"] = kind
    cfg["agents"]["router"].update(type="offline", execution_mode="reflection",
                                    with_rollback=True, with_reschedule=False)
    class Identifier:
        def __init__(self): self.calls = 0
        def evaluate(self, frames, **kwargs):
            self.calls += 1
            return [[("dark", "high" if self.calls == 1 else "none")]]
    class Tool:
        def __init__(self, name, delta): self.tool_name, self.delta = name, delta
        def run(self, frames): return [frame + self.delta for frame in frames]
    assessor = Assessor({"type": kind}, predictor=lambda spatial, *_: float(spatial[0].mean()))
    identifier = Identifier()
    loop = ThreeAgentLoop(cfg, identifier=identifier, assessor=assessor,
                          toolbox={"brightening": [Tool("weak", 10), Tool("best", 30)]})
    loop.run(source, tmp_path / "out")
    assert loop.last_summary["status"] == "complete" and identifier.calls == 2
    assert [t["status"] for t in loop.last_summary["trials"]] == ["scored", "accepted"]
    # MOS 50 maps to medium; Identifier can still confirm the restoration succeeded.
    assert loop.last_summary["trials"][-1]["assessment"]["severity"] == "medium"
    assert loop.last_summary["trials"][-1]["severity"] == "none"
