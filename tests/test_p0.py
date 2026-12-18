import json
from pathlib import Path
import numpy as np
import pytest
from baseline.agents.identifier import Identifier, DEGRADATIONS, LEVELS
from baseline.agents.assessor import Assessor
from baseline.config import load_config
from baseline.data.degradations import SINGLES, COMPOSITES, synthesize
from baseline.evaluation import evaluate_frames, METRICS, FULL_REFERENCE
from baseline.iqa import quality_band, quality_to_severity
from baseline.media import read_media, write_frames
from baseline.orchestrator.loop import ThreeAgentLoop
from baseline.tools import load_toolbox


@pytest.fixture
def frames():
    rng = np.random.default_rng(4)
    return [rng.integers(0, 256, (32, 48, 3), dtype=np.uint8) for _ in range(3)]


def test_qwen_rgb_sampling_and_complete_schema(frames):
    calls = []
    response = {name: "none" for name in DEGRADATIONS}
    response["noise"] = "high"
    def predict(image, prompt):
        calls.append(np.array(image))
        assert "low resolution" in prompt
        return "```json\n" + json.dumps(response) + "\n```"
    model = Identifier({"type": "qwen_vl_local"}, predictor=predict)
    result = model.evaluate(frames, sample_stride=2)
    assert len(calls) == len(result) == 2
    assert np.array_equal(calls[0], frames[0][:, :, ::-1])
    assert dict(result[0])["noise"] == "high"
    assert len(result[0]) == 8


def test_qwen_rejects_incomplete_or_invalid_severity(frames):
    model = Identifier({"type": "qwen_vl_local", "max_parse_attempts": 2}, predictor=lambda *a: '{}')
    with pytest.raises(ValueError, match="after retries"):
        model.evaluate(frames)
    values = dict.fromkeys(DEGRADATIONS, "catastrophic")
    with pytest.raises(ValueError, match="unknown severity"):
        model.parse(json.dumps(values))


def test_qwen_local_path_required_before_loading(tmp_path):
    model = Identifier({"type": "qwen_vl_local", "model_path": str(tmp_path)})
    with pytest.raises(FileNotFoundError, match="Local Qwen checkpoint"):
        model._load()


@pytest.mark.parametrize("score,expected", [(100, "none"), (90, "none"), (70, "low"),
                                           (50, "medium"), (30, "medium"), (0, "high")])
def test_quality_direction(score, expected):
    assert quality_to_severity(score)[0] == expected
    assert quality_to_severity(100-score, lower_better=True)[0] == expected


@pytest.mark.parametrize("score,expected", [
    # Band edges are the four equal quarters of the degradation axis. `none`
    # means absent, so only quality above 75 qualifies; 75 itself is `low`.
    (100, "none"), (76, "none"),
    (75, "low"), (51, "low"),
    (50, "medium"), (26, "medium"),
    (25, "high"), (0, "high"),
])
def test_quality_band_boundaries(score, expected):
    """Pin every band edge, including the 75-is-low off-by-one."""
    assert quality_band(score)[0] == expected


def test_quality_band_edges_are_half_open():
    """Each edge belongs to the band below it, never straddles two."""
    edges = [75.0, 50.0, 25.0]
    for edge in edges:
        below = quality_band(edge + 1e-6)[0]
        at = quality_band(edge)[0]
        assert below != at, f"edge {edge} did not change band"


@pytest.mark.parametrize("raw,expected", [
    # Real field value from partial12-gtc: raw 35.75 -> quality 35.75, which on
    # the four-band scale lands in `medium` (25 <= q < 50). The Identifier
    # separately called the same trial's output the absent level. Reading the
    # first as the second is the field confusion these names exist to prevent.
    (35.75, "medium"), (35.8, "medium"),
])
def test_quality_band_matches_observed_assessor_mapping(raw, expected):
    assert quality_band(raw)[0] == expected


def test_quality_band_is_not_the_identifier_scale():
    """A clean frame and an absent-degradation verdict must not be conflated.

    ``quality_band`` answers "how good does this look on a 0-100 MOS"; the
    Identifier answers "is this degradation present". They share five names but
    are different questions, so the helper must not claim the second.
    """
    assert "severity" not in quality_band.__doc__.split("**The returned name")[1].split("**")[0]


def test_quality_band_rejects_degenerate_ranges():
    with pytest.raises(ValueError, match="increasing score range"):
        quality_band(50, score_range=(100, 0))
    with pytest.raises(ValueError, match="finite"):
        quality_band(float("nan"))


class Score:
    def __init__(self): self.calls = []
    def score(self, name, frame, reference=None):
        self.calls.append((name, frame.shape, None if reference is None else reference.shape))
        return .7 if name != "musiq" else 70


def test_assessor_mean_and_metric_scale(frames):
    assessor = Assessor({"type": "pyiqa", "metric": "maniqa"}, scorer=Score())
    assert assessor.evaluate(frames, sample_stride=2, focus="denoising") == "low"
    assert len(assessor.last_assessment["scores"]) == 2
    assert assessor.last_assessment["quality_0_100"] == pytest.approx(70)
    assert assessor.last_assessment["proxy"] is True


def test_assessor_rejects_nonfinite_scores(frames):
    class Invalid:
        def score(self, *args): return float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        Assessor({"type": "pyiqa"}, scorer=Invalid()).evaluate(frames)


@pytest.mark.parametrize("operations", list(SINGLES.values()) + list(COMPOSITES.values()))
def test_synthesis_reproducible_and_preserves_source(frames, operations):
    original = [f.copy() for f in frames]
    first = synthesize(frames, operations, seed=11)
    second = synthesize(frames, operations, seed=11)
    assert len(first) == len(frames)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
    assert all(np.array_equal(a, b) for a, b in zip(original, frames))
    shape = (8, 12, 3) if "low resolution" in operations else (32, 48, 3)
    assert first[0].shape == shape
    assert not np.array_equal(first[0], frames[0])


def test_composite_order_is_noise_then_dark(frames):
    noisy = synthesize(frames, ["noise"], seed=5)
    expected = synthesize(noisy, ["dark"], seed=5)
    actual = synthesize(frames, COMPOSITES["noise_lowlight"], seed=5)
    assert all(np.array_equal(a, b) for a, b in zip(expected, actual))


def test_metric_alignment_and_native_nr_resolution(frames):
    scorer = Score()
    small = [f[::2, ::2].copy() for f in frames]
    with pytest.raises(ValueError, match="resolution mismatch"):
        evaluate_frames(small, frames, scorer=scorer)
    result = evaluate_frames(small, frames, scorer=scorer, alignment="resize_output_to_gt", sample_stride=2)
    assert set(result["metrics"]) == set(METRICS)
    assert len(result["per_frame"]) == 2
    for name, shape, gt_shape in scorer.calls:
        assert shape == (32, 48, 3) if name in FULL_REFERENCE else shape == (16, 24, 3)
        assert (gt_shape is not None) == (name in FULL_REFERENCE)
    assert result["directions"]["lpips"] == "lower"
    with pytest.raises(ValueError, match="frame count"):
        evaluate_frames(frames, frames[:-1], scorer=scorer)


def test_metric_inf_encoded_as_strict_json(frames):
    class Perfect(Score):
        def score(self, name, frame, reference=None):
            return float("inf") if name == "psnr" else super().score(name, frame, reference)
    result = evaluate_frames(frames, frames, scorer=Perfect())
    assert result["psnr_infinite"] and result["metrics"]["psnr"] is None
    json.dumps(result, allow_nan=False)


def test_lossless_media_roundtrip_and_no_stale_frames(frames, tmp_path):
    root = tmp_path / "frames"
    write_frames(root, frames, 12)
    restored, fps = read_media(root)
    assert fps == 12 and all(np.array_equal(a, b) for a, b in zip(frames, restored))
    with pytest.raises(FileExistsError):
        write_frames(root, frames[:1], 12)


def test_tool_registry_supports_multiple_candidates_and_missing_weights():
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/baseline_p0.yaml")
    toolbox = load_toolbox(cfg["toolbox"])
    assert len(toolbox) >= 8 and all(len(tools) >= 1 for tools in toolbox.values())
    assert len(toolbox["super-resolution"]) >= 2
    assert len(toolbox["denoising"]) >= 2
    assert toolbox["brightening"][0].availability()["status"] == "available"
    tool = toolbox["denoising"][0]
    tool.cfg["checkpoint"] = "/nonexistent/swinir.pth"
    assert tool.availability()["status"] == "unavailable"
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        tool.run([np.zeros((16, 16, 3), np.uint8)])


def linear_cfg():
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/baseline_p0.yaml")
    cfg["agents"]["identifier"].update(type="stub", stub_degradations=[["noise", "medium"], ["dark", "medium"]])
    cfg["agents"]["router"]["type"] = "offline"
    cfg["agents"]["assessor"]["type"] = "stub"
    return cfg


def test_linear_skips_missing_and_continues(frames, tmp_path):
    write_frames(tmp_path / "source", frames, 12)
    cfg = linear_cfg()
    toolbox = load_toolbox({"adapter": "local", "image_tools": {"brightening": ["constant_shift"]}})
    loop = ThreeAgentLoop(cfg, toolbox=toolbox)
    loop.run(tmp_path / "source", tmp_path / "out")
    summary = loop.last_summary
    assert summary["initial_plan"] == ["denoising", "brightening"]
    assert summary["completed_tasks"] == ["brightening"]
    assert summary["pending_tasks"] == ["denoising"] and summary["status"] == "incomplete"
    assert summary["lossless_output"] and loop.experience is None


def test_linear_quality_is_logged_without_rollback(frames, tmp_path):
    write_frames(tmp_path / "source", frames, 12)
    class HighSeverity:
        def evaluate(self, *args, **kwargs): return "high"
    cfg = linear_cfg()
    cfg["agents"]["identifier"]["stub_degradations"] = [["dark", "high"]]
    loop = ThreeAgentLoop(cfg, assessor=HighSeverity(), toolbox=load_toolbox({"adapter": "local", "image_tools": {"brightening": ["constant_shift"]}}))
    loop.run(tmp_path / "source", tmp_path / "out")
    assert loop.last_summary["status"] == "complete"
    assert loop.last_summary["trials"][0]["severity"] == "high"
    assert loop.last_summary["quality_validated"] is False


def test_linear_assessment_failure_keeps_output_and_continues(frames, tmp_path):
    write_frames(tmp_path / "source", frames, 12)
    class BrokenAssessor:
        def evaluate(self, *args, **kwargs): raise RuntimeError("broken")
    cfg = linear_cfg()
    cfg["agents"]["identifier"]["stub_degradations"] = [["dark", "high"]]
    loop = ThreeAgentLoop(cfg, assessor=BrokenAssessor(), toolbox=load_toolbox({"adapter": "local", "image_tools": {"brightening": ["constant_shift"]}}))
    loop.run(tmp_path / "source", tmp_path / "out")
    assert loop.last_summary["status"] == "incomplete"
    assert loop.last_summary["trials"][0]["status"] == "assessment_error"
    restored, _ = read_media(loop.last_summary["lossless_output"])
    assert restored[0].mean() > frames[0].mean()


def test_complete_qwen_schema_requires_actionable_votes():
    loop = ThreeAgentLoop(linear_cfg(), toolbox={})
    absent = [(d, LEVELS[0]) for d in DEGRADATIONS]
    present = [(d, "high" if d == "noise" else LEVELS[0]) for d in DEGRADATIONS]
    assert loop._eval_to_agenda(loop._aggregate_eval([present] + [absent] * 9)) == []
    assert loop._eval_to_agenda(loop._aggregate_eval([present] * 3 + [absent] * 7)) == ["denoising"]


def test_lowres_levels_have_distinct_sizes(frames):
    source = [np.tile(frames[0], (4, 4, 1))]
    shapes = [synthesize(source, ["low resolution"], level)[0].shape for level in LEVELS]
    assert len(set(shapes)) == len(LEVELS)
