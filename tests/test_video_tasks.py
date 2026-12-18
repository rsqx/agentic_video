"""Video task protocol, real CPU codec/processor, and temporal orchestration."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from baseline.agents.identifier import Identifier, VIDEO_DEGRADATIONS, VideoEvidence, sample_video
from baseline.config import load_config
from baseline.data.degradations import synthesize_video
from baseline.media import read_media, write_frames
from baseline.orchestrator.loop import ThreeAgentLoop

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def clip():
    rng = np.random.default_rng(8)
    return [rng.integers(0, 256, (32, 48, 3), dtype=np.uint8) for _ in range(18)]


def test_video_identifier_observation_timing_and_rgb(clip):
    calls = []
    def predict(video, prompt):
        assert isinstance(video, VideoEvidence)
        calls.append(video)
        assert "Source FPS=24" in prompt and "sampled FPS=6" in prompt
        assert "low frame rate" in prompt and "H.264" in prompt
        assert "sparse observation" in prompt
        return json.dumps(dict.fromkeys(VIDEO_DEGRADATIONS, "none"))
    identifier = Identifier(dict(type="qwen_vl_local", schema="video8"), predictor=predict)
    result = identifier.evaluate(clip, sample_stride=4, fps=24)
    assert len(result) == 1 and len(result[0]) == 8
    video = calls[0]
    assert video.frame_indices == [0, 4, 8, 12, 16]
    assert video.timestamps == pytest.approx([0, 1/6, 2/6, 3/6, 4/6])
    assert np.array_equal(video.frames[1], clip[4][:, :, ::-1])
    bounded = sample_video(clip, 24, sample_stride=1, max_frames=4)
    assert len(bounded.frames) <= 4
    assert sample_video(clip[:2], 8, sample_stride=8).frame_indices == [0, 1]


@pytest.mark.parametrize("fps", [None, 0, -1, float("nan"), True])
def test_video_identifier_requires_real_fps(clip, fps):
    with pytest.raises(ValueError, match="FPS"):
        Identifier(dict(type="stub", schema="video8")).evaluate(clip, fps=fps)


def test_qwen_actual_video_processor_temporal_rope(clip):
    """Run actual Transformers preprocessing with a local tiny tokenizer, no weights."""
    import torch
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast, Qwen2VLImageProcessor, Qwen2_5_VLProcessor
    from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor
    vocab = {token: i for i, token in enumerate(
        ["[UNK]", "<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"])}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="[UNK]")),
                                        unk_token="[UNK]", pad_token="[UNK]",
                                        additional_special_tokens=list(vocab)[1:])
    processor = Qwen2_5_VLProcessor(
        tokenizer=tokenizer,
        image_processor=Qwen2VLImageProcessor(min_pixels=28*28, max_pixels=56*56),
        video_processor=Qwen2VLVideoProcessor(size={"shortest_edge": 28*28, "longest_edge": 56*56}),
        chat_template="<|vision_start|><|video_pad|><|vision_end|>")
    class Model:
        device = "cpu"
        def generate(self, **inputs):
            assert "pixel_values_videos" in inputs and "video_grid_thw" in inputs
            assert inputs["second_per_grid_ts"] == pytest.approx([2/6])
            assert inputs["video_grid_thw"][0, 0] == 3  # 5 frames padded to 6, temporal patch=2
            return torch.cat([inputs["input_ids"], torch.zeros((1, 1), dtype=torch.long)], dim=1)
    identifier = Identifier(dict(type="qwen_vl_local", schema="video8"))
    identifier.model, identifier.processor = Model(), processor
    identifier._predict(sample_video(clip, 24, sample_stride=4), "Inspect video")


def test_real_h264_roundtrip_and_frame_drop(clip):
    before = [frame.copy() for frame in clip]
    compressed, fps, meta = synthesize_video(clip, 24, ["compression"])
    assert fps == 24 and len(compressed) == len(clip)
    assert meta["operations"][0]["codec"] == "libx264"
    assert meta["operations"][0]["crf"] == 28
    assert not np.array_equal(compressed[0], clip[0])
    dropped, fps, meta = synthesize_video(clip, 24, ["low frame rate"])
    assert fps == 6 and meta["retained_indices"] == [0, 4, 8, 12, 16]
    assert meta["endpoint_span_seconds"] == pytest.approx(16/24)
    assert all(np.array_equal(frame, clip[index]) for frame, index in zip(dropped, meta["retained_indices"]))
    assert meta["timestamps_seconds"] == pytest.approx([i/6 for i in range(5)])
    assert all(np.array_equal(a, b) for a, b in zip(before, clip))
    # Apply temporal reduction before the codec, so the encoding FPS must change too.
    mixed, mixed_fps, details = synthesize_video(clip, 24, ["low frame rate", "compression"])
    assert len(mixed) == 5 and mixed_fps == details["operations"][1]["fps"] == 6
    with pytest.raises(ValueError, match="at least"):
        synthesize_video(clip[:4], 24, ["low frame rate"])


class Interpolator:
    def __init__(self, factor, score):
        self.factor, self.score = factor, score
        self.tool_name = f"interpolate_{factor}"
        self.seen_fps = []

    def expected_frame_count(self, count):
        return (count-1)*self.factor+1

    def run(self, frames, *, fps):
        self.seen_fps.append(fps)
        return [np.full_like(frame, self.score) for frame in frames[:-1] for _ in range(self.factor)] + [
            np.full_like(frames[-1], self.score)]


@pytest.mark.parametrize("backend", ["internlm_local", "finevq_local", "stub"])
@pytest.mark.parametrize("accepted", [True, False])
def test_automatic_interpolation_verification_fps_and_rollback(tmp_path, backend, accepted):
    source = tmp_path / "source"
    write_frames(source, [np.zeros((16, 24, 3), np.uint8) for _ in range(4)], 6)
    cfg = load_config(ROOT / "configs/baseline_p0.yaml")
    cfg["agents"]["assessor"]["type"] = backend
    cfg["agents"]["router"].update(type="offline", execution_mode="reflection", with_rollback=True,
                                    with_reschedule=False, with_retrieval=False)
    cfg["inference"]["save_lossless"] = True
    calls = []
    class Identify:
        def evaluate(self, frames, *, sample_stride, fps):
            calls.append((len(frames), fps))
            return [[("low frame rate", "none" if fps >= 24 and accepted else "high")]]
    assessor = SimpleNamespace(assess=lambda *a, **k: {"raw_score": 95},
                               evaluate=lambda *a, **k: "none")
    tool = Interpolator(4, 90)
    loop = ThreeAgentLoop(cfg, identifier=Identify(), assessor=assessor,
                          toolbox={"video_frame_interpolation": [tool]})
    loop.run(source, tmp_path / "out")
    # Initial identification, then the Identifier's recheck of the tool output.
    # A rejection adds one more call: the snapshot is measured on the same
    # instrument so the candidate can be compared with it rather than assumed
    # better.
    assert calls[:2] == [(4, 6), (13, 24)]
    assert calls == ([(4, 6), (13, 24)] if accepted
                     else [(4, 6), (13, 24), (4, 6)])
    assert tool.seen_fps == [6]
    summary = loop.last_summary
    assert summary["initial_plan"] == ["video_frame_interpolation"]
    assert summary["status"] == ("complete" if accepted else "incomplete")
    assert summary["trials"][0]["verification"] == "identifier"
    if not accepted:
        # The recheck rates the interpolated output ``high`` and the input
        # ``high`` as well, so there is no gain to recover. Keeping the
        # candidate would have changed the frame count on the strength of a
        # verdict that said it was no better than the frames it came from.
        transition = summary["state_transitions"][0]
        assert transition["action"] == "rollback"
        assert transition["baseline"]["severity"] == "high"
    frames, fps = read_media(summary["lossless_output"])
    assert summary["fps"] == (24 if accepted else 6)
    assert (len(frames), fps) == ((13, 24) if accepted else (4, 6))


def test_candidate_fps_matches_selected_mos_winner(tmp_path):
    cfg = load_config(ROOT / "configs/baseline_p0.yaml")
    observed = []
    identifier = SimpleNamespace(evaluate=lambda frames, **kw:
        observed.append(kw["fps"]) or [[("low frame rate", "none")]])
    assessor = SimpleNamespace(assess=lambda frames, **kw: {"raw_score": float(frames[0][0, 0, 0])})
    loop = ThreeAgentLoop(cfg, identifier=identifier, assessor=assessor, toolbox={})
    frames = [np.zeros((16, 24, 3), np.uint8) for _ in range(4)]
    output, accepted, trials = loop._execute_quality_candidates(
        frames, [Interpolator(4, 95), Interpolator(8, 90)], "video_frame_interpolation", 8, 1, set(), 0, fps=6)
    assert accepted and len(output) == 13 and observed == [24]
    assert [trial["output_fps"] for trial in trials] == [24, 48]


def test_linear_passes_interpolated_fps_to_next_tool(tmp_path):
    cfg = load_config(ROOT / "configs/baseline_p0.yaml")
    cfg["agents"]["identifier"].update(type="stub", stub_degradations=[
        ["low frame rate", "high"], ["noise", "high"]])
    cfg["agents"]["assessor"]["type"] = "stub"
    cfg["agents"]["router"]["type"] = "offline"
    class Denoise:
        tool_name = "denoise"
        def run(self, frames, *, fps):
            assert fps == 24 and len(frames) == 13
            return frames
    source = tmp_path / "source"
    write_frames(source, [np.zeros((16, 24, 3), np.uint8) for _ in range(4)], 6)
    loop = ThreeAgentLoop(cfg, toolbox={"video_frame_interpolation": [Interpolator(4, 90)],
                                       "denoising": [Denoise()]})
    loop.run(source, tmp_path / "out")
    assert loop.last_summary["fps"] == 24
    assert loop.last_summary["status"] == "complete"


def test_local_tool_transports_source_fps(monkeypatch):
    from baseline.tools.local import LocalTool
    tool = LocalTool("gimmvfi_r_arb", {"n_interp": 4})
    monkeypatch.setattr(tool, "availability", lambda: {"status": "ready_unverified"})
    def worker(input_dir, output_dir):
        frames, fps = read_media(input_dir)
        assert fps == 6
        output = Interpolator(4, 90).run(frames, fps=fps)
        write_frames(output_dir, output, fps*4)
    monkeypatch.setattr(tool, "_subprocess", worker)
    output = tool.run([np.zeros((16, 24, 3), np.uint8) for _ in range(4)], fps=6)
    assert len(output) == 13


def test_generator_case_timing_and_dense_gt(tmp_path, clip):
    import subprocess
    import sys
    source = tmp_path / "source"
    write_frames(source, clip, 24)
    subprocess.run([sys.executable, "-B", str(ROOT / "scripts/data/generate_degradations.py"),
                    "--input", str(source), "--output", str(tmp_path / "data")], check=True)
    manifest = json.loads((tmp_path / "data/source/manifest.json").read_text())
    assert manifest["protocol"] == "video8" and manifest["paper_exact_recipe"] is False
    assert len(manifest["cases"]) == 11
    lowfps = next(row for row in manifest["cases"] if row["case"] == "lowfps")
    frames, fps = read_media(lowfps["input"])
    gt, gt_fps = read_media(lowfps["gt"])
    assert len(frames) == 5 and fps == 6 and len(gt) == 17 and gt_fps == 24
    assert (len(frames)-1)/fps == (len(gt)-1)/gt_fps
