import json
from pathlib import Path
import numpy as np
import pytest
from baseline.config import load_config
from baseline.orchestrator.loop import ThreeAgentLoop
from baseline.tools import ImageToolAdapter, load_toolbox
from baseline.video_io import read_video, write_video
from baseline.agents.router import Router
from baseline.orchestrator.experience import ExperienceStore


@pytest.fixture
def cfg():
    cfg = load_config()
    cfg["agents"]["identifier"].update(type="stub", stub_degradations=[["noise", "medium"]])
    cfg["agents"]["assessor"]["type"] = "stub"
    cfg["agents"]["router"]["type"] = "offline"
    cfg["toolbox"] = {"image_tools": {}, "video_tools": {}}
    return cfg


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "source.mp4"
    write_video(path, [np.full((16, 24, 3), 20 + 10*i, dtype=np.uint8) for i in range(4)], 8)
    return path


class AddTool:
    tool_name = "add"
    def __init__(self):
        self.calls = 0
    def run(self, frames):
        self.calls += 1
        return [np.clip(frame.astype(np.int16) + 30, 0, 255).astype(np.uint8) for frame in frames]


class MutatingFailure:
    tool_name = "failure"
    def run(self, frames):
        for frame in frames:
            frame[:] = 255
        raise RuntimeError("failure")


class Reject:
    def evaluate(self, frames, **kwargs):
        return "high"


def test_real_image_adapter_preserves_order():
    toolbox = load_toolbox({"image_tools": {"brightening": ["constant_shift"]}})
    frames = [np.full((16, 24, 3), value, dtype=np.uint8) for value in [10, 30, 50]]
    out = toolbox["brightening"][0].run(frames)
    assert [int(frame[0, 0, 0]) for frame in out] == [50, 70, 90]
    assert [int(frame[0, 0, 0]) for frame in frames] == [10, 30, 50]


def test_tool_execution_and_video_metadata(cfg, video, tmp_path):
    tool = AddTool()
    loop = ThreeAgentLoop(cfg, toolbox={"denoising": [tool]})
    result = loop.run(video, tmp_path / "out")
    original, _ = read_video(video)
    restored, fps = read_video(result)
    assert tool.calls == 1
    assert len(restored) == len(original) == 4
    assert fps == 8 and restored[0].shape == original[0].shape
    assert restored[0].mean() > original[0].mean() + 20
    assert loop.last_summary["status"] == "complete"
    assert json.loads((result.parent / "summary.json").read_text())["completed_tasks"] == ["denoising"]


def test_exception_isolation(cfg, video, tmp_path):
    loop = ThreeAgentLoop(cfg, toolbox={"denoising": [MutatingFailure(), AddTool()]})
    result = loop.run(video, tmp_path / "out")
    frames, _ = read_video(result)
    assert frames[0].mean() < 100
    assert [trial["status"] for trial in loop.last_summary["trials"]] == ["error", "accepted"]


def test_rejected_output_rolls_back(cfg, video, tmp_path):
    cfg["inference"]["save_intermediates"] = True
    loop = ThreeAgentLoop(cfg, assessor=Reject(), toolbox={"denoising": [AddTool()]})
    result = loop.run(video, tmp_path / "out")
    before, _ = read_video(video)
    after, _ = read_video(result)
    assert abs(after[0].mean() - before[0].mean()) < 8
    assert loop.last_summary["pending_tasks"] == ["denoising"]
    assert loop.last_summary["status"] == "incomplete"
    checkpoint = np.load(result.parent / "round_1_before.npz")["frames"]
    assert checkpoint.shape == (4, 16, 24, 3)
    assert np.array_equal(checkpoint[0], before[0])


def test_no_candidates_is_incomplete(cfg, video, tmp_path):
    loop = ThreeAgentLoop(cfg, toolbox={})
    loop.run(video, tmp_path / "out")
    assert loop.last_summary["status"] == "incomplete"
    assert loop.last_summary["trials"][0]["status"] == "no_candidates"


def test_reroute_retries_on_new_state(cfg, video, tmp_path):
    cfg["agents"]["identifier"]["stub_degradations"] = [["noise", "medium"], ["dark", "medium"]]
    class ConditionalTool(AddTool):
        def run(self, frames):
            if frames[0].mean() < 40:
                raise RuntimeError("Requires brighter input")
            return super().run(frames)
    conditional = ConditionalTool()
    loop = ThreeAgentLoop(cfg, toolbox={"denoising": [conditional], "brightening": [AddTool()]})
    loop.run(video, tmp_path / "out")
    assert loop.last_summary["status"] == "complete"
    assert loop.last_summary["completed_tasks"] == ["brightening", "denoising"]
    assert conditional.calls == 1


def test_round_limit(cfg, video, tmp_path):
    cfg["agents"]["router"]["max_reflection_rounds"] = 1
    cfg["agents"]["identifier"]["stub_degradations"] = [["noise", "medium"], ["dark", "medium"]]
    loop = ThreeAgentLoop(cfg, toolbox={"denoising": [AddTool()], "brightening": [AddTool()]})
    loop.run(video, tmp_path / "out")
    assert loop.last_summary["pending_tasks"] == ["brightening"]


def test_disabled_reschedule(cfg, video, tmp_path):
    cfg["agents"]["router"]["with_reschedule"] = False
    class NoReroute:
        def schedule(self, agenda, **kwargs):
            return agenda
        def reschedule(self, **kwargs):
            pytest.fail("Disabled rerouting was invoked")
    loop = ThreeAgentLoop(cfg, router=NoReroute(), toolbox={"denoising": [MutatingFailure()]})
    loop.run(video, tmp_path / "out")
    assert loop.last_summary["status"] == "incomplete"


def test_no_rollback_keeps_rejected_candidate(cfg, video, tmp_path):
    cfg["agents"]["router"].update(with_rollback=False, with_reschedule=False)
    loop = ThreeAgentLoop(cfg, assessor=Reject(), toolbox={"denoising": [AddTool()]})
    result = loop.run(video, tmp_path / "out")
    restored, _ = read_video(result)
    assert restored[0].mean() > 40
    assert loop.last_summary["status"] == "incomplete"


def test_frame_count_change_is_failure(cfg, video, tmp_path):
    class DropTool:
        tool_name = "drop"
        def run(self, frames):
            return frames[:-1]
    loop = ThreeAgentLoop(cfg, toolbox={"denoising": [DropTool()]})
    loop.run(video, tmp_path / "out")
    assert loop.last_summary["trials"][0]["error_type"] == "ValueError"


def test_super_resolution_shape_change(cfg, video, tmp_path):
    cfg["agents"]["identifier"]["stub_degradations"] = [["low resolution", "medium"]]
    class Upscale:
        tool_name = "upscale"
        def run(self, frames):
            return [np.repeat(np.repeat(frame, 2, axis=0), 2, axis=1) for frame in frames]
    loop = ThreeAgentLoop(cfg, toolbox={"super-resolution": [Upscale()]})
    result = loop.run(video, tmp_path / "out")
    frames, _ = read_video(result)
    assert frames[0].shape == (32, 48, 3)


def test_bad_inputs(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_video(tmp_path / "absent.mp4")
    empty = tmp_path / "empty.mp4"
    empty.touch()
    with pytest.raises(ValueError):
        read_video(empty)
    with pytest.raises(ValueError):
        write_video(tmp_path / "result.mp4", [], 8)


def test_registry_rejects_unknown_and_video_tools():
    with pytest.raises(ValueError, match="Unknown tools"):
        load_toolbox({"image_tools": {"brightening": ["unknown"]}})
    with pytest.raises(NotImplementedError):
        load_toolbox({"video_tools": {"denoising": ["VRT"]}})


def test_explicit_mock_agents_required():
    # Lazy construction is now supported by the real local video Identifier.
    # Unsupported legacy placeholders must still fail instead of becoming stubs.
    cfg = load_config()
    loop = ThreeAgentLoop(cfg)
    assert loop.identifier.kind == "qwen_vl_local" and loop.identifier.schema == "video8"
    assert len(loop.toolbox["video_frame_interpolation"]) == 2
    cfg["agents"]["identifier"]["type"] = "qwen_vl_lora"
    with pytest.raises(NotImplementedError):
        ThreeAgentLoop(cfg)


def test_router_validates_retries_and_injects_experience(cfg):
    prompts = []
    responses = iter(['{"plan": ["invented"]}', '{"plan": ["brightening", "denoising"]}'])
    def client(*, prompt):
        prompts.append(json.loads(prompt))
        return next(responses)
    router = Router({"max_plan_attempts": 2}, {}, client=client)
    experience = ExperienceStore()
    assert router.schedule(["denoising", "brightening"], experience) == ["brightening", "denoising"]
    assert "Dark + Noise" in prompts[0]["experience"]
    assert "format_feedback" in prompts[1]


def test_router_invalid_plan_limit():
    calls = []
    def client(**kwargs):
        calls.append(kwargs)
        return '{"plan": []}'
    with pytest.raises(ValueError, match="attempt limit"):
        Router({"max_plan_attempts": 2}, {}, client=client).schedule(["denoising"])
    assert len(calls) == 2


def test_env_key_and_backend_selection(monkeypatch):
    from llm import CustomAPI
    cfg = load_config(backend="glm")
    assert cfg["llm_cfg"]["CUSTOM"]["API_KEY"] == "${ZHIPU_API_KEY}"
    assert Path(cfg["agents"]["router"]["schedule_experience_path"]).is_file()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    llm = CustomAPI(config_path=Path(load_config()["llm"]["config"]), silent=True)
    assert llm.api_key == "test-key"
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    with pytest.raises(ValueError):
        CustomAPI(config_path=Path(load_config()["llm"]["config"]), silent=True)


def test_distill_existing_failure_statistics(tmp_path):
    from baseline.orchestrator.experience import build_experience
    source = Path(__file__).resolve().parents[1] / "src/memory/fail_rate.json"
    prompts = []
    def client(prompt):
        prompts.append(prompt)
        return "Prefer denoising before brightening."
    out = tmp_path / "experience.json"
    result = build_experience(source, ["dark", "noise"], client, out)
    assert result == json.loads(out.read_text())["distilled"]
    assert "lower is better" in prompts[0]
    assert "denoising+brightening=0.3222, brightening+denoising=0.3486" in prompts[0]
    assert "defocus blur" not in prompts[0]


def test_default_tool_config_matches_registry():
    cfg = load_config()
    toolbox = load_toolbox(cfg["toolbox"])
    assert len(toolbox) >= 8
    assert len(toolbox["super-resolution"]) == 5
    p0 = load_config(Path(__file__).resolve().parents[1] / "configs/baseline_p0.yaml")
    toolbox = load_toolbox(p0["toolbox"])
    # RainSynAll100 was removed from the registry (corrupted upstream
    # checkpoint), so video_deraining keeps the three working variants.
    assert len(toolbox["video_deraining"]) == 3
    assert len(toolbox["video_frame_interpolation"]) == 2


@pytest.mark.parametrize("accepted", [True, False])
def test_interpolation_fps_tracks_acceptance_and_rollback(cfg, video, tmp_path, accepted):
    from baseline.tools.local import LocalTool
    class Interpolator(LocalTool):
        def __init__(self):
            super().__init__("gimmvfi_r_arb", dict(n_interp=4))
        def run(self, frames):
            return [frame.copy() for frame in frames[:-1] for _ in range(4)] + [frames[-1].copy()]
    class Judge:
        def evaluate(self, *args, **kwargs):
            return "very low" if accepted else "high"
    # Keep this transport-only check independent of degradation verification.
    # Automatic low-FPS task identification is covered in test_video_tasks.py.
    cfg["inference"]["save_lossless"] = True
    loop = ThreeAgentLoop(cfg, assessor=Judge(), toolbox={"denoising": [Interpolator()]})
    result = loop.run(video, tmp_path / "out")
    decoded, fps = read_video(result)
    from baseline.media import read_media
    lossless, lossless_fps = read_media(loop.last_summary["lossless_output"])
    assert len(decoded) == len(lossless) == (13 if accepted else 4)
    assert fps == lossless_fps == (32 if accepted else 8)
    assert loop.last_summary["fps"] == fps
