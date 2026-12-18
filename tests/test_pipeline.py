import json
from pathlib import Path
import numpy as np
import pytest
from baseline.config import load_config
from baseline.media import read_media
from baseline.orchestrator.factory import build_loop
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


def test_local_tool_preserves_order():
    toolbox = load_toolbox({"adapter": "local", "image_tools": {"brightening": ["constant_shift"]}})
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


def test_frame_and_file_entrypoints_agree(cfg, video, tmp_path):
    frames, fps = read_video(video)
    cfg["inference"].update(save_lossless=True, save_intermediates=True)
    original = np.stack(frames)
    direct = build_loop(cfg, toolbox={"denoising": [MutatingFailure(), AddTool()]})
    restored = direct.restore_frames(frames, fps)
    np.testing.assert_array_equal(np.stack(frames), original)
    assert "output" not in restored.summary
    assert restored.summary["status"] == "complete"
    assert [trial["status"] for trial in restored.summary["trials"]] == ["error", "accepted"]

    cfg["orchestrator"] = {"type": "baseline"}
    file_loop = build_loop(cfg, toolbox={"denoising": [MutatingFailure(), AddTool()]})
    result = file_loop.run(video, tmp_path / "out")
    report = json.loads((result.parent / "summary.json").read_text())
    assert report["completed_tasks"] == restored.summary["completed_tasks"]
    assert report["state_transitions"] == restored.summary["state_transitions"]
    assert report["fps"] == restored.fps == fps
    assert report["frame_count"] == len(restored.frames)
    assert "read_media" in report["timing"]["stages"]
    assert (result.parent / report["trials"][-1]["round_before"]["path"]).is_file()

    exported, exported_fps = read_media(report["lossless_output"])
    assert exported_fps == restored.fps
    np.testing.assert_array_equal(np.stack(exported), np.stack(restored.frames))


def test_unknown_orchestrator_fails_before_construction(cfg):
    cfg["orchestrator"] = {"type": "missing"}
    with pytest.raises(ValueError, match="Unknown orchestrator type"):
        build_loop(cfg)


def test_exception_isolation(cfg, video, tmp_path):
    loop = ThreeAgentLoop(cfg, toolbox={"denoising": [MutatingFailure(), AddTool()]})
    result = loop.run(video, tmp_path / "out")
    frames, _ = read_video(result)
    assert frames[0].mean() < 100
    assert [trial["status"] for trial in loop.last_summary["trials"]] == ["error", "accepted"]


def test_rejected_output_recovers_best_candidate(cfg, video, tmp_path):
    """A rejected candidate may replace the snapshot only when it measurably wins.

    The tool output failed acceptance, so it is not allowed in on its own. It
    is allowed in when the *same instrument* that rejected it prefers it to the
    round's input: here the Assessor says ``high`` for the snapshot and ``low``
    for the tool output, which is a one-level gain against the baseline.
    """
    cfg["inference"]["save_intermediates"] = True

    class Compare:
        """Bands the snapshot ``high`` and the tool output ``low``."""
        def __init__(self):
            self.last_assessment = None

        def assess(self, frames, focus=""):
            band = "high" if frames[0][0, 0, 0] < 40 else "low"
            self.last_assessment = {"severity": band, "raw_score": 20.0 if band == "high" else 70.0}
            return dict(self.last_assessment)

        def evaluate(self, frames, **kwargs):
            return self.assess(frames)["severity"]

    loop = ThreeAgentLoop(cfg, assessor=Compare(), toolbox={"denoising": [AddTool()]})
    result = loop.run(video, tmp_path / "out")
    before, _ = read_video(video)
    after, _ = read_video(result)
    assert loop.last_summary["pending_tasks"] == ["denoising"]
    assert loop.last_summary["status"] == "incomplete"
    # The tool ran, so the output is the tool's, not the untouched input.
    assert not np.array_equal(after[0], before[0])
    transition = loop.last_summary["state_transitions"][0]
    assert transition["action"] == "recover_best"
    assert transition["recovered"]["tool"] == "add"
    assert transition["recovered"]["severity"] == "low"
    # The baseline it beat is recorded next to it, on the same protocol.
    assert transition["baseline"]["severity"] == "high"
    assert (transition["recovered"]["comparison_protocol"]
            == transition["baseline"]["comparison_protocol"])
    # The pre-round snapshot is still checkpointed, so a true rollback remains
    # reconstructable from the saved intermediates.
    checkpoint = np.load(result.parent / "round_1_before.npz")["frames"]
    assert checkpoint.shape == (4, 16, 24, 3)
    assert np.array_equal(checkpoint[0], before[0])


def test_no_gain_against_the_snapshot_keeps_the_snapshot(cfg, video, tmp_path):
    """A candidate the Assessor rates no better than its input is not a recovery.

    This is the case that made "keep the best of this round" unsafe: the best of
    a bad round is still worse than doing nothing, and nothing in the ranking
    compared it with the input.
    """
    cfg["inference"]["save_intermediates"] = True
    cfg["inference"]["save_lossless"] = True
    loop = ThreeAgentLoop(cfg, assessor=Reject(), toolbox={"denoising": [AddTool()]})
    loop.run(video, tmp_path / "out")
    before, _ = read_video(video)
    from baseline.media import read_media
    after, _ = read_media(loop.last_summary["lossless_output"])
    assert np.array_equal(after[0], before[0])
    transition = loop.last_summary["state_transitions"][0]
    assert transition["action"] == "rollback"
    assert transition["recovered"] is None
    # The baseline was still measured, so the refusal is evidenced rather than
    # an absence of information.
    assert transition["baseline"]["severity"] == "high"


def test_rollback_recovers_best_can_be_disabled(cfg, video, tmp_path):
    """The historical full rollback stays available as an explicit opt-out."""
    cfg["inference"]["save_intermediates"] = True
    cfg["inference"]["save_lossless"] = True
    cfg["agents"]["router"]["rollback_recovers_best"] = False
    loop = ThreeAgentLoop(cfg, assessor=Reject(), toolbox={"denoising": [AddTool()]})
    loop.run(video, tmp_path / "out")
    before, _ = read_video(video)
    # Compare the lossless frames: the mp4 round-trip is lossy, so equality
    # there would fail even for an untouched snapshot.
    from baseline.media import read_media
    after, _ = read_media(loop.last_summary["lossless_output"])
    assert np.array_equal(after[0], before[0])
    transition = loop.last_summary["state_transitions"][0]
    assert transition["action"] == "rollback"
    assert transition["recovered"] is None


def test_no_candidates_is_incomplete(cfg, video, tmp_path):
    loop = ThreeAgentLoop(cfg, toolbox={})
    loop.run(video, tmp_path / "out")
    assert loop.last_summary["status"] == "incomplete"
    assert loop.last_summary["trials"][0]["status"] == "no_candidates"


def test_summary_records_which_experience_domain_was_used(cfg, video, tmp_path):
    """A run must not be able to present image-domain rules as video experience."""
    loop = ThreeAgentLoop(cfg, toolbox={})
    loop.run(video, tmp_path / "out")
    experience = loop.last_summary["experience"]
    assert experience["domain"] == "image"
    assert experience["kind"] == "image_history"

    cfg["agents"]["router"]["with_retrieval"] = False
    disabled = ThreeAgentLoop(cfg, toolbox={})
    disabled.run(video, tmp_path / "out2")
    assert disabled.last_summary["experience"] == {"domain": None, "kind": "disabled"}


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
    with pytest.raises(ValueError, match="Unknown local tools"):
        load_toolbox({"adapter": "local", "image_tools": {"brightening": ["unknown"]}})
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
    # The legacy AgenticIR image statistics are a historical option, not the default.
    experience = ExperienceStore(use_image_history=True)
    assert experience.domain == "image"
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
    # S2VD (measured +0.884 dB on the rain-only cases) joins the three RainMamba
    # variants so a single run compares them inside the closed loop. ViMP-Net and
    # RainSynAll100 stay registered but inactive -- the former degraded every rain
    # case (-0.431 dB), the latter has a truncated upstream checkpoint.
    assert [tool.tool_name for tool in toolbox["video_deraining"]] == [
        "s2vd_nturain", "rainmamba_lwdds", "rainmamba_vidss", "rainmamba_vrds"]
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
            return "none" if accepted else "high"
    # Keep this transport-only check independent of degradation verification.
    # Automatic low-FPS task identification is covered in test_video_tasks.py.
    cfg["inference"]["save_lossless"] = True
    loop = ThreeAgentLoop(cfg, assessor=Judge(), toolbox={"denoising": [Interpolator()]})
    result = loop.run(video, tmp_path / "out")
    decoded, fps = read_video(result)
    from baseline.media import read_media
    lossless, lossless_fps = read_media(loop.last_summary["lossless_output"])
    if accepted:
        assert len(decoded) == len(lossless) == 13
        assert fps == lossless_fps == 32
    else:
        # The interpolated candidate is rejected, and this Assessor rates it no
        # better than the snapshot it came from (``high`` either way), so the
        # snapshot is kept and both frame count and timing stay those of the
        # input. Keeping the candidate here would have changed the video on the
        # strength of a ranking that never compared it with its input.
        assert len(decoded) == len(lossless) == 4
        assert fps == lossless_fps == 8
        transition = loop.last_summary["state_transitions"][0]
        assert transition["action"] == "rollback"
        assert transition["baseline"]["severity"] == "high"
        assert loop.last_summary["pending_tasks"] == ["denoising"]
    assert loop.last_summary["fps"] == fps


def test_archived_executor_has_migration_message():
    with pytest.raises(ValueError, match="archived"):
        load_toolbox({"adapter": "agenticir", "image_tools": {}})


def test_legacy_branch_labels_the_assessor_band_as_such(cfg, video, tmp_path):
    """A legacy-mode verdict must not be readable as an Identifier decision.

    This branch gates on the Assessor's quality band. Before the split, that
    band was stored under the same `severity` key the MOS branch uses for the
    Identifier's recheck, so the two were indistinguishable in a summary.
    """
    loop = ThreeAgentLoop(cfg, assessor=Reject(), toolbox={"denoising": [AddTool()]})
    loop.run(video, tmp_path / "out")
    trial = next(t for t in loop.last_summary["trials"] if t.get("tool") == "add")
    assert trial["decision_source"] == "assessor_quality_band"
    assert trial["severity"] == "high"
    assert trial["identifier_severity"] is None


def test_linear_branch_marks_the_assessor_band_too(cfg, video, tmp_path):
    """Linear P0 runs no Identifier, so its verdict is an Aa band by construction."""
    cfg["agents"]["router"]["execution_mode"] = "linear"
    cfg["agents"]["router"]["with_rollback"] = False
    cfg["agents"]["router"]["with_reschedule"] = False
    cfg["agents"]["router"]["with_retrieval"] = False
    loop = ThreeAgentLoop(cfg, assessor=Reject(), toolbox={"denoising": [AddTool()]})
    loop.run(video, tmp_path / "out")
    trial = next(t for t in loop.last_summary["trials"] if t.get("tool") == "add")
    assert trial["decision_source"] == "assessor_quality_band"
    assert trial["identifier_severity"] is None


def test_identifier_verdict_is_labelled_identifier(cfg, video, tmp_path):
    """When the Identifier rechecks, both fields agree and say so."""
    from baseline.tools.local import LocalTool

    class Interpolator(LocalTool):
        def __init__(self):
            super().__init__("gimmvfi_r_arb", dict(n_interp=4))

        def run(self, frames):
            return [frame.copy() for frame in frames[:-1] for _ in range(4)] + [frames[-1].copy()]

    class Judge:
        def evaluate(self, *args, **kwargs):
            return "none"

        def assess(self, frames, focus=""):
            return {"raw_score": 50.0, "severity": "medium", "quality_0_100": 50.0,
                    "proxy": False, "backend": "internlm", "focus": focus,
                    "severity_is_quality_proxy": True,
                    "spatial_frame_indices": [0], "motion_frame_count": len(frames)}

    # Only a video-MOS type takes the rank-then-verify branch where the
    # Identifier recheck happens; a plain object would fall through to legacy.
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    loop = ThreeAgentLoop(cfg, assessor=Judge(), toolbox={"denoising": [Interpolator()]})
    loop.run(video, tmp_path / "out")
    trial = next(t for t in loop.last_summary["trials"] if t.get("verification") == "identifier")
    assert trial["decision_source"] == "identifier"
    # The stub Identifier reports noise=medium, which overrides the Assessor's
    # band. Both fields carry the Identifier's verdict, not the Aa score.
    assert trial["severity"] == "medium"
    assert trial["identifier_severity"] == trial["severity"]


def test_audit_infers_decision_source_for_legacy_summaries(tmp_path):
    """Old summaries have no decision_source; the audit must not guess 'identifier'."""
    from baseline.audit import _candidate_review

    trials = [{"round": 1, "task": "denoising", "tool": "legacy", "status": "accepted",
               "severity": "none"}]
    issues, review = _candidate_review({"trials": trials})
    report = review["accepted_trials"]
    assert report[0]["decision_source"] == "assessor_quality_band"
    assert any(issue["code"] == "accepted_without_identifier_recheck" for issue in issues)
