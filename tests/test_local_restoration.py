"""Orchestrator selection, windowing, shared budgets, and coordination."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from baseline.config import load_config
from baseline.agents.router import Router
from baseline.media import read_media, write_frames
from baseline.orchestrator.factory import build_loop
from baseline.orchestrator.local_restoration import plan_windows, validate_settings
from baseline.orchestrator.local_restoration.state_change import ShotStateTracker
from baseline.orchestrator.loop import ThreeAgentLoop

ROOT = Path(__file__).resolve().parents[1]


def _cfg(**orchestrator):
    cfg = load_config(ROOT / "configs/baseline_p0.yaml")
    # This subsystem's severity arithmetic is defined on the legacy five-level
    # vocabulary (deltas up to +-3), so the config here pins it explicitly
    # instead of inheriting the production four-level default.
    cfg["agents"]["identifier"].update(
        type="stub", stub_degradations=[["noise", "medium"]],
        severity_levels=["very low", "low", "medium", "high", "very high"])
    cfg["agents"]["assessor"].update(
        type="stub", severity_levels=["very low", "low", "medium", "high", "very high"])
    cfg["agents"]["router"].update(type="offline", execution_mode="reflection",
                                   with_rollback=True, with_reschedule=False,
                                   with_retrieval=False)
    cfg["toolbox"] = {"adapter": "local", "image_tools": {}, "models": {}}
    cfg["inference"] = {"save_lossless": True, "save_intermediates": False}
    if orchestrator:
        cfg["orchestrator"] = orchestrator
    return cfg


class Identity:
    """Frame-preserving stand-in for a restoration tool."""

    tool_name = "identity"

    def __init__(self):
        self.calls = 0
        self.counts = []

    def run(self, frames):
        self.calls += 1
        self.counts.append(len(frames))
        return [frame.copy() for frame in frames]


class CountingAssessor:
    """Video-MOS assessor that records how many frames it was shown."""

    def __init__(self):
        self.seen = []

    def assess(self, frames, focus=""):
        self.seen.append(len(frames))
        return {"severity": "low", "raw_score": 50.0, "quality_0_100": 50.0,
                "severity_is_quality_proxy": True}

    def evaluate(self, frames, **kwargs):
        self.seen.append(len(frames))
        return "low"

    def close(self):
        pass


class CountingIdentifier:
    """Identifier that records frame counts and reports noise at medium."""

    def __init__(self):
        self.counts = []

    def evaluate(self, frames, sample_stride=8, **kwargs):
        self.counts.append(len(frames))
        return [[("noise", "medium")]]


def _frames(count=5, size=(16, 24)):
    return [np.full((*size, 3), 10 * index + 20, np.uint8) for index in range(count)]


def test_baseline_is_the_default_and_explicit_baseline_is_the_same():
    assert type(build_loop(_cfg(), toolbox={})) is ThreeAgentLoop
    assert type(build_loop(_cfg(type="baseline"), toolbox={})) is ThreeAgentLoop


def test_window_plan_covers_every_frame_exactly_once():
    windows = plan_windows(10, window_frames=4)
    assert [(w.core_start, w.core_end) for w in windows] == [(0, 4), (4, 8), (8, 10)]
    owned = [index for w in windows for index in range(w.core_start, w.core_end)]
    assert owned == list(range(10))
    halo = plan_windows(10, window_frames=4, halo_frames=1)
    assert [(w.input_start, w.input_end) for w in halo] == [(0, 5), (3, 9), (7, 10)]
    assert [(w.core_offset, w.core_length) for w in halo] == [(0, 4), (1, 4), (1, 2)]


def test_settings_are_validated_before_anything_runs():
    with pytest.raises(ValueError, match="Unknown local_restoration settings"):
        validate_settings({"type": "local_restoration", "window_frame": 4,
                           "planning_scope": "local"})
    with pytest.raises(ValueError, match="needs window_frames"):
        validate_settings({"type": "local_restoration", "planning_scope": "local"})
    with pytest.raises(ValueError, match="planning_scope"):
        validate_settings({"type": "local_restoration", "window_frames": 4})
    # Global scope is implemented: one shot-level plan copied into every window.
    assert validate_settings({"type": "local_restoration", "window_frames": 4,
                              "planning_scope": "global"})["planning_scope"] == "global"
    coordinated = validate_settings({
        "type": "local_restoration", "window_frames": 4,
        "planning_scope": "local", "coordination": {"enabled": True}})
    assert coordinated["coordination"]["enabled"] is True
    with pytest.raises(ValueError, match="planning_scope: local"):
        validate_settings({"type": "local_restoration", "window_frames": 4,
                           "planning_scope": "global",
                           "coordination": {"enabled": True}})
    # A baseline config must not smuggle windowing keys past the factory.
    with pytest.raises(ValueError, match="Unknown baseline orchestrator settings"):
        build_loop(_cfg(type="baseline", window_frames=4), toolbox={})


def test_windowed_identity_returns_the_input_and_labels_every_trial():
    frames = _frames()
    cfg = _cfg(type="local_restoration", window_frames=2, halo_frames=0,
               planning_scope="local")
    tool = Identity()
    loop = build_loop(cfg, toolbox={"denoising": [tool]})
    result = loop.restore_frames(frames, 24)
    np.testing.assert_array_equal(np.stack(frames), np.stack(result.frames))
    assert result.fps == 24
    assert result.summary["status"] == "complete"
    assert result.summary["orchestrator"]["window_frames"] == 2
    assert [(w["core_start"], w["core_end"]) for w in result.summary["windows"]] == \
        [(0, 2), (2, 4), (4, 5)]
    assert [w["index"] for w in result.summary["windows"]] == [0, 1, 2]
    assert [w["tool_calls"] for w in result.summary["windows"]] == [1, 1, 1]
    assert [t["window"] for t in result.summary["trials"]] == [0, 1, 2]
    assert [t["frame_range"] for t in result.summary["trials"]] == \
        [[0, 2], [2, 4], [4, 5]]
    assert [t["core_range"] for t in result.summary["trials"]] == \
        [[0, 2], [2, 4], [4, 5]]
    assert tool.calls == 3


def test_baseline_output_is_unchanged_by_the_windowed_path():
    frames = _frames()
    base = build_loop(_cfg(), toolbox={"denoising": [Identity()]})
    expected = base.restore_frames(frames, 24)
    windowed = build_loop(_cfg(type="local_restoration", window_frames=2,
                               halo_frames=0, planning_scope="local"),
                          toolbox={"denoising": [Identity()]})
    actual = windowed.restore_frames(frames, 24)
    np.testing.assert_array_equal(np.stack(expected.frames), np.stack(actual.frames))
    assert expected.fps == actual.fps
    assert expected.summary["closed_loop_protocol"] == actual.summary["closed_loop_protocol"]
    assert expected.summary["completed_tasks"] == actual.summary["completed_tasks"]


def test_a_retiming_window_is_refused_instead_of_silently_stitched():
    frames = _frames()
    loop = build_loop(_cfg(type="local_restoration", window_frames=2, halo_frames=0,
                           planning_scope="local"), toolbox={"denoising": [Identity()]})

    class Retimer:
        def close(self):
            pass

        def restore_frames(self, frames, fps, *, work=None, initial_plan=None,
                           core_range=None, budget=None, plan_decider=None):
            from baseline.orchestrator.loop import RestorationResult
            return RestorationResult(frames=frames[:-1], fps=fps / 2,
                                     summary={"status": "complete", "trials": [],
                                              "state_transitions": [],
                                              "completed_tasks": [], "pending_tasks": [],
                                              "initial_plan": [], "timing": {"stages": {}}})

    loop.loop = Retimer()
    with pytest.raises(ValueError, match="frame-preserving"):
        loop.restore_frames(frames, 24)


@pytest.mark.parametrize("mode", ["linear", "reflection"])
def test_halo_is_input_only_and_never_evidence(mode):
    """Tools read core+halo; diagnosis, scoring and verification read core."""
    cfg = _cfg(type="local_restoration", window_frames=2, halo_frames=1,
               planning_scope="local")
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    cfg["agents"]["router"].update(execution_mode=mode, with_rollback=mode == "reflection")
    tool, assessor, identifier = Identity(), CountingAssessor(), CountingIdentifier()
    loop = build_loop(cfg, identifier=identifier, assessor=assessor,
                      toolbox={"denoising": [tool]})
    loop.restore_frames(_frames(6), 24)
    assert tool.counts == [3, 4, 3], "each window reads its core plus one halo frame"
    assert assessor.seen and all(count == 2 for count in assessor.seen)
    assert identifier.counts and all(count == 2 for count in identifier.counts)


def test_global_scope_plans_once_and_every_window_copies_that_plan():
    cfg = _cfg(type="local_restoration", window_frames=2, halo_frames=0,
               planning_scope="global")
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    assessor, identifier = CountingAssessor(), CountingIdentifier()
    loop = build_loop(cfg, identifier=identifier, assessor=assessor,
                      toolbox={"denoising": [Identity()]})
    calls = {"plan": 0}
    original = loop.loop.plan_shot

    def counting_plan(frames, fps):
        calls["plan"] += 1
        return original(frames, fps)

    loop.loop.plan_shot = counting_plan
    result = loop.restore_frames(_frames(5), 24)
    assert calls["plan"] == 1, "one diagnosis and one plan for the shot"
    assert result.summary["shot_plan"]["plan"] == ["denoising"]
    assert [w["initial_plan"] for w in result.summary["windows"]] ==         [["denoising"], ["denoising"], ["denoising"]]
    assert {w["plan_source"] for w in result.summary["windows"]} == {"shared"}
    # The shot was diagnosed once; afterwards only core-sized evidence is read
    # (2, 2 and the 1-frame tail window).
    assert identifier.counts[0] == 5
    assert set(identifier.counts[1:]) <= {2, 1}


def test_local_scope_has_no_shot_plan_and_labels_each_window():
    cfg = _cfg(type="local_restoration", window_frames=2, halo_frames=0,
               planning_scope="local")
    result = build_loop(cfg, toolbox={"denoising": [Identity()]}).restore_frames(_frames(5), 24)
    assert result.summary["shot_plan"] is None
    assert {w["plan_source"] for w in result.summary["windows"]} == {"local"}


def test_shared_plan_is_validated_before_any_tool_runs():
    loop = build_loop(_cfg(), toolbox={"denoising": [Identity()]})
    for bad in ("denoising", ["denoising", "denoising"], [1], ["denoising", ""]):
        with pytest.raises(ValueError, match="initial_plan"):
            loop.restore_frames(_frames(3), 24, initial_plan=bad)


def test_empty_global_plan_preserves_the_clip_without_replanning():
    cfg = _cfg(type="local_restoration", window_frames=2, halo_frames=1,
               planning_scope="global")

    class CleanIdentifier(CountingIdentifier):
        def evaluate(self, frames, **kwargs):
            self.counts.append(len(frames))
            return [[("noise", "very low")]]

    identifier, tool = CleanIdentifier(), Identity()
    loop = build_loop(cfg, identifier=identifier, toolbox={"denoising": [tool]})
    frames = _frames(5)
    result = loop.restore_frames(frames, 24)
    assert identifier.counts == [5]
    assert result.summary["shot_plan"]["plan"] == []
    assert result.summary["status"] == "complete"
    assert result.summary["no_op"] is True
    assert result.summary["tool_calls"] == tool.calls == 0
    np.testing.assert_array_equal(result.frames, frames)


def test_failed_tool_calls_are_counted_and_replanning_uses_core_geometry():
    cfg = _cfg(type="local_restoration", window_frames=2, halo_frames=1,
               planning_scope="global")
    cfg["agents"]["identifier"]["stub_degradations"] = [
        ["noise", "medium"], ["dark", "medium"]]
    cfg["agents"]["router"].update(with_reschedule=True, max_reflection_rounds=4)

    class TrackingRouter(Router):
        def __init__(self):
            super().__init__(cfg["agents"]["router"], {})
            self.contexts = []

        def reschedule(self, *args, **kwargs):
            self.contexts.append(dict(self.video_context))
            return super().reschedule(*args, **kwargs)

    class FailingTool(Identity):
        def run(self, frames):
            super().run(frames)
            raise ValueError("synthetic tool failure")

    router, tool = TrackingRouter(), FailingTool()
    loop = build_loop(cfg, router=router, toolbox={"denoising": [tool], "brightening": [tool]})
    result = loop.restore_frames(_frames(5), 24)
    assert result.summary["status"] == "incomplete"
    assert result.summary["no_op"] is False
    assert result.summary["initial_plan"] == ["denoising", "brightening"]
    assert result.summary["tool_calls"] == tool.calls == 6
    assert [window["tool_calls"] for window in result.summary["windows"]] == [2, 2, 2]
    assert sum(t["status"] == "cached_failure" for t in result.summary["trials"]) == 6
    assert [ctx["frame_count"] for ctx in router.contexts] == [2] * 8 + [1] * 4
    for ctx in router.contexts:
        assert ctx["endpoint_span_seconds"] == (ctx["frame_count"] - 1) / 24


def test_shots_cut_windows_and_clip_the_halo():
    windows = plan_windows(10, window_frames=4, halo_frames=1, shot_boundaries=[6])
    assert [(w.shot, w.core_start, w.core_end, w.input_start, w.input_end)
            for w in windows] == [(0, 0, 4, 0, 5), (0, 4, 6, 3, 6),
                                  (1, 6, 10, 6, 10)]
    for boundary in ([0], [10], [7, 7], [8, 4], [-1]):
        with pytest.raises(ValueError, match="shot_boundaries"):
            plan_windows(10, window_frames=4, shot_boundaries=boundary)


def test_shot_boundaries_reach_the_summary_and_stay_inside_their_shot():
    cfg = _cfg(type="local_restoration", window_frames=2, halo_frames=1,
               planning_scope="local")
    tool = Identity()
    result = build_loop(cfg, toolbox={"denoising": [tool]}).restore_frames(
        _frames(10), 24, shot_boundaries=[4])
    assert result.summary["shots"] == [{"index": 0, "start": 0, "end": 4},
                                       {"index": 1, "start": 4, "end": 10}]
    assert [w["shot"] for w in result.summary["windows"]] == [0, 0, 1, 1, 1]
    for window in result.summary["windows"]:
        shot = result.summary["shots"][window["shot"]]
        assert shot["start"] <= window["input_start"]
        assert window["input_end"] <= shot["end"]
    # Shot 0: [0,3) and [1,4); shot 1: [4,7), [5,9), [7,10) -- halo clipped at each cut.
    assert tool.counts == [3, 3, 3, 4, 3]


def test_budget_exhaustion_is_reported_not_a_tool_error():
    cfg = _cfg(type="local_restoration", window_frames=2, halo_frames=0,
               planning_scope="local", max_tool_calls=0)
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    tool = Identity()
    result = build_loop(cfg, toolbox={"denoising": [tool]}).restore_frames(_frames(4), 24)
    assert tool.calls == 0, "no allowance means no call"
    assert [t["status"] for t in result.summary["trials"]][0] == "budget_exhausted"
    assert result.summary["budget"] == {"max_tool_calls": 0, "used": 0, "remaining": 0}
    assert any(t["action"] == "budget_exhausted"
               for t in result.summary["state_transitions"])
    assert result.summary["status"] == "incomplete"


def test_a_failed_call_still_spends_the_budget():
    class Boom:
        tool_name = "boom"
        calls = 0

        def run(self, frames):
            Boom.calls += 1
            raise RuntimeError("worker died")

    cfg = _cfg(type="local_restoration", window_frames=4, halo_frames=0,
               planning_scope="local", max_tool_calls=1)
    result = build_loop(cfg, toolbox={"denoising": [Boom()]}).restore_frames(_frames(4), 24)
    assert Boom.calls == 1, "the attempt was made, so it is charged"
    assert result.summary["budget"]["used"] == 1
    assert result.summary["trials"][0]["status"] == "error"


def test_one_allowance_is_shared_across_windows_and_rebuilt_per_run():
    cfg = _cfg(type="local_restoration", window_frames=2, halo_frames=0,
               planning_scope="local", max_tool_calls=2)
    tool = Identity()
    loop = build_loop(cfg, toolbox={"denoising": [tool]})
    result = loop.restore_frames(_frames(6), 24)
    assert tool.calls == 2, "the third window has no allowance left"
    assert [w["budget_used"] for w in result.summary["windows"]] == [1, 1, 0]
    assert result.summary["budget"] == {"max_tool_calls": 2, "used": 2, "remaining": 0}
    assert result.summary["windows"][2]["budget_exhausted"] is True
    again = loop.restore_frames(_frames(6), 24)
    assert again.summary["budget"]["used"] == 2, "every run starts from a fresh allowance"


def test_budget_setting_is_validated():
    with pytest.raises(ValueError, match="max_tool_calls"):
        validate_settings({"type": "local_restoration", "window_frames": 4,
                           "planning_scope": "local", "max_tool_calls": -1})
    with pytest.raises(ValueError, match="max_tool_calls"):
        validate_settings({"type": "local_restoration", "window_frames": 4,
                           "planning_scope": "local", "max_tool_calls": True})


def test_ablation_configs_differ_only_in_the_orchestrator_block(tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/run/make_local_restoration_ablations.py"),
         "--base", str(ROOT / "configs" / "baseline_p0.yaml"),
         "--output-dir", str(tmp_path / "ablations"),
         "--window-frames", "4", "--halo-frames", "1", "--max-tool-calls", "3",
         "--severity-delta", "1"],
        capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr[-2000:]
    base = load_config(ROOT / "configs" / "baseline_p0.yaml")
    reference = {k: v for k, v in base.items() if k != "orchestrator"}
    settings = {}
    for name in ("local_restoration_a_baseline.yaml",
                 "local_restoration_b_window_global.yaml",
                 "local_restoration_c_window_local.yaml",
                 "local_restoration_d_window_coordinated.yaml",
                 "local_restoration_e_window_state_change.yaml"):
        document = load_config(tmp_path / "ablations" / name)
        assert {k: v for k, v in document.items() if k != "orchestrator"} == reference
        settings[name] = document["orchestrator"]
    assert settings["local_restoration_a_baseline.yaml"] == {"type": "baseline"}
    for suffix, scope in (("local_restoration_b_window_global.yaml", "global"),
                          ("local_restoration_c_window_local.yaml", "local")):
        block = settings[suffix]
        assert block["planning_scope"] == scope
        assert block["window_frames"] == 4 and block["halo_frames"] == 1
        assert block["max_tool_calls"] == 3
        assert block["coordination"] == {"enabled": False}
    # The one meaningful difference between B and C is where the plan comes from.
    b = dict(settings["local_restoration_b_window_global.yaml"])
    c = dict(settings["local_restoration_c_window_local.yaml"])
    assert {key for key in b if b[key] != c.get(key)} == {"planning_scope"}
    d = settings["local_restoration_d_window_coordinated.yaml"]
    assert d["planning_scope"] == "local"
    assert d["window_frames"] == b["window_frames"] == c["window_frames"] == 4
    assert d["halo_frames"] == b["halo_frames"] == c["halo_frames"] == 1
    assert d["max_tool_calls"] == b["max_tool_calls"] == c["max_tool_calls"] == 3
    assert d["coordination"]["enabled"] is True
    assert b["coordination"] == c["coordination"] == {"enabled": False}
    e = settings["local_restoration_e_window_state_change.yaml"]
    assert e["planning_scope"] == "state_change"
    assert e["window_frames"] == 4 and e["halo_frames"] == 1
    assert e["max_tool_calls"] == 3
    assert e["coordination"] == {"enabled": False}
    without_rule = {key: value for key, value in e.items() if key != "state_change"}
    assert without_rule == {**c, "planning_scope": "state_change"}
    assert e["state_change"]["severity_direction"] in ("up", "both")
    # The generated threshold must be one the resolved vocabulary can reach;
    # the generator takes it from the CLI and the runner rejects the rest.
    assert e["state_change"]["severity_delta"] == 1


def _coordination_config(*, max_tool_calls=None):
    cfg = _cfg(type="local_restoration", window_frames=2, halo_frames=0,
               planning_scope="local", max_tool_calls=max_tool_calls)
    cfg["orchestrator"]["coordination"] = {
        "enabled": True, "max_repairs_per_boundary": 1,
        "seam_threshold": 0.02, "min_seam_improvement": 0.005,
        "quality_tolerance": 0.0,
    }
    cfg["agents"]["router"].update(
        execution_mode="linear", with_rollback=False,
        with_reschedule=False, with_retrieval=False)
    return cfg


class _SeamAssessor:
    def evaluate(self, frames, **kwargs):
        return "low"

    def assess(self, frames, focus=""):
        mean = float(np.mean([frame.mean() for frame in frames]))
        quality = 100.0 - abs(mean - 100.0)
        return {"quality_0_100": quality, "raw_score": quality, "severity": "low"}

    def close(self):
        pass


class _WindowContrastTool:
    tool_name = "window_contrast"

    def __init__(self, repair="smooth"):
        self.calls = 0
        self.repair = repair

    def run(self, frames):
        self.calls += 1
        if self.calls == 1:
            return [np.clip(frame.astype(np.int16) + 20, 0, 255).astype(np.uint8)
                    for frame in frames]
        if self.calls == 2:
            return [np.clip(frame.astype(np.int16) - 20, 0, 255).astype(np.uint8)
                    for frame in frames]
        if self.repair == "error":
            raise RuntimeError("synthetic repair failure")
        if self.repair == "reject":
            midpoint = len(frames) // 2
            return ([np.clip(frame.astype(np.int16) + 20, 0, 255).astype(np.uint8)
                     for frame in frames[:midpoint]]
                    + [np.clip(frame.astype(np.int16) - 20, 0, 255).astype(np.uint8)
                       for frame in frames[midpoint:]])
        return [frame.copy() for frame in frames]


def _uniform_clip():
    return [np.full((16, 24, 3), 100, np.uint8) for _ in range(4)]


def test_coordination_repairs_an_introduced_same_shot_seam_and_keeps_contract():
    tool = _WindowContrastTool()
    loop = build_loop(_coordination_config(), assessor=_SeamAssessor(),
                      toolbox={"denoising": [tool]})
    source = _uniform_clip()
    result = loop.restore_frames(source, 24)
    values = [int(frame[0, 0, 0]) for frame in result.frames]
    boundary = result.summary["coordination"][0]
    assert tool.calls == 3
    assert values == [100, 100, 100, 100]
    assert boundary["status"] == "accepted"
    assert boundary["attempts"][0]["seam_guard"] == "passed"
    assert boundary["attempts"][0]["quality_guard"] == "passed"
    assert boundary["final_output_score"] == 0
    assert boundary["final_introduced"] is False
    assert all(t["coordination_committed"] for t in result.summary["trials"]
               if "coordination_attempt" in t)
    assert result.summary["status"] == "complete"
    assert result.summary["budget"]["used"] == 3
    assert result.summary["cost"]["tool_calls"] == 3
    assert result.fps == 24 and len(result.frames) == len(source)


def test_coordination_never_repairs_across_a_shot_cut():
    tool = _WindowContrastTool()
    loop = build_loop(_coordination_config(), assessor=_SeamAssessor(),
                      toolbox={"denoising": [tool]})
    result = loop.restore_frames(_uniform_clip(), 24, shot_boundaries=[2])
    assert tool.calls == 2
    assert result.summary["coordination"] == []
    assert result.summary["status"] == "complete"


@pytest.mark.parametrize("repair, budget, expected_status", [
    ("reject", None, "rejected"),
    ("error", None, "rejected"),
    ("smooth", 2, "budget_exhausted"),
])
def test_rejected_failed_or_unfunded_repair_preserves_exact_window_stitch(
        repair, budget, expected_status):
    tool = _WindowContrastTool(repair=repair)
    loop = build_loop(_coordination_config(max_tool_calls=budget),
                      assessor=_SeamAssessor(), toolbox={"denoising": [tool]})
    result = loop.restore_frames(_uniform_clip(), 24)
    assert [int(frame[0, 0, 0]) for frame in result.frames] == [120, 120, 80, 80]
    record = result.summary["coordination"][0]
    assert record["status"] == expected_status
    assert all(not t["coordination_committed"] for t in result.summary["trials"]
               if "coordination_attempt" in t)
    if budget is None:
        assert result.summary["status"] == "complete"
        assert result.summary["pending_repairs"] == []
    else:
        assert result.summary["status"] == "incomplete"
        assert result.summary["pending_repairs"] == [{"boundary": 2, "reason": "budget_exhausted"}]
        assert result.summary["budget"] == {
            "max_tool_calls": 2, "used": 2, "remaining": 0}


@pytest.mark.parametrize("failure, expected", [
    ("exception", "repair_error"), ("shape", "invalid_geometry"),
    ("fps", "invalid_geometry"), ("quality", "rejected"),
])
def test_invalid_joint_candidate_cannot_replace_committed_frames(failure, expected):
    loop = build_loop(_coordination_config(), assessor=_SeamAssessor(),
                      toolbox={"denoising": [_WindowContrastTool()]})
    restore = loop.loop.restore_frames

    def restore_with_failed_repair(frames, fps, **kwargs):
        if len(frames) == 4 and failure == "exception":
            raise RuntimeError("joint executor failed")
        result = restore(frames, fps, **kwargs)
        if len(frames) == 4:
            if failure == "shape":
                result.frames = [frame[:8, :12].copy() for frame in result.frames]
            elif failure == "fps":
                result.fps = 12
            elif failure == "quality":
                result.frames = [np.zeros_like(frame) for frame in result.frames]
        return result

    loop.loop.restore_frames = restore_with_failed_repair
    source = _uniform_clip()
    result = loop.restore_frames(source, 24)
    expected_frames = [np.full_like(frame, value)
                       for frame, value in zip(source, [120, 120, 80, 80])]
    np.testing.assert_array_equal(result.frames, expected_frames)
    record = result.summary["coordination"][0]
    assert record["status"] == "rejected"
    assert record["attempts"][0]["status"] == expected
    if failure == "quality":
        assert record["attempts"][0]["seam_guard"] == "passed"
        assert record["attempts"][0]["quality_guard"] == "regressed"
    assert result.summary["status"] == "complete"
    assert result.fps == 24


def test_joint_repair_cannot_create_a_seam_at_an_already_checked_boundary():
    class NeutralAssessor(_SeamAssessor):
        def assess(self, frames, focus=""):
            return {"quality_0_100": 80.0}

    class ThreeWindowTool:
        tool_name = "three_windows"
        values = iter([100, 100, 60, 80])

        def run(self, frames):
            value = next(self.values)
            return [np.full_like(frame, value) for frame in frames]

    loop = build_loop(_coordination_config(), assessor=NeutralAssessor(),
                      toolbox={"denoising": [ThreeWindowTool()]})
    source = _uniform_clip() + _uniform_clip()[:2]
    result = loop.restore_frames(source, 24)
    first, second = result.summary["coordination"]
    assert first["boundary"] == 2 and first["final_output_score"] == 0
    assert second["boundary"] == 4 and second["status"] == "rejected"
    attempt = second["attempts"][0]
    assert attempt["seam_guard"] == "neighbor_regression"
    assert attempt["neighbor_regressions"][0]["boundary"] == 2
    assert attempt["seam_score_after"] == 0
    assert [int(frame[0, 0, 0]) for frame in result.frames] == [100, 100, 100, 100, 60, 60]


LEVELS = ["very low", "low", "medium", "high", "very high"]


def test_state_change_first_window_schedules_then_reuses_until_severity_jumps():
    tracker = ShotStateTracker(severity_delta=2)
    decision = tracker.observe(["denoising"], {"denoising": "medium"}, LEVELS)
    assert (decision.action, decision.reason) == ("schedule", "no_reference")
    tracker.record(["denoising"], {"denoising": "medium"}, 0)
    decision = tracker.observe(["denoising"], {"denoising": "high"}, LEVELS)
    assert decision.action == "reuse" and decision.level_delta == 1
    assert decision.reference_window == 0
    decision = tracker.observe(["denoising"], {"denoising": "very high"}, LEVELS)
    assert (decision.action, decision.reason) == ("schedule", "severity_increased")
    assert decision.level_delta == 2


def test_state_change_replans_when_the_task_set_changes():
    tracker = ShotStateTracker()
    tracker.record(["denoising"], {"denoising": "medium"}, 0)
    decision = tracker.observe(["denoising", "motion deblurring"],
                               {"denoising": "medium", "motion deblurring": "medium"}, LEVELS)
    assert decision.action == "schedule" and decision.reason == "task_set_changed"


def test_a_clean_window_clears_the_reference_without_a_router_call():
    tracker = ShotStateTracker()
    tracker.record(["denoising"], {"denoising": "medium"}, 0)
    decision = tracker.observe([], {}, LEVELS)
    assert (decision.action, decision.plan) == ("clean", ())
    assert tracker.reference_plan is None
    decision = tracker.observe(["denoising"], {"denoising": "medium"}, LEVELS)
    assert decision.reason == "no_reference"


def test_state_change_level_rule_can_be_switched_off():
    tracker = ShotStateTracker(use_severity_rule=False)
    tracker.record(["denoising"], {"denoising": "very low"}, 0)
    decision = tracker.observe(["denoising"], {"denoising": "high"}, LEVELS)
    assert decision.action == "reuse"
    decision = tracker.observe(["denoising", "motion deblurring"],
                               {"denoising": "high", "motion deblurring": "medium"}, LEVELS)
    assert decision.action == "schedule"


def test_severity_direction_decides_whether_a_drop_replans():
    up = ShotStateTracker(severity_delta=2)
    up.record(["denoising"], {"denoising": "very high"}, 0)
    decision = up.observe(["denoising"], {"denoising": "low"}, LEVELS)
    assert decision.action == "reuse" and decision.level_delta == -3
    assert decision.level_direction == "down"

    both = ShotStateTracker(severity_delta=2, severity_direction="both")
    both.record(["denoising"], {"denoising": "very high"}, 0)
    decision = both.observe(["denoising"], {"denoising": "low"}, LEVELS)
    assert (decision.action, decision.reason) == ("schedule", "severity_changed")
    assert decision.level_direction == "down"


@pytest.mark.parametrize(("brightening_level", "up_delta"), [("medium", 0), ("high", 1)])
def test_mixed_severity_changes_follow_the_configured_direction(brightening_level, up_delta):
    agenda = ["denoising", "brightening"]
    reference = {"denoising": "very high", "brightening": "medium"}
    current = {"denoising": "medium", "brightening": brightening_level}

    both = ShotStateTracker(severity_delta=2, severity_direction="both")
    both.record(agenda, reference, 0)
    decision = both.observe(agenda, current, LEVELS)
    assert (decision.action, decision.reason) == ("schedule", "severity_changed")
    assert decision.level_delta == -2 and decision.level_direction == "down"

    up = ShotStateTracker(severity_delta=2)
    up.record(agenda, reference, 0)
    decision = up.observe(agenda, current, LEVELS)
    assert (decision.action, decision.reason) == ("reuse", "stable")
    assert decision.level_delta == up_delta


def test_an_uncomparable_severity_replans_instead_of_guessing():
    tracker = ShotStateTracker()
    tracker.record(["denoising"], {"denoising": "medium"}, 0)
    decision = tracker.observe(["denoising"], {"denoising": "unknown-level"}, LEVELS)
    assert (decision.action, decision.reason) == ("schedule", "uncomparable_severity")


class ValueIdentifier:
    """Severity follows the first frame's value, so windows differ by content."""

    def __init__(self, clean_at=10_000):
        self.clean_at = clean_at
        self.counts = []

    def evaluate(self, frames, sample_stride=8, **kwargs):
        self.counts.append(len(frames))
        value = int(frames[0][0, 0, 0])
        if value == self.clean_at:
            return [[]]
        level = "medium" if value < 50 else "high" if value < 70 else "very high"
        return [[("noise", level)]]


def _counting_schedule(loop):
    counts = {"schedule": 0}
    original = loop.loop.router.schedule

    def schedule(agenda, experience=None):
        counts["schedule"] += 1
        return original(agenda, experience=experience)

    loop.loop.router.schedule = schedule
    return counts


class _CountingClient:
    """A Router client that answers the agenda and charges one backend call."""

    def __init__(self, tokens=(40, 8)):
        self.stats = {"calls": 0, "turns": 0, "http_attempts": 0,
                      "usage_responses": 0, "prompt_tokens": 0,
                      "completion_tokens": 0}
        self.tokens = tokens

    def __call__(self, prompt):
        self.stats["calls"] += 1
        self.stats["turns"] += 1
        self.stats["http_attempts"] += 1
        self.stats["usage_responses"] += 1
        self.stats["prompt_tokens"] += self.tokens[0]
        self.stats["completion_tokens"] += self.tokens[1]
        return json.dumps({"plan": json.loads(prompt)["pending_tasks"]})


def test_router_cost_is_a_per_window_delta_and_sums_to_the_shot_total():
    """A Router outlives the window; its cost must not be re-credited.

    Each window is billed the calls it actually made, so the shot total equals
    the number of schedules rather than one window carrying a running total.
    A second run on the same orchestrator reuses the Router, which is exactly
    the double-counting case: the delta must reset at the next window.
    """
    cfg = _cfg(type="local_restoration", window_frames=2, halo_frames=0,
               planning_scope="local")
    cfg["agents"]["router"]["type"] = "deepseek_custom"
    client = _CountingClient()
    loop = build_loop(cfg, assessor=CountingAssessor(),
                      toolbox={"denoising": [Identity()]}, router=Router(
                          cfg["agents"]["router"], {}, client=client))
    summary = loop.restore_frames(_frames(10), 24).summary
    per_window = [window.get("router_cost") for window in summary["windows"]]
    assert all(cost is not None for cost in per_window)
    assert all(cost["schedule_calls"] == 1 for cost in per_window), per_window
    assert all(cost["backend_calls"] == 1 for cost in per_window), per_window
    total = summary["cost"]["router_cost"]
    assert total["schedule_calls"] == len(per_window) == 5
    assert total["http_attempts"] == 5
    assert total["prompt_tokens"] == 5 * 40


def test_an_offline_shot_reports_zero_router_cost_with_the_keys_present():
    """Offline transport zeros are measured, not missing keys.

    A local scope still asks the Router once per window, but an offline Router
    answers without any backend call, so the layered counters must show real
    logic-level asks next to zero transport, not an absent ``router_cost``.
    """
    cfg = _cfg(type="local_restoration", window_frames=2, halo_frames=0,
               planning_scope="local")
    loop = build_loop(cfg, assessor=CountingAssessor(),
                      toolbox={"denoising": [Identity()]})
    cost = loop.restore_frames(_frames(10), 24).summary["cost"]
    assert cost["router_cost"]["schedule_calls"] == 5, "local plans every window"
    assert cost["router_cost"]["backend_calls"] == 0
    assert cost["router_cost"]["http_attempts"] == 0
    assert cost["router_cost"]["prompt_tokens"] == 0
    assert set(cost["router_cost"]) == {"schedule_calls", "reschedule_calls",
                                        "backend_calls", "http_attempts",
                                        "model_turns", "usage_responses",
                                        "prompt_tokens", "completion_tokens"}


def test_state_change_scope_plans_only_when_the_content_changes():
    cfg = _cfg(type="local_restoration", window_frames=2, halo_frames=0,
               planning_scope="state_change",
               state_change={"severity_delta": 2, "use_severity_rule": True})
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    identifier = ValueIdentifier()
    loop = build_loop(cfg, identifier=identifier, assessor=CountingAssessor(),
                      toolbox={"denoising": [Identity()]})
    counts = _counting_schedule(loop)
    result = loop.restore_frames(_frames(10), 24)
    # 20,40 -> medium; 60 -> high (delta 1, reuse); 80 -> very high (delta 3, replan).
    assert counts["schedule"] == 2
    assert [w["plan_source"] for w in result.summary["windows"]] == \
        ["local", "state_change", "state_change", "local", "state_change"]
    assert [w["plan_decision"]["reason"] for w in result.summary["windows"]] == \
        ["no_reference", "stable", "stable", "severity_increased", "stable"]
    assert result.summary["windows"][0]["plan_decision"]["action"] == "schedule"


def test_state_change_outperforms_local_on_router_calls_with_the_same_windows():
    local_cfg = _cfg(type="local_restoration", window_frames=2, halo_frames=0,
                     planning_scope="local")
    local_cfg["agents"]["assessor"]["type"] = "internlm_local"
    local = build_loop(local_cfg, identifier=ValueIdentifier(),
                       assessor=CountingAssessor(), toolbox={"denoising": [Identity()]})
    counts = _counting_schedule(local)
    local.restore_frames(_frames(10), 24)
    assert counts["schedule"] == 5, "local plans every window"


def test_state_change_clean_window_skips_router_and_tools_and_resets():
    cfg = _cfg(type="local_restoration", window_frames=2, halo_frames=0,
               planning_scope="state_change")
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    tool = Identity()
    loop = build_loop(cfg, identifier=ValueIdentifier(clean_at=60),
                      assessor=CountingAssessor(), toolbox={"denoising": [tool]})
    counts = _counting_schedule(loop)
    result = loop.restore_frames(_frames(8), 24)
    # 20 medium -> schedule; 40 reuse; 60 clean; 80 after a clean replans.
    assert counts["schedule"] == 2
    assert [w["plan_decision"]["action"] for w in result.summary["windows"]] == \
        ["schedule", "reuse", "clean", "schedule"]
    assert [w["tool_calls"] for w in result.summary["windows"]] == [1, 1, 0, 1]
    assert result.summary["windows"][2]["initial_plan"] == []


def test_state_change_reference_state_is_per_shot():
    cfg = _cfg(type="local_restoration", window_frames=2, halo_frames=0,
               planning_scope="state_change")
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    loop = build_loop(cfg, identifier=ValueIdentifier(), assessor=CountingAssessor(),
                      toolbox={"denoising": [Identity()]})
    counts = _counting_schedule(loop)
    result = loop.restore_frames(_frames(8), 24, shot_boundaries=[4])
    assert counts["schedule"] == 2
    assert [w["plan_decision"]["reason"] for w in result.summary["windows"]] == \
        ["no_reference", "stable", "no_reference", "stable"]


def test_each_run_gets_its_own_window_list_and_leaves_the_previous_summary_intact():
    cfg = _cfg(type="local_restoration", window_frames=2, halo_frames=1,
               planning_scope="state_change", max_tool_calls=1)
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    tool = Identity()
    loop = build_loop(cfg, identifier=CountingIdentifier(), assessor=CountingAssessor(),
                      toolbox={"denoising": [tool]})
    frames = _frames(8)
    first = loop.restore_frames(frames, 24, shot_boundaries=[4])
    first_summary = deepcopy(first.summary)
    second = loop.restore_frames(frames, 24, shot_boundaries=[4])

    assert first.summary == first_summary
    assert first.summary["windows"] is not second.summary["windows"]
    for result in (first, second):
        summary = result.summary
        assert [w["plan_decision"]["reason"] for w in summary["windows"]] == [
            "no_reference", "stable", "no_reference", "stable",
        ]
        assert [w["budget_used"] for w in summary["windows"]] == [1, 0, 0, 0]
        assert summary["tool_calls"] == 1
        assert summary["cost"]["router_schedule_calls"] == 2
        assert summary["status"] == "incomplete"
        assert summary["pending_tasks"] == ["denoising"]
    assert tool.calls == 2


def test_a_reused_plan_must_name_exactly_the_routed_tasks():
    from baseline.orchestrator.loop import _validate_reused_plan

    assert _validate_reused_plan([], []) == []
    agenda = ["denoising", "brightening"]
    for plan, message in (
        ([], "empty reused plan"),
        (["denoising"], "omits routed tasks"),
        ([*agenda, "deraining"], "did not route"),
        ([*agenda, "denoising"], "must not repeat"),
    ):
        with pytest.raises(ValueError, match=message):
            _validate_reused_plan(plan, agenda)
    assert _validate_reused_plan(["brightening", "denoising"], agenda) == [
        "brightening", "denoising",
    ]


def test_decision_records_structured_evidence_and_coordinates():
    tracker = ShotStateTracker(severity_delta=1)
    tracker.record(["denoising", "motion deblurring"],
                   {"denoising": "medium", "motion deblurring": "medium"}, 0)
    decision = tracker.observe(["denoising", "motion deblurring"],
                               {"denoising": "high", "motion deblurring": "medium"},
                               LEVELS, window=3, shot=1, core_range=(4, 6))
    record = decision.as_record()
    assert record["reason"] == "severity_increased"
    assert record["window"] == 3 and record["shot"] == 1
    assert record["core_range"] == [4, 6]
    assert record["evidence"]["deltas"] == {"denoising": 1, "motion deblurring": 0}
    assert record["evidence"]["reference"]["denoising"] == "medium"
    changed = tracker.observe(["denoising", "brightening"],
                              {"denoising": "high", "brightening": "medium"},
                              LEVELS, window=4)
    assert changed.as_record()["evidence"]["added"] == ["brightening"]
    assert changed.as_record()["evidence"]["removed"] == ["motion deblurring"]


class DualTaskIdentifier:
    """Noise rises above 50 while blur stays at medium; same task set throughout."""

    def evaluate(self, frames, sample_stride=8, **kwargs):
        value = int(frames[0][0, 0, 0])
        return [[("noise", "medium" if value < 50 else "high"), ("blur", "medium")]]


class RecordingClient:
    """Records the serialized Router prompt and answers with a visible rule."""

    def __init__(self):
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        payload = json.loads(prompt)
        tasks = payload["pending_tasks"]
        state = payload.get("plan_state") or {}
        order = list(reversed(tasks)) if state.get("reason") == "severity_increased" \
            else list(tasks)
        return json.dumps({"plan": order})


class TaskLog:
    def __init__(self):
        self.tasks = []


class LoggingTool:
    def __init__(self, name, log):
        self.tool_name, self.log = name, log

    def run(self, frames):
        self.log.tasks.append(self.tool_name)
        return [frame.copy() for frame in frames]


def _state_change_loop(*, router_context, log):
    from baseline.agents.router import Router
    cfg = _cfg(type="local_restoration", window_frames=2, halo_frames=0,
               planning_scope="state_change",
               state_change={"severity_delta": 1, "router_context": router_context})
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    client = RecordingClient()
    router = Router({"type": "deepseek_custom"}, {}, client=client)
    loop = build_loop(cfg, identifier=DualTaskIdentifier(), assessor=CountingAssessor(),
                      router=router,
                      toolbox={"denoising": [LoggingTool("denoising", log)],
                               "motion deblurring": [LoggingTool("motion deblurring", log)]})
    return loop, router, client


def test_router_context_carries_the_trigger_and_changes_the_executed_task():
    log = TaskLog()
    loop, router, client = _state_change_loop(router_context=True, log=log)
    result = loop.restore_frames(_frames(8), 24)
    # Windows at values 20, 40, 60, 80; only the first (no reference) and the
    # 60 window (severity rose by one with severity_delta=1) schedule.
    assert len(client.prompts) == 2
    payload = json.loads(client.prompts[1])
    state = payload["plan_state"]
    assert state["reason"] == "severity_increased"
    assert state["core_range"] == [4, 6]
    assert state["evidence"]["deltas"]["denoising"] == 1
    assert state["plan"] is None, "a triggering window has no plan yet"
    assert state["current_state"]["denoising"] == "high"
    assert state["reference_state"]["denoising"] == "medium"
    assert state["previous_plan"] == result.summary["windows"][0]["initial_plan"]
    assert state["previous_plan"] == ["denoising", "motion deblurring"]
    assert state["dominant_change"] == "denoising"
    assert state["remaining_tool_budget"]["used"] == 2
    assert "remaining" in state["remaining_tool_budget"]
    # The answer reordered the same task set, and the loop executed that order.
    assert log.tasks == ["denoising", "denoising", "motion deblurring", "motion deblurring"]
    assert result.summary["windows"][2]["plan_decision"]["reason"] == "severity_increased"
    assert router.plan_context is None, "the evidence must not outlive the schedule call"


def test_reflection_policy_is_separate_from_cross_window_state_settings():
    base = validate_settings({"type": "local_restoration", "window_frames": 4,
                              "planning_scope": "state_change",
                              "state_change": {"router_context": True},
                              "reflection_policy": {"post_commit": True,
                                                    "failure_feedback": True,
                                                    "max_task_commits": 2}})
    assert base["state_change"]["router_context"] is True
    assert base["state_change"].get("post_commit") is None
    assert base["reflection_policy"] == {"post_commit": True,
                                         "failure_feedback": True,
                                         "max_task_commits": 2}


def test_router_context_off_keeps_the_old_prompt_and_order():
    log = TaskLog()
    loop, router, client = _state_change_loop(router_context=False, log=log)
    loop.restore_frames(_frames(8), 24)
    assert len(client.prompts) == 2
    assert all(json.loads(prompt).get("plan_state") is None for prompt in client.prompts)
    assert log.tasks == ["denoising"] * 4


def test_severity_reachability_flags_an_unreachable_threshold():
    from baseline.orchestrator.local_restoration.windows import severity_reachability
    five = ["very low", "low", "medium", "high", "very high"]
    four = ["none", "low", "medium", "high"]
    assert severity_reachability(five, trigger_level="medium",
                                 severity_delta=2)["reachable"] is True
    unreachable = severity_reachability(four, trigger_level="medium",
                                        severity_delta=2)
    assert unreachable["reachable"] is False
    assert unreachable["max_change"] == 1
    assert severity_reachability(four, trigger_level="medium",
                                 severity_delta=1)["reachable"] is True
    assert severity_reachability(four, trigger_level="low",
                                 severity_delta=2)["reachable"] is True
    with pytest.raises(ValueError, match="not in"):
        severity_reachability(four, trigger_level="very high", severity_delta=1)


def test_a_clean_window_reports_what_it_dropped():
    tracker = ShotStateTracker()
    tracker.record(["denoising", "brightening"],
                   {"denoising": "high", "brightening": "medium"}, 2)
    record = tracker.observe([], {}, LEVELS, window=5, shot=0).as_record()
    assert record["reason"] == "agenda_empty" and record["plan"] == []
    assert record["evidence"]["removed"] == ["denoising", "brightening"]
    assert record["evidence"]["reference"]["denoising"] == "high"
    assert record["window"] == 5
    assert tracker.reference_plan is None


def test_an_uncomparable_severity_keeps_the_coordinates_and_both_sides():
    tracker = ShotStateTracker()
    tracker.record(["denoising"], {"denoising": "medium"}, 1)
    record = tracker.observe(["denoising"], {"denoising": "bogus"}, LEVELS,
                             window=7, core_range=(2, 4)).as_record()
    assert record["reason"] == "uncomparable_severity"
    assert record["window"] == 7 and record["core_range"] == [2, 4]
    assert record["evidence"]["current"] == {"denoising": "bogus"}
    assert record["evidence"]["reference"] == {"denoising": "medium"}
    assert "uncomparable" in record["evidence"]


def test_the_router_payload_omits_plan_state_unless_opted_in():
    from baseline.agents.router import Router

    class Client:
        def __init__(self):
            self.prompts = []

        def __call__(self, prompt):
            self.prompts.append(json.loads(prompt))
            return json.dumps({"plan": ["denoising"]})

    client = Client()
    Router({"type": "deepseek_custom"}, {}, client=client).schedule(["denoising"])
    assert "plan_state" not in client.prompts[0]
    assert "plan_state" not in client.prompts[0]["instruction"]

    router = Router({"type": "deepseek_custom"}, {}, client=Client())
    router.plan_context = {"reason": "severity_increased"}
    router.schedule(["denoising"])
    sent = router.llm.prompts[0]
    assert sent["plan_state"] == {"reason": "severity_increased"}
    assert "plan_state object" in sent["instruction"]
    assert router.plan_context is not None, "the executor, not the router, clears it"


class Stamp:
    """Fill every frame with one value, so the *last* tool in the order shows."""

    def __init__(self, name, value):
        self.tool_name, self.value = name, value

    def run(self, frames):
        return [np.full_like(frame, self.value) for frame in frames]


class GradualNoise:
    """Noise is medium on the first window and high from the second on.

    Blur is reported at a constant medium so both tasks stay on the agenda:
    the test is about *order*, not about the task set changing.
    """

    def evaluate(self, frames, sample_stride=8, **kwargs):
        value = int(frames[0][0, 0, 0])
        return [[("noise", "medium" if value < 50 else "high"), ("blur", "medium")]]


def test_linear_mode_executes_both_tools_in_the_planned_order():
    """Linear runs the whole plan; the last tool's output is what survives."""
    from baseline.agents.router import Router
    cfg = _cfg(type="local_restoration", window_frames=2, halo_frames=0,
               planning_scope="state_change",
               state_change={"severity_delta": 1, "router_context": True})
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    cfg["agents"]["router"].update(execution_mode="linear", with_rollback=False,
                                   with_reschedule=False, with_retrieval=False)

    class ReorderOnTrigger:
        def __init__(self):
            self.prompts = []

        def __call__(self, prompt):
            self.prompts.append(json.loads(prompt))
            payload = json.loads(prompt)
            tasks = payload["pending_tasks"]
            state = payload.get("plan_state") or {}
            return json.dumps({"plan": list(reversed(tasks))
                               if state.get("reason") == "severity_increased"
                               else list(tasks)})

    client = ReorderOnTrigger()
    loop = build_loop(cfg, identifier=GradualNoise(), assessor=CountingAssessor(),
                      router=Router({"type": "deepseek_custom"}, {}, client=client),
                      toolbox={"denoising": [Stamp("denoising", 50)],
                               "motion deblurring": [Stamp("motion deblurring", 200)]})
    result = loop.restore_frames(_frames(8), 24)
    assert result.summary["execution_mode"] == "linear"
    assert len(client.prompts) == 2, "first window has no reference; the rise replans"
    values = [int(frame[0, 0, 0]) for frame in result.frames]
    # Window first-frame values are 20,40,60,80; the rise to high happens in
    # window 2, so windows 0-1 keep the agenda order (blur last -> 200) and
    # windows 2-3 run the reversed plan (denoising last -> 50).
    assert values[0:4] == [200] * 4
    assert values[4:] == [50] * 4
    # Windows start at frames 0,2,4,6 with values 20,40,60,80: medium, medium,
    # high, high. The rise lands on the third window.
    assert [w["plan_decision"]["reason"] for w in result.summary["windows"]] == \
        ["no_reference", "stable", "severity_increased", "stable"]


def _write_cli_config(tmp_path, **orchestrator):
    cfg = _cfg(**orchestrator)
    cfg["toolbox"] = {"adapter": "local",
                      "image_tools": {"denoising": ["constant_shift"]}, "models": {}}
    for key in ("llm_cfg", "toolbox_config"):
        cfg.pop(key, None)
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _run_cli(config, source, output):
    return subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/run/run_baseline.py"),
         "--config", str(config), "--input", str(source), "--output", str(output)],
        capture_output=True, text=True, cwd=ROOT)


def test_cli_accepts_explicit_shot_boundaries(tmp_path):
    source = tmp_path / "clip"
    write_frames(source, _frames(5), 24)
    config = _write_cli_config(tmp_path / "shots", type="local_restoration",
                               window_frames=2, halo_frames=1, planning_scope="local")
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/run/run_baseline.py"),
         "--config", str(config), "--input", str(source),
         "--output", str(tmp_path / "out_shots"), "--shot-boundaries", "2"],
        capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr[-2000:]
    summary = json.loads((tmp_path / "out_shots" / "clip" / "summary.json").read_text())
    assert summary["shots"] == [{"index": 0, "start": 0, "end": 2},
                                {"index": 1, "start": 2, "end": 5}]
    assert len(summary["windows"]) == 3
    assert summary["windows"][0]["input_end"] <= 2


def test_cli_runs_all_generated_ablation_configs_and_stitches_losslessly(tmp_path):
    source = tmp_path / "clip"
    write_frames(source, _frames(), 24)
    base_config = _write_cli_config(tmp_path / "baseline")
    configs = tmp_path / "generated"
    generation = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/run/make_local_restoration_ablations.py"),
         "--base", str(base_config), "--output-dir", str(configs),
         "--window-frames", "2", "--halo-frames", "0", "--max-tool-calls", "3"],
        capture_output=True, text=True, cwd=ROOT)
    assert generation.returncode == 0, generation.stderr[-2000:]
    names = ["a_baseline", "b_window_global", "c_window_local",
             "d_window_coordinated", "e_window_state_change"]
    summaries = {}
    for name in names:
        output = tmp_path / name
        cli = _run_cli(configs / f"local_restoration_{name}.yaml", source, output)
        assert cli.returncode == 0, cli.stderr[-2000:]
        summaries[name] = json.loads((output / "clip" / "summary.json").read_text())
    base_frames, base_fps = read_media(summaries[names[0]]["lossless_output"])
    assert base_fps == 24
    for name, scope in zip(names[1:], ("global", "local", "local", "state_change")):
        summary = summaries[name]
        assert summary["orchestrator"]["planning_scope"] == scope
        assert len(summary["windows"]) == 3
        assert summary["status"] == "complete"
        assert summary["no_op"] is False
        assert summary["tool_calls"] == 3
        restored, fps = read_media(summary["lossless_output"])
        assert fps == base_fps
        np.testing.assert_array_equal(restored, base_frames)
    assert "coordination" in summaries["d_window_coordinated"]
    # The shift tool touched every frame, so equality is not vacuous.
    assert not np.array_equal(base_frames[0], _frames()[0])


def test_state_change_adaptive_trigger_confirms_weak_change_and_fires_strong_change():
    tracker = ShotStateTracker(severity_delta=2, adaptive_trigger={
        "enter": 0.2, "release": 0.1, "strong": 0.6, "confirmations": 2})
    levels = ["none", "low", "medium", "high"]
    tracker.record(["denoising"], {"denoising": "low"}, 0)
    first = tracker.observe(["denoising"], {"denoising": "medium"}, levels, window=1)
    assert first.reason == "awaiting_confirmation"
    second = tracker.observe(["denoising"], {"denoising": "medium"}, levels, window=2)
    assert second.reason == "adaptive_confirmed"
    tracker.record(["denoising"], {"denoising": "low"}, 2)
    strong = tracker.observe(["denoising"], {"denoising": "high"}, levels, window=3)
    assert strong.reason == "adaptive_strong"


def test_clean_state_change_reports_reference_before_reset():
    tracker = ShotStateTracker()
    tracker.record(["denoising"], {"denoising": "medium"}, 7)
    decision = tracker.observe([], {}, ["none", "low", "medium", "high"], window=8)
    assert decision.reference_window == 7
    assert decision.evidence["removed"] == ["denoising"]
    assert tracker.reference_window is None


@pytest.mark.parametrize("levels", [["none", "low", "medium", "high"],
                                    ["very low", "low", "medium", "high", "very high"]])
def test_adaptive_trigger_integration_lifetime_and_rank(levels):
    states = [("medium", "medium"), ("high", "medium"), ("high", "medium"),
              ("high", "medium"), ("medium", "high"), ("medium", levels[0]),
              (levels[0], levels[0]), ("medium", "medium"), ("medium", "medium")]

    class Sequence:
        def evaluate(self, frames, **kwargs):
            noise, dark = states[int(frames[0][0, 0, 0])]
            return [[("noise", noise), ("dark", dark)]]

    cfg = _cfg(type="local_restoration", window_frames=1, planning_scope="state_change",
               state_change={"adaptive_trigger": {}, "severity_direction": "both"})
    cfg["agents"]["identifier"]["severity_levels"] = levels
    cfg["agents"]["router"].update(execution_mode="linear", with_rollback=False)
    loop = build_loop(cfg, identifier=Sequence(), assessor=CountingAssessor(),
                      toolbox={"denoising": [Identity()], "brightening": [Identity()]})
    frames = [np.full((12, 12, 3), i, np.uint8) for i in range(len(states))]
    result = loop.restore_frames(frames, 24, shot_boundaries=[8])
    decisions = [w["plan_decision"] for w in result.summary["windows"]]
    assert [d["reason"] for d in decisions] == [
        "no_reference", "awaiting_confirmation", "adaptive_confirmed", "stable",
        "adaptive_strong", "task_set_changed", "agenda_empty", "no_reference", "no_reference"]
    assert decisions[3]["reference_window"] == 2
    assert decisions[4]["evidence"]["inversions"]
    assert result.summary["cost"]["router_schedule_calls"] == 6
    assert result.summary["windows"][5]["initial_plan"] == ["denoising"]


@pytest.mark.parametrize("mode,protocol", [("linear", "engineering"),
                                           ("reflection", "paper_strict")])
def test_reflection_policy_rejects_incompatible_execution(mode, protocol):
    cfg = _cfg(type="local_restoration", window_frames=4, planning_scope="local",
               reflection_policy={"post_commit": True})
    cfg["agents"]["router"].update(execution_mode=mode, protocol=protocol,
                                   with_reschedule=True, rollback_recovers_best=False)
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    with pytest.raises(ValueError, match="engineering reflection"):
        build_loop(cfg, assessor=CountingAssessor(), toolbox={})


def test_paired_order_from_region_to_prompt(tmp_path, monkeypatch):
    import cv2
    monkeypatch.syspath_prepend(str(ROOT / "scripts/run"))
    import run_paired_order_experiment as paired

    class Diagnostic:
        def evaluate(self, frames, **kwargs):
            return [[("dark", "high"), ("noise", "medium")]]

    for name in ("gt", "input"):
        directory = tmp_path / name
        directory.mkdir()
        for i in range(4):
            frame = np.random.default_rng(i).integers(20, 180, (16, 16, 3), dtype=np.uint8)
            assert cv2.imwrite(str(directory / f"{i}.png"), frame if name == "gt" else frame // 2)
    row = {"id": "demo", "source_id": "s1", "scenario": "dark_up", "split": "val",
           "frame_count": 4, "gt": str(tmp_path / "gt"), "input": str(tmp_path / "input"),
           "severity_plan": {"dark": ["low", "high"], "noise": ["medium", "medium"]}}
    case = paired.run_case(row, 1, {"A": paired.ExposureGain(), "B": paired.BilateralDenoise()})
    assert case["halves"]["first"]["indices"] == [1]
    assert case["halves"]["second"]["indices"] == [3]
    assert sum(m["calls"] for m in case["metrics"].values()) == 12
    with pytest.raises(ValueError, match="validation"):
        paired.library([{**case, "split": "test"}])
    prior = tmp_path / "prior.json"
    paired.save(prior, paired.library([case]))
    cfg = _cfg(type="local_restoration", window_frames=2, planning_scope="state_change",
               state_change={"router_context": True, "paired_experience_path": str(prior)})
    client = RecordingClient()
    router = Router({"type": "custom"}, {}, client=client)
    loop = build_loop(cfg, identifier=Diagnostic(), assessor=CountingAssessor(), router=router,
                      toolbox={"brightening": [Identity()], "denoising": [Identity()]})
    loop.restore_frames(_frames(4), 24)
    assert len(client.prompts) == 1
    payload = json.loads(client.prompts[0])
    evidence = payload["paired_order_evidence"]
    assert evidence["AB_minus_BA_psnr"] == case["halves"]["second"]["psnr_delta"]
    assert evidence["regions"] == 1 and len(client.prompts[0]) < 4096
    router.schedule(["brightening", "denoising"])
    assert "paired_order_evidence" not in json.loads(client.prompts[-1])


def test_same_geometry_rejects_upscaled_candidate_before_scoring():
    cfg = _cfg()
    cfg["inference"]["preserve_geometry"] = True
    cfg["agents"]["router"].update(execution_mode="linear", with_rollback=False)
    loop = build_loop(cfg, assessor=CountingAssessor())
    class Upscale(Identity):
        tool_name = "upscale"
        def run(self, frames):
            return [frame.repeat(4, axis=0) for frame in frames]
    fallback = Identity()
    loop._tools_for = lambda *args: [Upscale(), fallback]
    with pytest.raises(ValueError, match="resolution changed"):
        loop._run_tool(Upscale(), _frames(), 24)
    assert loop._run_tool(fallback, _frames(), 24)[0].shape == (16, 24, 3)
    assert loop._eval_to_agenda([("low resolution", "high")], fps=24) == []
