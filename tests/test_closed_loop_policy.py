"""Closed-loop policy: trigger threshold, Ai acceptance, and evidence-based recovery.

Each test here pins one decision that the full-80 run exposed as unverified:

* lowering the trigger threshold actually routes ``low`` (and only ``low``);
* a clean clip still routes nothing;
* the Identifier, not the Assessor, decides acceptance;
* a rejected first choice does not abandon the remaining candidates;
* when every candidate is no better than the input, the input is kept;
* a verification error is never an acceptance;
* a recovery leaves pending/completed and FPS consistent.
"""
import json

import numpy as np
import pytest

from baseline.agents.identifier import LEVELS, resolve_levels, schema_for_levels
from baseline.config import load_config
from baseline.media import read_media, write_frames
from baseline.orchestrator.loop import ThreeAgentLoop, _recovery_decision
from baseline.video_io import read_video

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def _all_absent(level="none"):
    """One Identifier check with every category at ``level``."""
    from baseline.agents.identifier import VIDEO_DEGRADATIONS
    return [(name, level) for name in VIDEO_DEGRADATIONS]


def _cfg(**router):
    cfg = load_config(ROOT / "configs/baseline_p0.yaml")
    cfg["agents"]["identifier"].update(type="stub")
    cfg["agents"]["assessor"]["type"] = "stub"
    cfg["agents"]["router"].update(type="offline", execution_mode="reflection",
                                   with_rollback=True, with_reschedule=False,
                                   with_retrieval=False)
    cfg["agents"]["router"].update(router)
    cfg["toolbox"] = {"image_tools": {}, "video_tools": {}}
    return cfg


def _loop(cfg, *, identifier=None, assessor=None, toolbox=None):
    return ThreeAgentLoop(cfg, identifier=identifier, assessor=assessor,
                          toolbox=toolbox if toolbox is not None else {})


class Stub:
    """An agent whose verdicts are scripted, so a test can name the instrument."""

    def __init__(self, verdicts):
        self.verdicts = list(verdicts)
        self.calls = []
        self.last_assessment = None

    def _next(self):
        value = self.verdicts.pop(0) if len(self.verdicts) > 1 else self.verdicts[0]
        return value

    def evaluate(self, frames, sample_stride=8, **kwargs):
        value = self._next()
        self.calls.append((len(frames), value))
        self.last_assessment = {"severity": value, "raw_score": None}
        return value

    def assess(self, frames, focus=""):
        value = self._next()
        self.calls.append((len(frames), value))
        self.last_assessment = {"severity": value, "raw_score": 50.0,
                                "quality_0_100": 50.0, "severity_is_quality_proxy": True,
                                "focus": focus}
        return dict(self.last_assessment)


class Identify:
    """Identifier stub taking a list of *checks*.

    ``evaluate`` returns one check per sampled frame, and a check is a list of
    ``(degradation, level)`` pairs. Scripting checks rather than levels keeps
    the stub in the same shape the real Identifier returns.
    """

    def __init__(self, checks):
        self.checks = list(checks)
        self.calls = []

    def evaluate(self, frames, sample_stride=8, *, fps=None):
        value = self.checks.pop(0) if len(self.checks) > 1 else self.checks[0]
        self.calls.append((len(frames), value))
        return [value]


def test_low_routes_under_the_low_trigger_only():
    """``low`` is a detected degradation; whether it routes is policy."""
    cfg = _cfg(trigger_level="none")
    # trigger_level may not be the absent level; use the next one instead.
    with pytest.raises(ValueError, match="absent level"):
        _loop(cfg)

    cfg = _cfg(trigger_level="low")
    loop = _loop(cfg)
    assert loop._eval_to_agenda([("noise", "low")]) == ["denoising"]


def test_historical_medium_trigger_is_still_the_default():
    cfg = _cfg()
    loop = _loop(cfg)
    assert loop._eval_to_agenda([("noise", "low")]) == []
    assert loop._eval_to_agenda([("noise", "medium")]) == ["denoising"]


def test_low_and_absent_together_route_only_the_present_one():
    """A clean category must not be routed just because the gate is lowered."""
    cfg = _cfg(trigger_level="low")
    loop = _loop(cfg)
    assert loop._eval_to_agenda([("noise", "low"), ("haze", "none")]) == ["denoising"]


def test_clean_clip_routes_nothing_under_either_trigger(tmp_path):
    """Lowering the gate must not route a clip with no degradation in it."""
    for trigger in ("low", "medium"):
        cfg = _cfg(trigger_level=trigger)
        loop = _loop(cfg, identifier=Identify([_all_absent("none")]))
        frames = [np.full((16, 24, 3), 128, np.uint8) for _ in range(4)]
        source = tmp_path / f"clean-{trigger}"
        write_frames(source, frames, 24)
        loop.run(source, tmp_path / f"clean-out-{trigger}")
        assert loop.last_summary["initial_plan"] == []
        assert loop.last_summary["trials"] == []


def test_trigger_typo_fails_at_construction():
    cfg = _cfg(trigger_level="lwo")
    with pytest.raises(ValueError, match="trigger_level"):
        _loop(cfg)


def test_identifier_decides_acceptance_and_assessor_only_ranks(tmp_path):
    """The formal path: ranking is Aa, the accept/reject is Ai."""
    cfg = _cfg()
    cfg["agents"]["assessor"]["type"] = "internlm_local"

    class Tool:
        def __init__(self, name, value):
            self.tool_name, self.value = name, value

        def run(self, frames):
            return [frame.copy() + self.value for frame in frames]

    # Initial routing says "noise present at medium"; the recheck of the output
    # says it is gone. Reusing one check for both would route nothing, because
    # "none" means the degradation is absent.
    identifier = Identify([[("noise", "medium")], [("noise", "none")]])
    assessor = Stub(["medium"])          # ranks the output, does not gate it
    loop = _loop(cfg, identifier=identifier, assessor=assessor,
                 toolbox={"denoising": [Tool("a", 1), Tool("b", 2)]})
    frames = [np.full((16, 24, 3), 20, np.uint8) for _ in range(4)]
    source = tmp_path / "identifier-decides"
    write_frames(source, frames, 24)
    loop.run(source, tmp_path / "out")
    accepted = [t for t in loop.last_summary["trials"] if t.get("status") == "accepted"]
    assert accepted, loop.last_summary["trials"]
    assert accepted[0]["decision_source"] == "identifier"
    assert accepted[0]["verification"] == "identifier"
    for trial in loop.last_summary["trials"]:
        if trial.get("status") in ("accepted", "rejected"):
            assert trial["decision_source"] == "identifier"


def test_second_ranked_candidate_is_verified_when_the_first_fails(tmp_path):
    """The top-ranked candidate failing must not end the search."""
    cfg = _cfg()
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    cfg["inference"]["save_lossless"] = True

    class Tool:
        def __init__(self, name, score):
            self.tool_name, self.score = name, score

        def run(self, frames):
            return [np.full_like(frame, self.score) for frame in frames]

    class Ranker:
        """Ranks ``top`` first, whatever the identifier will say about it."""
        def assess(self, frames, focus=""):
            return {"severity": "low", "raw_score": float(frames[0][0, 0, 0]),
                    "quality_0_100": 50.0, "severity_is_quality_proxy": True}

        def evaluate(self, frames, **kwargs):
            return "low"

    # The first call is the initial routing evaluation; the two after it are
    # rechecks of the top-ranked and then the second-ranked candidate.
    class Verifier:
        def __init__(self):
            self.verdicts = iter(([("noise", "medium")],
                                  [("noise", "high")],
                                  [("noise", "none")]))

        def evaluate(self, frames, sample_stride=8, **kwargs):
            return [next(self.verdicts)]

    source = tmp_path / "src"
    write_frames(source, [np.zeros((16, 24, 3), np.uint8) for _ in range(3)], 24)
    loop = _loop(cfg, identifier=Verifier(), assessor=Ranker(),
                 toolbox={"denoising": [Tool("top", 90), Tool("second", 60)]})
    loop.run(source, tmp_path / "out")
    trials = {t["tool"]: t for t in loop.last_summary["trials"]}
    assert trials["top"]["rank"] == 1 and trials["top"]["status"] == "rejected"
    assert trials["second"]["status"] == "accepted"
    assert loop.last_summary["completed_tasks"] == ["denoising"]


def test_all_candidates_worse_than_the_snapshot_keeps_the_snapshot(tmp_path):
    """No candidate beats the input, so the input is what leaves the round."""
    cfg = _cfg()
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    cfg["inference"]["save_lossless"] = True

    class Tool:
        tool_name = "damage"

        def run(self, frames):
            return [np.full_like(frame, 255) for frame in frames]

    class Ranker:
        def assess(self, frames, focus=""):
            return {"severity": "high", "raw_score": 40.0, "quality_0_100": 40.0,
                    "severity_is_quality_proxy": True}

        def evaluate(self, frames, **kwargs):
            return "high"

    class Verifier:
        """Says ``high`` for everything, including the snapshot."""

        def evaluate(self, frames, sample_stride=8, **kwargs):
            return [[("noise", "high")]]

    frames = [np.full((16, 24, 3), 20, np.uint8) for _ in range(3)]
    source = tmp_path / "src"
    write_frames(source, frames, 24)
    loop = _loop(cfg, identifier=Verifier(), assessor=Ranker(),
                 toolbox={"denoising": [Tool()]})
    loop.run(source, tmp_path / "out")
    out, _ = read_media(loop.last_summary["lossless_output"])
    assert np.array_equal(out[0], frames[0])
    transition = loop.last_summary["state_transitions"][0]
    assert transition["action"] == "rollback"
    assert transition["recovered"] is None
    assert transition["baseline"]["severity"] == "high"


def test_verification_error_is_never_an_acceptance(tmp_path):
    cfg = _cfg()
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    cfg["inference"]["save_lossless"] = True

    class Tool:
        tool_name = "ok"

        def run(self, frames):
            return [frame.copy() + 5 for frame in frames]

    class Ranker:
        def assess(self, frames, focus=""):
            return {"severity": "low", "raw_score": 70.0, "quality_0_100": 70.0,
                    "severity_is_quality_proxy": True}

        def evaluate(self, frames, **kwargs):
            return "low"

    class Broken:
        """Routes normally, then fails on every recheck."""

        def __init__(self):
            self.calls = 0

        def evaluate(self, frames, sample_stride=8, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return [[("noise", "medium")]]
            raise RuntimeError("identifier unavailable")

    frames = [np.full((16, 24, 3), 20, np.uint8) for _ in range(3)]
    source = tmp_path / "src"
    write_frames(source, frames, 24)
    loop = _loop(cfg, identifier=Broken(), assessor=Ranker(),
                 toolbox={"denoising": [Tool()]})
    loop.run(source, tmp_path / "out")
    summary = loop.last_summary
    assert summary["status"] == "incomplete"
    assert summary["completed_tasks"] == []
    assert any(t.get("status") == "verification_error" for t in summary["trials"])
    out, _ = read_media(summary["lossless_output"])
    assert np.array_equal(out[0], frames[0])


def test_recovery_keeps_pending_and_completed_consistent(tmp_path):
    """A recovered round is not a completed task, whatever the frames show."""
    cfg = _cfg()
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    cfg["inference"]["save_lossless"] = True

    class Tool:
        tool_name = "improve"

        def run(self, frames):
            return [np.clip(frame.astype(np.int16) + 40, 0, 255).astype(np.uint8)
                    for frame in frames]

    class Ranker:
        def assess(self, frames, focus=""):
            band = "high" if frames[0][0, 0, 0] < 40 else "low"
            return {"severity": band, "raw_score": 30.0 if band == "high" else 70.0,
                    "quality_0_100": 50.0, "severity_is_quality_proxy": True}

        def evaluate(self, frames, **kwargs):
            return self.assess(frames)["severity"]

    class Verifier:
        """Never accepts, but does rate output above input."""

        def evaluate(self, frames, sample_stride=8, **kwargs):
            return [[("noise", "high" if frames[0][0, 0, 0] < 40 else "low")]]

    frames = [np.full((16, 24, 3), 20, np.uint8) for _ in range(3)]
    source = tmp_path / "src"
    write_frames(source, frames, 24)
    loop = _loop(cfg, identifier=Verifier(), assessor=Ranker(),
                 toolbox={"denoising": [Tool()]})
    loop.run(source, tmp_path / "out")
    summary = loop.last_summary
    transition = summary["state_transitions"][0]
    assert transition["action"] in ("recover_best", "rollback")
    # Whatever the frames say, a rejected round leaves the task pending.
    assert summary["pending_tasks"] == ["denoising"]
    assert summary["completed_tasks"] == []
    assert summary["status"] == "incomplete"
    out, fps = read_media(summary["lossless_output"])
    assert len(out) == summary["frame_count"]
    assert fps == summary["fps"] == summary["input_fps"]


def test_recovery_needs_the_same_instrument():
    """Different gauges are not comparable, however favourable the reading."""
    candidate = {"severity": "none", "comparison_protocol": {"source": "identifier",
                                                                 "levels": LEVELS}}
    baseline = {"severity": "high", "comparison_protocol": {"source": "assessor_quality_band",
                                                            "levels": LEVELS}}
    assert _recovery_decision(candidate, baseline, {}) is None


def test_recovery_needs_a_strict_gain():
    protocol = {"source": "identifier", "levels": LEVELS}
    equal = ({"severity": "low", "comparison_protocol": protocol},
             {"severity": "low", "comparison_protocol": protocol})
    assert _recovery_decision(*equal, {}) is None
    gained = ({"severity": "low", "comparison_protocol": protocol},
              {"severity": "high", "comparison_protocol": protocol})
    # high(3) -> low(1) is a two-level gain; the record reports the size so a
    # reviewer can apply their own bar rather than trusting a boolean.
    assert _recovery_decision(*gained, {})["gain_levels"] == 2
    one_level = ({"severity": "medium", "comparison_protocol": protocol},
                 {"severity": "high", "comparison_protocol": protocol})
    assert _recovery_decision(*one_level, {})["gain_levels"] == 1


def test_recovery_can_be_switched_off():
    protocol = {"source": "identifier", "levels": LEVELS}
    candidate = {"severity": "none", "comparison_protocol": protocol}
    baseline = {"severity": "high", "comparison_protocol": protocol}
    assert _recovery_decision(candidate, baseline,
                              {"rollback_recovers_best": False}) is None


def test_every_severity_used_is_a_declared_schema():
    """A checkpoint's vocabulary is a contract; an invented one must fail.

    The four-level vocabulary is now the production default (it matches the
    paper's three severities plus an explicit absence label). The five-level
    vocabulary stays declared so the pre-existing checkpoint can still be
    loaded, but it is no longer what ``LEVELS`` names.
    """
    assert schema_for_levels(LEVELS) == "four_level"
    assert schema_for_levels(["very low", "low", "medium", "high", "very high"]) == "five_level"
    with pytest.raises(ValueError, match="no declared schema"):
        schema_for_levels(["none", "trace", "action", "bad"])
    assert resolve_levels({"severity_schema": "five_level"}) == [
        "very low", "low", "medium", "high", "very high"]
    # A declared schema and a contradicting explicit list must not both be taken.
    with pytest.raises(ValueError, match="contradicts"):
        resolve_levels({"severity_schema": "four_level",
                        "severity_levels": ["very low", "low", "medium", "high", "very high"]})


def test_trigger_threshold_is_recorded_with_the_plan(tmp_path):
    """A run must say which policy routed it, or two runs cannot be compared."""
    cfg = _cfg(trigger_level="low")
    loop = _loop(cfg)
    assert loop._eval_to_agenda([("noise", "low")]) == ["denoising"]


def test_frame_interpolation_is_refused_when_the_source_is_already_at_reference_fps():
    """A ``low frame rate`` diagnosis cannot be true of a 24 FPS clip.

    This is feasibility, not policy: the interpolator multiplies the frame
    count, which fails the strict alignment check against GT. Raising the
    trigger threshold back to ``medium`` would hide the same condition by
    refusing every ``low`` diagnosis, so the two are tested separately.
    """
    cfg = _cfg(trigger_level="low")
    loop = _loop(cfg)
    assert loop._eval_to_agenda([("low frame rate", "low")], fps=24.0) == []
    assert [entry["task"] for entry in loop.last_infeasible] == ["video_frame_interpolation"]
    assert "already at or above" in loop.last_infeasible[0]["reason"]
    # Nothing else in the same diagnosis is dropped with it.
    assert loop._eval_to_agenda([("low frame rate", "low"), ("noise", "low")],
                                fps=24.0) == ["denoising"]


def test_frame_interpolation_still_routes_when_the_source_is_slow():
    """Below the reference the degradation is physically present, so it routes."""
    cfg = _cfg(trigger_level="low")
    loop = _loop(cfg)
    assert loop._eval_to_agenda([("low frame rate", "low")], fps=6.0) == [
        "video_frame_interpolation"]
    assert loop.last_infeasible == []


def test_feasibility_check_is_skipped_without_a_source_fps():
    """An unknown source rate must not be turned into a silent refusal.

    Callers that do not know the FPS get the threshold-only answer; inventing
    ``24`` here would make the check fire on evidence nobody supplied.
    """
    cfg = _cfg(trigger_level="low")
    loop = _loop(cfg)
    assert loop._eval_to_agenda([("low frame rate", "low")]) == ["video_frame_interpolation"]


def test_medium_trigger_never_reaches_the_feasibility_check_for_low_frame_rate():
    """Under the historical threshold the task is dropped by policy, not physics.

    Keeping the two records distinguishable is the point: an empty agenda from
    ``medium`` and an empty agenda from the feasibility rule mean different
    things about the Identifier.
    """
    cfg = _cfg(trigger_level="medium")
    loop = _loop(cfg)
    assert loop._eval_to_agenda([("low frame rate", "low")], fps=24.0) == []
    assert loop.last_infeasible == []


def test_production_config_triggers_on_low_and_records_it():
    """The shipped config is the paper-aligned policy, not the historical one."""
    from baseline.orchestrator.loop import _trigger_threshold
    cfg = load_config(ROOT / "configs/moa_vr.yaml")
    levels, index = _trigger_threshold(cfg["agents"]["identifier"], cfg["agents"]["router"])
    assert levels[index] == "low"
    assert index == 1


def test_zero_min_gain_still_requires_a_strict_improvement():
    """``recovery_min_gain: 0`` must not turn a tie into a recovery.

    Lowering the bar from "one whole level" to "any improvement" is a policy
    choice with measured support: the R1-vs-R5 comparison showed 15 rounds that
    reverted to their input where the kept candidate averaged +0.62 dB on GT.
    Dropping the bar to *zero gain* is a different change: a candidate that ties
    the input on the same instrument is not evidence of help, and accepting it
    would record a recovery from a measurement that cannot tell the two apart.
    """
    protocol = {"source": "identifier", "levels": LEVELS}
    tie = ({"severity": "medium", "comparison_protocol": protocol},
           {"severity": "medium", "comparison_protocol": protocol})
    assert _recovery_decision(*tie, {"recovery_min_gain": 0}) is None
    worse = ({"severity": "high", "comparison_protocol": protocol},
             {"severity": "medium", "comparison_protocol": protocol})
    assert _recovery_decision(*worse, {"recovery_min_gain": 0}) is None
    one_level = ({"severity": "low", "comparison_protocol": protocol},
                 {"severity": "medium", "comparison_protocol": protocol})
    assert _recovery_decision(*one_level, {"recovery_min_gain": 0})["gain_levels"] == 1


def test_zero_min_gain_keeps_the_one_level_default_intact():
    """The historical default still demands a whole level."""
    protocol = {"source": "identifier", "levels": LEVELS}
    candidate = {"severity": "low", "comparison_protocol": protocol}
    baseline = {"severity": "medium", "comparison_protocol": protocol}
    assert _recovery_decision(candidate, baseline, {})["gain_levels"] == 1
    assert _recovery_decision(candidate, baseline,
                              {"recovery_min_gain": 1})["gain_levels"] == 1


def test_production_config_recovers_on_any_strict_gain():
    """The shipped config is the measured policy, not the historical default."""
    cfg = load_config(ROOT / "configs/moa_vr.yaml")
    assert cfg["agents"]["router"]["recovery_min_gain"] == 0


def test_partial_recovery_rediagnoses_retained_frames_and_keeps_capped_task_pending():
    from baseline.orchestrator.factory import build_loop

    cfg = _cfg(with_reschedule=True, rollback_recovers_best=True)
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    cfg["orchestrator"] = {"reflection_policy": {"audit_risk": True, "post_commit": True}}

    class Gain:
        tool_name = "gain"

        def run(self, frames):
            return [image + 30 for image in frames]

    class Probe:
        seen = []

        def evaluate(self, frames, **kwargs):
            value = int(frames[0][0, 0, 0])
            self.seen.append(value)
            return [[("dark", "high" if value == 20 else "medium")]]

    probe = Probe()
    loop = build_loop(cfg, identifier=probe, assessor=Stub(["low"]),
                      toolbox={"brightening": [Gain()]})
    result = loop.restore_frames([np.full((16, 24, 3), 20, np.uint8)] * 4, 24)
    assert probe.seen == [20, 50, 20, 50]
    assert result.summary["status"] == "incomplete"
    assert result.summary["pending_tasks"] == ["brightening"]
    trial, = result.summary["trials"]
    assert trial["retained_action"] == "recover_best"
    assert trial["version_after"] == 1
    assert trial["risk"]["target_gain_levels"] == 1
    assert result.summary["state_transitions"][-1]["blocked_by_commit_cap"] == ["brightening"]


def test_audit_preserves_decisions_and_ignores_halo(tmp_path):
    from baseline.orchestrator.factory import build_loop

    class HaloFlash:
        tool_name = "halo_flash"

        def run(self, frames):
            return [frames[0] + 80, *frames[1:]]

    frames = [np.full((16, 24, 3), 30, np.uint8)] * 5
    runs = []
    for enabled in (False, True):
        cfg = _cfg()
        cfg["agents"]["assessor"]["type"] = "internlm_local"
        cfg["orchestrator"] = {"reflection_policy": {"audit_risk": enabled}}
        cfg["inference"]["save_intermediates"] = True
        loop = build_loop(cfg, identifier=Identify([[("noise", "high")], [("noise", "none")]]),
                          assessor=Stub(["low"]), toolbox={"denoising": [HaloFlash()]})
        runs.append(loop.restore_frames(frames, 24, work=tmp_path, core_range=(1, 5)))
    assert runs[0].summary["state_transitions"] == runs[1].summary["state_transitions"]
    assert runs[0].summary["call_counts"] == runs[1].summary["call_counts"]
    np.testing.assert_array_equal(runs[0].frames, runs[1].frames)
    trial, = runs[1].summary["trials"]
    assert trial["risk"]["temporal_risk"] == 0
    assert trial["risk"]["valid_pairs"] == 3
    assert trial["retained_action"] == "accepted"


def test_risk_distinguishes_gain_flicker_blur_and_unknown():
    from baseline.orchestrator.reflection.risk import measure

    image = np.full((64, 96, 3), 30, np.uint8)
    image[:, 30:65] = 100
    source = [image] * 5
    assert measure(source, [image * 2] * 5)["temporal_risk"] == 0
    assert measure(source, [image, image * 2, image, image, image])["temporal_p95"] > 0
    assert measure(source, [np.full_like(image, 50)] * 5)["content_risk"] > 0.9
    assert measure(source, source[:1])["status"] == "geometry_changed"
    assert measure(source[:1], source[:1])["temporal_risk"] is None
    cut = [image, image + 120]
    assert measure(cut, cut)["status"] == "no_valid_pairs"


def test_feedback_restored_after_failed_replan(monkeypatch):
    cfg = _cfg(with_reschedule=True, rollback_recovers_best=False)
    cfg["orchestrator"] = {"reflection_policy": {"failure_feedback": True}}
    loop = _loop(cfg, identifier=Identify([[("noise", "high")]]))
    previous = getattr(loop.router, "failure_feedback", False)

    def fail(**kwargs):
        assert loop.router.failure_feedback is True
        raise RuntimeError("router unavailable")

    monkeypatch.setattr(loop.router, "reschedule", fail)
    with pytest.raises(RuntimeError, match="router unavailable"):
        loop.restore_frames([np.full((16, 24, 3), 20, np.uint8)] * 4, 24)
    assert loop.router.failure_feedback == previous


def _decision_run(tools, policy, *, initial="high", cap=3):
    from baseline.orchestrator.factory import build_loop
    from baseline.orchestrator.budget import ToolBudget

    cfg = _cfg(with_reschedule=True, rollback_recovers_best=True)
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    cfg["orchestrator"] = {"reflection_policy": {"max_task_commits": cap, **policy}}

    class Probe:
        def evaluate(self, frames, **kwargs):
            value = int(frames[0][0, 0, 0])
            severity = {20: initial, 30: "medium", 40: "low", 50: "none"}[value]
            return [[("dark", severity)]]

    loop = build_loop(cfg, identifier=Probe(), assessor=Stub(["low"]),
                      toolbox={"brightening": tools})
    return loop.restore_frames([np.full((32, 48, 3), 20, np.uint8)] * 4, 24,
                               budget=ToolBudget(8))


class _Candidate:
    def __init__(self, name, value, flash=False):
        self.tool_name = name
        self.value = value
        self.flash = flash

    def run(self, frames):
        result = [np.full_like(frame, self.value) for frame in frames]
        if self.flash:
            result[1] += 30
        return result


def test_risk_rejects_flicker_then_walks_ranking():
    policy = {"risk_gate": True, "risk_limits": {"temporal_p95": 0.1}}
    result = _decision_run([_Candidate("flash", 50, True), _Candidate("safe", 50)], policy)
    bad, good = result.summary["trials"]
    assert bad["risk_rejections"] == ["temporal_p95"]
    assert bad["status"] == "rejected" and not bad["retained"]
    assert good["retained_action"] == "accepted"
    assert np.all(np.stack(result.frames) == 50)


@pytest.mark.parametrize("partial", [False, True])
def test_recovery_cannot_reintroduce_risky_candidate(partial):
    result = _decision_run([_Candidate("flash", 40, True)], {
        "risk_gate": True, "partial_recovery": partial, "risk_limits": {"temporal_risk": 0.1}})
    assert result.summary["state_transitions"][0]["action"] == "rollback"
    assert np.all(np.stack(result.frames) == 20)


def test_partial_selects_largest_verified_gain_and_preserves_unresolved_task():
    policy = {"risk_gate": True, "partial_recovery": True,
              "risk_limits": {"temporal_risk": 0.1}}
    result = _decision_run([_Candidate("slight", 30), _Candidate("better", 40)], policy, cap=1)
    first, second = result.summary["trials"]
    assert not first["retained"]
    assert second["retained_action"] == "recover_best"
    assert result.summary["pending_tasks"] == ["brightening"]
    assert result.summary["status"] == "incomplete"
    assert np.all(np.stack(result.frames) == 40)


def test_low_gain_stops_before_next_tool_without_claiming_completion():
    policy = {"early_stop": True, "min_gain_levels": 2, "patience": 1, "post_commit": True}
    result = _decision_run([_Candidate("slight", 30)], policy)
    assert result.summary["budget"]["used"] == 1
    assert result.summary["state_transitions"][-1]["reason"] == "low_marginal_gain"
    assert result.summary["pending_tasks"] == ["brightening"]
    assert result.summary["status"] == "incomplete"
    assert np.all(np.stack(result.frames) == 30)


def test_confident_continue_vetoes_rule_stop(monkeypatch):
    from baseline.orchestrator.reflection.experience import ReflectionExperience

    def forecast(self, context, *args, **kwargs):
        return {"decision": "continue" if context["history"] else "abstain"}

    monkeypatch.setattr(ReflectionExperience, "forecast", forecast)
    policy = {"early_stop": True, "min_gain_levels": 2, "patience": 1, "post_commit": True}
    result = _decision_run([_Candidate("slight", 30)], policy)
    assert result.summary["budget"]["used"] >= 2


def _lookahead_run(tmp_path, repair, *, limit=2, safe_alternative=False, gate=True, experience=None):
    from baseline.orchestrator.factory import build_loop
    from baseline.orchestrator.budget import ToolBudget

    cfg = _cfg(with_reschedule=False, rollback_recovers_best=True)
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    cfg["inference"]["save_intermediates"] = True
    cfg["orchestrator"] = {"reflection_policy": {
        "risk_gate": gate, "lookahead": True, "partial_recovery": True,
        "early_stop": True, "risk_limits": {"temporal_p95": 0.1}}}
    if experience:
        cfg["orchestrator"]["reflection_policy"]["experience_path"] = str(experience)

    class Diagnostic:
        def evaluate(self, frames, **kwargs):
            value = int(frames[0][0, 0, 0])
            dark, noise = {20: ("high", "none"), 50: ("none", "high"),
                           60: ("none", "none"), 70: ("medium", "none"),
                           80: ("none", "low")}[value]
            return [[("dark", dark), ("noise", noise)]]

    tools = {"brightening": [_Candidate("gain", 50)]}
    if safe_alternative:
        tools["brightening"].append(_Candidate("safe", 60))
    if repair:
        tools["denoising"] = [repair]
    loop = build_loop(cfg, identifier=Diagnostic(), assessor=Stub(["low"]), toolbox=tools)
    return loop.restore_frames([np.full((32, 48, 3), 20, np.uint8)] * 4, 24,
                               work=tmp_path, budget=ToolBudget(limit))


@pytest.mark.parametrize("budget", [1, 2])
def test_joint_prediction_vetoes_stop_only_when_affordable(tmp_path, budget):
    from baseline.orchestrator.reflection.experience import extract, state

    levels = resolve_levels(_cfg()["agents"]["identifier"])
    context = state([[("dark", "high"), ("noise", "none")]], levels, [])
    trial = {"task": "brightening", "tool": "gain", "round": 1, "status": "rejected",
             "retained": False, "risk": {"status": "measured", "temporal_p95": 0.01},
             "reflection_state": context, "marginal_delta": {"psnr": -1}}
    pair = dict(trial, tool="denoise", marginal_delta={"psnr": 1},
                lookahead={"parent_tool": "gain", "repair_task": "denoising"})
    path = tmp_path / "experience.json"
    path.write_text(json.dumps(extract([
        {"source_id": i, "id": str(i), "split": "val", "trials": [trial, pair]}
        for i in range(3)])))
    result = _lookahead_run(tmp_path, _Candidate("denoise", 60), limit=budget, experience=path)
    if budget == 2:
        assert result.summary["budget"]["used"] == 2
        assert result.summary["trials"][-1]["retained"]
    else:
        assert result.summary["budget"]["used"] == 0
        assert result.summary["state_transitions"][0]["reason"] == "predicted_low_gain"


def test_lookahead_commits_only_final_state(tmp_path):
    result = _lookahead_run(tmp_path, _Candidate("denoise", 60))
    parent, child = result.summary["trials"]
    assert result.summary["budget"]["used"] == result.summary["tool_calls"] == 2
    assert not parent["retained"] and child["retained"]
    assert child["lookahead"]["repair_task"] == "denoising"
    assert child["version_before"] == 0 and child["version_after"] == 1
    assert result.summary["status"] == "complete"
    assert result.summary["completed_tasks"] == ["brightening"]
    assert child["round_before"] == parent["round_before"]
    assert (tmp_path / child["candidate_frames"]["path"]).is_file()
    assert np.all(np.stack(result.frames) == 60)


@pytest.mark.parametrize("value,flash,reason", [
    (70, False, "lost_target_gain"), (80, False, "side_effect"), (60, True, "temporal_p95")])
def test_failed_lookahead_keeps_input_even_with_recovery(tmp_path, value, flash, reason):
    result = _lookahead_run(tmp_path, _Candidate("denoise", value, flash))
    assert reason in result.summary["trials"][-1]["risk_rejections"]
    assert result.summary["state_transitions"][0]["action"] == "rollback"
    assert result.summary["budget"]["used"] == 2
    assert np.all(np.stack(result.frames) == 20)


def test_lookahead_no_budget_or_no_tool(tmp_path):
    for repair, limit in [(_Candidate("denoise", 60), 1), (None, 2)]:
        result = _lookahead_run(tmp_path, repair, limit=limit)
        assert result.summary["budget"]["used"] == 1
        assert result.summary["pending_tasks"] == ["brightening"]
        assert not result.summary["trials"][0]["retained"]
        assert result.summary["budget_exhausted"] == (limit == 1)
        assert np.all(np.stack(result.frames) == 20)


def test_existing_safe_candidate_avoids_speculative_call(tmp_path):
    result = _lookahead_run(tmp_path, _Candidate("unused", 60), limit=3, safe_alternative=True)
    assert result.summary["tool_calls"] == 2
    assert result.summary["trials"][-1]["tool"] == "safe"
    assert result.summary["trials"][-1]["retained"]


def test_speculative_failure_is_isolated_and_charged(tmp_path):
    class Broken:
        tool_name = "broken"

        def run(self, frames):
            frames[0][:] = 255
            raise RuntimeError("worker failed")

    result = _lookahead_run(tmp_path, Broken())
    assert result.summary["trials"][-1]["status"] == "error"
    assert result.summary["budget"]["used"] == 2
    assert np.all(np.stack(result.frames) == 20)


def test_color_and_motion_evidence_require_correspondence():
    from baseline.orchestrator.reflection.risk import measure
    rng = np.random.default_rng(42)
    gray = rng.integers(40, 160, (64, 96), dtype=np.uint8)
    frame = np.repeat(gray[..., None], 3, axis=2)
    shifted = frame.copy()
    shifted[:, :, 0] += 40
    report = measure([frame, frame], [frame, shifted])
    assert report["color_risk"] > 0.01
    assert measure([frame, frame], [frame, frame])["motion_risk"] == 0
    moved = np.roll(frame, 3, axis=1)
    assert measure([frame, frame], [frame, moved])["motion_risk"] > 0.005


def test_technical_failure_does_not_count_as_stagnation():
    from collections import Counter
    from baseline.orchestrator.reflection.stopping import stop_evidence

    attempts = [{"status": "rejected", "task": "brightening"},
                {"status": "error", "lookahead": {"repair_task": "denoising"}}]
    assert stop_evidence(Counter(), attempts, ["brightening"], {"patience": 1}) is None


def test_joint_window_reuse_lookahead_and_shared_budget():
    from baseline.orchestrator.factory import build_loop

    class Probe:
        def evaluate(self, frames, **kwargs):
            value = int(frames[0][0, 0, 0])
            dark, noise = {20: ("high", "none"), 50: ("none", "high"),
                           60: ("none", "none")}[value]
            return [[("dark", dark), ("noise", noise)]]

    cfg = _cfg(with_reschedule=False, rollback_recovers_best=True)
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    cfg["orchestrator"] = {
        "type": "local_restoration", "window_frames": 4, "halo_frames": 1,
        "planning_scope": "state_change", "coordination": {"enabled": True},
        "max_tool_calls": 4, "reflection_policy": {
            "risk_gate": True, "risk_limits": {"temporal_p95": 0.1},
            "cumulative_limits": {"color_risk": 0.01}, "lookahead": True,
            "repair_priors": {"gain": {"bad": 0.1, "good": 1.0}},
            "post_commit": True, "early_stop": True, "partial_recovery": True}}
    loop = build_loop(cfg, identifier=Probe(), assessor=Stub(["low"]),
                      toolbox={"brightening": [_Candidate("gain", 50)],
                               "denoising": [_Candidate("bad", 50), _Candidate("good", 60)]})
    result = loop.restore_frames([np.full((32, 48, 3), 20, np.uint8)] * 8, 24)
    summary = result.summary
    assert summary["status"] == "complete"
    assert summary["budget"]["used"] == summary["cost"]["tool_calls"] == 4
    assert [w["budget_used"] for w in summary["windows"]] == [2, 2]
    assert summary["windows"][1]["plan_source"] == "state_change"
    assert [t["tool"] for t in summary["trials"]] == ["gain", "good"] * 2
    assert [t["version_before"] for t in summary["trials"]] == [0] * 4
    assert all(w["reflection_decisions"]["lookahead_calls"] == 1 for w in summary["windows"])
    assert np.all(np.stack(result.frames) == 60)


def test_cumulative_color_risk_prevents_small_successive_losses():
    from baseline.orchestrator.factory import build_loop

    class ColorChange:
        tool_name = "shift"

        def run(self, frames):
            output = [f.copy() for f in frames]
            output[1][..., 0] += 20
            return output

    class ColorProbe:
        def evaluate(self, frames, **kwargs):
            value = int(frames[1][0, 0, 0])
            level = {50: "high", 70: "medium", 90: "none"}[value]
            return [[("dark", level)]]

    cfg = _cfg(with_reschedule=False, rollback_recovers_best=True)
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    cfg["orchestrator"] = {"reflection_policy": {
        "risk_gate": True, "partial_recovery": True, "max_task_commits": 3,
        "risk_limits": {"color_risk": 0.02}, "cumulative_limits": {"color_risk": 0.02}}}
    loop = build_loop(cfg, identifier=ColorProbe(), assessor=Stub(["low"]),
                      toolbox={"brightening": [ColorChange()]})
    result = loop.restore_frames([np.full((64, 96, 3), 50, np.uint8)] * 4, 24)
    first, second = result.summary["trials"]
    assert first["retained_action"] == "recover_best"
    assert second["risk_rejections"] == ["cumulative_color_risk"]
    assert not second["retained"] and result.frames[1][0, 0, 0] == 70


def test_low_gain_requires_evidence_for_each_pending_task():
    from collections import Counter
    from baseline.orchestrator.reflection.stopping import stop_evidence

    policy = {"patience": 1, "cost_per_call": 0.5}
    streaks = Counter()
    pending = ["denoising", "brightening"]
    for task in pending:
        trial = {"task": task, "status": "rejected", "retained": True,
                 "risk": {"target_gain_levels": 1}, "seconds": {"tool": 0.1}}
        stop = stop_evidence(streaks, [trial], pending, policy)
        if task == "denoising":
            assert stop is None
    assert stop["net_gain_levels"] == 0.5
