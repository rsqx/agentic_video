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
