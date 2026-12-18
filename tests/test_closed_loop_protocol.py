"""paper_strict and engineering are separate reporting contracts."""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from baseline.benchmark import system as system_suite
from baseline.config import load_config
from baseline.media import write_frames
from baseline.orchestrator.loop import ThreeAgentLoop

ROOT = Path(__file__).resolve().parents[1]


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


def _source(tmp_path):
    source = tmp_path / "src"
    write_frames(source, [np.zeros((16, 24, 3), np.uint8) for _ in range(3)], 24)
    return source


class Tool:
    def __init__(self, name, value):
        self.tool_name, self.value = name, value

    def run(self, frames):
        return [np.full_like(frame, self.value) for frame in frames]


class Ranker:
    def assess(self, frames, focus=""):
        return {"severity": "low", "raw_score": 50.0, "quality_0_100": 50.0,
                "severity_is_quality_proxy": True}

    def evaluate(self, frames, **kwargs):
        return "low"


def test_engineering_is_the_default_protocol():
    assert _loop(_cfg()).protocol == "engineering"


def test_unknown_protocol_fails_at_construction():
    with pytest.raises(ValueError, match="protocol"):
        _loop(_cfg(protocol="lenient"))


def test_paper_strict_refuses_a_best_recovery_knob():
    with pytest.raises(ValueError, match="rollback_recovers_best"):
        _loop(_cfg(protocol="paper_strict", rollback_recovers_best=True))


def test_paper_strict_requires_identifier_acceptance():
    with pytest.raises(ValueError, match="paper_strict"):
        _loop(_cfg(protocol="paper_strict", acceptance="assessor"))


def test_paper_strict_refuses_keeping_the_rejected_candidate():
    """`with_rollback: false` would advance the state on a failed verification."""
    with pytest.raises(ValueError, match="with_rollback"):
        _loop(_cfg(protocol="paper_strict", rollback_recovers_best=False,
                   with_rollback=False))


def test_paper_strict_refuses_linear_execution():
    with pytest.raises(ValueError, match="linear"):
        _loop(_cfg(protocol="paper_strict", rollback_recovers_best=False,
                   execution_mode="linear"))


def test_paper_strict_refuses_disabling_ar_reroute():
    """Algorithm 1 reroutes a failed round; a strict run that cannot is a different algorithm."""
    cfg = _cfg(protocol="paper_strict", rollback_recovers_best=False,
               with_reschedule=False)
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    with pytest.raises(ValueError, match="with_reschedule"):
        _loop(cfg)


def test_paper_strict_failure_restores_the_snapshot_never_the_candidate(tmp_path):
    cfg = _cfg(protocol="paper_strict", rollback_recovers_best=False,
               with_reschedule=True)
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    cfg["inference"]["save_lossless"] = True

    class Rejector:
        def evaluate(self, frames, sample_stride=8, **kwargs):
            # One entry per sampled frame, each a list of (degradation, severity).
            return [[("noise", "high")]]

    loop = _loop(cfg, identifier=Rejector(), assessor=Ranker(),
                 toolbox={"denoising": [Tool("bad", 90)]})
    loop.run(_source(tmp_path), tmp_path / "out")
    actions = [t["action"] for t in loop.last_summary["state_transitions"]]
    assert actions and actions[0] == "rollback"
    assert "keep_rejected" not in actions


def test_paper_strict_verifies_only_the_selected_candidate(tmp_path):
    cfg = _cfg(protocol="paper_strict", rollback_recovers_best=False,
               with_reschedule=True)
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    cfg["inference"]["save_lossless"] = True

    class Verifier:
        def __init__(self):
            self.verdicts = iter(([("noise", "medium")], [("noise", "high")],
                                  [("noise", "none")]))
            self.calls = 0

        def evaluate(self, frames, sample_stride=8, **kwargs):
            self.calls += 1
            return [next(self.verdicts)]

    source = _source(tmp_path)
    verifier = Verifier()
    loop = _loop(cfg, identifier=verifier, assessor=Ranker(),
                 toolbox={"denoising": [Tool("top", 90), Tool("second", 60)]})
    loop.run(source, tmp_path / "out")
    trials = {t["tool"]: t for t in loop.last_summary["trials"]}
    assert verifier.calls == 2
    assert trials["top"]["status"] == "rejected"
    assert trials["second"]["status"] == "scored"
    assert "verification" not in trials["second"]
    assert loop.last_summary["completed_tasks"] == []
    assert loop.last_summary["closed_loop_protocol"] == "paper_strict"


def test_paper_strict_reroutes_a_failed_round_and_verifies_one_each(tmp_path):
    """Ar reorders the plan after a failure; one candidate is verified per round."""
    cfg = _cfg(protocol="paper_strict", rollback_recovers_best=False,
               with_reschedule=True)
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    cfg["inference"]["save_lossless"] = True

    class Rejector:
        def __init__(self):
            self.calls = 0

        def evaluate(self, frames, sample_stride=8, **kwargs):
            self.calls += 1
            # One entry per frame: each is a list of (degradation, severity).
            return [[("noise", "high"), ("blur", "high")]]

    verifier = Rejector()
    loop = _loop(cfg, identifier=verifier, assessor=Ranker(),
                 toolbox={"denoising": [Tool("bad", 90)],
                          "motion deblurring": [Tool("bad2", 80)]})
    loop.run(_source(tmp_path), tmp_path / "out")
    summary = loop.last_summary
    actions = [t["action"] for t in summary["state_transitions"]]
    assert "rescheduled" in actions, "strict must let Ar reroute a failed round"
    rounds = {t["round"] for t in summary["trials"] if t.get("tool")}
    assert len(rounds) >= 2, "the rerouted plan must continue"
    assert verifier.calls == 1 + len(rounds), "one verification per round plus the eval"


def test_candidate_frames_are_persisted_with_a_digest(tmp_path):
    cfg = _cfg()
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    cfg["inference"]["save_intermediates"] = True
    cfg["inference"]["save_lossless"] = True

    class Identify:
        def __init__(self):
            self.checks = iter(([("noise", "medium")], [("noise", "none")]))

        def evaluate(self, frames, sample_stride=8, **kwargs):
            return [next(self.checks)]

    source = _source(tmp_path)
    loop = _loop(cfg, identifier=Identify(), assessor=Ranker(),
                 toolbox={"denoising": [Tool("denoise", 60)]})
    loop.run(source, tmp_path / "out")
    trial = next(t for t in loop.last_summary["trials"] if t.get("tool") == "denoise")
    record = trial["candidate_frames"]
    path = tmp_path / "out" / "src" / record["path"]
    assert path.is_file()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
    with np.load(path) as data:
        assert np.array_equal(data["frames"], np.full((3, 16, 24, 3), 60, np.uint8))


def test_policy_record_rejects_the_same_contradiction_the_loop_rejects():
    """One resolver: the report must not accept what the loop refuses."""
    from baseline.agents.identifier import LEVELS
    cfg = {"agents": {"identifier": {"severity_levels": LEVELS},
                      "router": {"protocol": "paper_strict",
                                 "rollback_recovers_best": True},
                      "assessor": {}}}
    with pytest.raises(ValueError, match="rollback_recovers_best"):
        system_suite._policy_record(cfg)


def test_policy_record_and_loop_agree_on_the_resolved_strict_switches():
    from baseline.agents.identifier import LEVELS
    cfg = {"agents": {"identifier": {"severity_levels": LEVELS},
                      "router": {"protocol": "paper_strict", "with_rollback": True,
                                 "rollback_recovers_best": False},
                      "assessor": {"type": "internlm_local"}}}
    record = system_suite._policy_record(cfg)
    strict_cfg = _cfg(protocol="paper_strict", rollback_recovers_best=False,
                      with_reschedule=True)
    strict_cfg["agents"]["assessor"]["type"] = "internlm_local"
    loop = _loop(strict_cfg)
    assert record["protocol"] == loop.protocol == "paper_strict"
    assert record["rollback_recovers_best"] is False
    assert record["with_rollback"] is True
    assert record["protocol_resolution"]["paper_algorithm_1"]["verify"].startswith(
        "the Identifier")


def test_each_round_records_its_input_snapshot_with_a_digest(tmp_path):
    cfg = _cfg()
    cfg["agents"]["assessor"]["type"] = "internlm_local"
    cfg["inference"]["save_intermediates"] = True
    cfg["inference"]["save_lossless"] = True

    class Identify:
        def __init__(self):
            self.checks = iter(([("noise", "medium")], [("noise", "none")]))

        def evaluate(self, frames, sample_stride=8, **kwargs):
            return [next(self.checks)]

    loop = _loop(cfg, identifier=Identify(), assessor=Ranker(),
                 toolbox={"denoising": [Tool("denoise", 60)]})
    loop.run(_source(tmp_path), tmp_path / "out")
    trial = next(t for t in loop.last_summary["trials"] if t.get("tool") == "denoise")
    record = trial["round_before"]
    path = tmp_path / "out" / "src" / record["path"]
    assert path.is_file()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
    assert record["frame_count"] == 3 and record["shape"] == [16, 24, 3]
    assert record["role"] == "round_input"
    assert loop.last_summary["protocol_resolution"]["protocol"] == "engineering"
