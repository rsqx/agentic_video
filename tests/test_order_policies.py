"""Fair sequential-order baselines: completeness, reproducibility, isolation.

An order comparison is only evidence if the order is the sole difference. These
tests pin three things: the policies always return a permutation of their input,
the random policy is reproducible from its seed, and nothing except the order is
touched — the same agenda, the same candidate tools, the same reflection switches.
"""
import json
from pathlib import Path

import pytest

from baseline import experiments as E
from baseline.experiments import ROOT
from baseline.agents.router import Router
from baseline.orchestrator import order as O


AGENDA = ["denoising", "deraining", "brightening", "super-resolution", "motion deblurring"]


# --- policies ---------------------------------------------------------------


@pytest.mark.parametrize("policy", O.POLICIES)
def test_every_policy_returns_a_permutation(policy):
    result = O.order(AGENDA, policy, seed=1)
    assert sorted(result) == sorted(AGENDA)
    assert len(result) == len(AGENDA)


def test_router_policy_is_identity():
    assert O.order(AGENDA, "router") == AGENDA


def test_reverse_policy_reverses_the_router_order_not_the_agenda():
    """The baseline is the router's order for this case, reversed.

    Reversing the agenda instead would confound the ordering change with the
    difference between the router's proposal and the agenda.
    """
    router_order = ["brightening", "denoising", "deraining"]
    assert O.order(router_order, "reverse") == ["deraining", "denoising", "brightening"]
    assert O.order([], "reverse") == []
    assert O.order(["only"], "reverse") == ["only"]


def test_random_is_reproducible_from_its_seed():
    first = O.order(AGENDA, "random", seed=2024)
    second = O.order(AGENDA, "random", seed=2024)
    assert first == second
    assert sorted(first) == sorted(AGENDA)


def test_random_actually_varies_across_seeds():
    """A policy that always returns the input order would be a silent no-op."""
    orders = {tuple(O.order(AGENDA, "random", seed=s)) for s in range(12)}
    assert len(orders) > 1


def test_random_without_a_seed_is_an_error():
    with pytest.raises(O.OrderPolicyError, match="seed"):
        O.order(AGENDA, "random")
    with pytest.raises(O.OrderPolicyError, match="seed"):
        O.order(AGENDA, "random", seed=True)


def test_unknown_policy_is_an_error():
    with pytest.raises(O.OrderPolicyError, match="Unknown order policy"):
        O.order(AGENDA, "shuffle")


# --- expert ---------------------------------------------------------------


def test_expert_is_deterministic_and_ignores_input_order():
    shuffled = ["brightening", "super-resolution", "denoising", "deraining"]
    first = O.order(shuffled, "expert")
    second = O.order(list(reversed(shuffled)), "expert")
    assert first == second


def test_expert_rules_pin_temporal_then_resolution_then_restoration_then_lighting():
    tasks = ["brightening", "super-resolution", "motion deblurring", "video_frame_interpolation", "dehazing"]
    assert O.order(tasks, "expert") == [
        "video_frame_interpolation", "super-resolution", "motion deblurring",
        "dehazing", "brightening"]


def test_expert_appends_uncovered_tasks_in_input_order():
    tasks = ["brightening", "unknown task b", "unknown task a"]
    assert O.unknown_for_expert(tasks) == ["unknown task b", "unknown task a"]
    assert O.order(tasks, "expert") == ["brightening", "unknown task b", "unknown task a"]


def test_expert_rules_are_declared_not_hardcoded_in_the_loop():
    """The rule table must be data the run record can carry."""
    described = O.describe("expert")
    assert described["rules"] == [list(group) for group in O.EXPERT_RULES]
    assert described["unknown_task_handling"]


# --- the "order only" claim -------------------------------------------------


@pytest.mark.parametrize("policy", O.POLICIES)
def test_describe_claims_only_the_order_changes(policy):
    entry = O.describe(policy, seed=0 if policy == "random" else None)
    assert entry["changes_order_only"] is True
    assert entry["affects"] == ["task_order"]
    for key in ("diagnosis", "task_set", "candidate_tools", "budget",
                "reflection", "rollback", "reschedule"):
        assert key in entry["fixed"]
    if policy == "random":
        assert entry["seed"] == 0


def test_order_variants_hold_every_other_switch_identical():
    """The four order ablations must differ in exactly one router key."""
    policies = E.ORDER_ABLATIONS
    assert {v["order_policy"] for v in policies.values()} == {"router", "reverse", "random", "expert"}
    shared = [{k: v for k, v in entry.items() if k != "order_policy"} for entry in policies.values()]
    assert all(settings == shared[0] for settings in shared)
    # And that shared setting must be the fair one: reflection on, retrieval off.
    assert shared[0] == {"execution_mode": "reflection", "with_retrieval": False,
                         "with_rollback": True, "with_reschedule": True}


def test_order_variants_are_registerable_as_experiments():
    for variant in E.ORDER_ABLATIONS:
        assert variant in E.ABLATIONS
        cfg = E.experiment_config({"agents": {"router": {}}, "inference": {}}, variant,
                                  order_seed=1 if variant == "order_random" else None)
        assert cfg["agents"]["router"]["order_policy"] == E.ORDER_ABLATIONS[variant]["order_policy"]
        assert cfg["inference"]["save_lossless"] is True


def test_random_variant_requires_a_seed_and_others_reject_one():
    with pytest.raises(ValueError, match="order seed"):
        E.experiment_config({"agents": {"router": {}}, "inference": {}}, "order_random")
    with pytest.raises(ValueError, match="only applies"):
        E.experiment_config({"agents": {"router": {}}, "inference": {}}, "order_reverse", order_seed=3)


# --- router integration -----------------------------------------------------


class _FakeLLM:
    def __init__(self, plan):
        self.plan = plan
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return json.dumps({"plan": self.plan})


def _router(policy, *, seed=None, plan=None, offline=True):
    cfg = {"type": "offline" if offline else "custom", "order_policy": policy}
    if seed is not None:
        cfg["order_seed"] = seed
    return Router(cfg, {}, client=None if offline else _FakeLLM(plan or list(AGENDA)))


def test_router_applies_the_policy_to_the_offline_agenda():
    router = _router("reverse")
    assert router.schedule(AGENDA) == list(reversed(AGENDA))
    assert router.last_policy["policy"] == "reverse"
    assert router.last_policy["effective_order"] == list(reversed(AGENDA))


def test_router_reverse_reverses_the_llm_plan_not_the_agenda():
    """The LLM's plan is the baseline here; reversing the agenda would differ."""
    llm_order = ["brightening", "denoising", "deraining", "super-resolution", "motion deblurring"]
    assert llm_order != AGENDA  # otherwise the test cannot tell the two apart
    router = _router("reverse", plan=llm_order, offline=False)
    assert router.schedule(AGENDA) == list(reversed(llm_order))
    assert router.schedule(AGENDA) != list(reversed(AGENDA))


def test_router_records_the_seed_for_the_random_policy():
    router = _router("random", seed=7)
    schedule = router.schedule(AGENDA)
    assert schedule == O.order(AGENDA, "random", seed=7)
    assert router.last_policy["seed"] == 7


def test_router_record_carries_the_concrete_order():
    router = _router("expert")
    planned = router.schedule(AGENDA)
    assert router.last_policy["effective_order"] == planned
    assert sorted(planned) == sorted(AGENDA)


def test_default_policy_leaves_every_existing_run_unchanged():
    """A config without ``order_policy`` must behave exactly as before."""
    router = Router({"type": "offline"}, {})
    assert router.schedule(AGENDA) == AGENDA
    assert router.last_policy["policy"] == "router"


# --- batch integration ------------------------------------------------------


def _batch(tmp_path, variant, *, order_seed=None, task_order=None):
    """Drive run_experiments with a stub command so the record path is exercised."""
    import numpy as np
    from baseline.config import load_config
    from baseline.media import write_frames

    source = tmp_path / "frames"
    write_frames(source, [np.zeros((8, 8, 3), np.uint8)] * 2, 24)

    def runner(command, log, timeout):
        out = Path(command[command.index("--output") + 1]) / source.stem
        out.mkdir()
        summary = {"status": "complete", "trials": [], "initial_plan": ["denoising"],
                   "completed_tasks": ["denoising"], "pending_tasks": [], "lossless_output": None,
                   "state_transitions": []}
        if task_order is not None:
            summary["task_order"] = task_order
        (out / "summary.json").write_text(json.dumps(summary))
        return 0

    cfg = load_config(ROOT / "configs/baseline_p0.yaml")
    return E.run_experiments(cfg, [{"id": "sample", "input": str(source), "gt": str(source)}],
                             tmp_path / f"run-{variant}", variants=[variant], command_runner=runner,
                             evaluate_input=False, order_seed=order_seed)


def test_batch_writes_an_order_policy_manifest(tmp_path):
    _batch(tmp_path, "order_reverse")
    written = json.loads((tmp_path / "run-order_reverse" / "order_policy.json").read_text())
    assert list(written["variants"]) == ["order_reverse"]
    assert written["variants"]["order_reverse"]["policy"] == "reverse"
    assert "task_order" in written["note"]


def test_batch_records_the_concrete_order_and_seed(tmp_path):
    task_order = {"policy": "random", "seed": 99, "agenda": ["denoising"],
                  "planned_order": ["denoising"], "executed_order": ["denoising"]}
    records = _batch(tmp_path, "order_random", order_seed=99, task_order=task_order)
    assert records[0]["order_policy"] == "random"
    assert records[0]["task_order"] == task_order


def test_batch_without_the_random_seed_is_refused(tmp_path):
    """Unseeded is refused before any case runs, not silently randomised."""
    with pytest.raises(ValueError, match="seed"):
        _batch(tmp_path, "order_random")
    assert not (tmp_path / "run-order_random").exists()


# --- closed-loop policy ladder ---------------------------------------------


def test_policy_ladder_changes_exactly_one_knob_per_rung():
    """The ladder exists so a difference is attributable to one change.

    If a rung moved two switches, the comparison between it and the rung before
    it could not say which one mattered -- the failure mode that made the
    full-80 run's "one policy" description unusable.
    """
    ladder, steps = E.POLICY_LADDER, E.POLICY_LADDER_STEPS
    assert list(ladder) == list(steps)
    previous = None
    for name, policy in ladder.items():
        if previous is not None:
            changed = {key for key in set(policy) | set(previous)
                       if policy.get(key) != previous.get(key)}
            assert changed == {steps[name]}, (name, changed)
        previous = policy
    assert ladder["policy_legacy_aa"]["acceptance"] == "assessor"
    assert ladder["policy_recovery"]["acceptance"] == "identifier"
    assert ladder["policy_recovery"]["rollback_recovers_best"] is True
    # Every rung keeps reflection on: the ladder varies policy, not architecture.
    assert all(p["execution_mode"] == "reflection" for p in ladder.values())


def test_policy_ladder_is_registerable_and_reaches_the_config():
    for variant, policy in E.POLICY_LADDER.items():
        assert variant in E.ABLATIONS
        cfg = E.experiment_config({"agents": {"router": {}}, "inference": {}}, variant)
        for key in ("trigger_level", "acceptance", "rollback_recovers_best"):
            assert cfg["agents"]["router"][key] == policy[key]


def test_ladder_rungs_are_usable_policies():
    """Each rung must construct a loop; a rung that cannot run is not a policy."""
    from baseline.agents.identifier import LEVELS
    from baseline.orchestrator.loop import _trigger_threshold
    for name, policy in E.POLICY_LADDER.items():
        cfg = {"severity_levels": LEVELS}
        levels, index = _trigger_threshold(cfg, policy)
        assert levels == LEVELS
        assert index >= 1, name
