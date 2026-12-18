"""Order-coverage audit: the evidence has to be able to fail.

An audit that always says "fine" is worse than no audit. These tests build run
records by hand and inject the two failures that make an order comparison
meaningless — a differing diagnosis between variants, and a plan that is not a
permutation of the agenda — and check the audit reports them.
"""
import pytest

from baseline.audit import _order_review


def record(variant, case, *, agenda, planned, executed=None, policy=None, seed=None):
    return {"variant": variant, "id": case,
            "task_order": {"agenda": list(agenda), "planned_order": list(planned),
                           "executed_order": list(executed if executed is not None else planned),
                           "policy": policy, "seed": seed}}


AGENDA = ["denoising", "deraining", "brightening"]


def codes(findings):
    return [issue["code"] for issue in findings]


def test_consistent_variants_produce_no_findings():
    records = [record("order_router", "c1", agenda=AGENDA, planned=AGENDA, policy="router"),
               record("order_reverse", "c1", agenda=AGENDA,
                      planned=list(reversed(AGENDA)), policy="reverse")]
    findings, evidence = _order_review(records, ["order_router", "order_reverse"])
    assert findings == []
    assert evidence["agenda_mismatch_cases"] == []
    assert len(evidence["cases"]) == 2


def test_differing_agenda_voids_the_comparison():
    """If the diagnosis differed, the variants differ in more than order."""
    records = [record("order_router", "c1", agenda=AGENDA, planned=AGENDA, policy="router"),
               record("order_reverse", "c1", agenda=["denoising", "brightening"],
                      planned=["brightening", "denoising"], policy="reverse")]
    findings, evidence = _order_review(records, ["order_router", "order_reverse"])
    assert "order_agenda_differs_between_variants" in codes(findings)
    assert evidence["agenda_mismatch_cases"] == ["c1"]


def test_plan_that_drops_a_task_is_caught():
    records = [record("order_router", "c1", agenda=AGENDA, planned=["denoising", "deraining"],
                      policy="router")]
    findings, _ = _order_review(records, ["order_router"])
    assert "order_plan_not_a_permutation" in codes(findings)


def test_plan_that_duplicates_a_task_is_caught():
    records = [record("order_router", "c1", agenda=AGENDA,
                      planned=["denoising", "denoising", "deraining"], policy="router")]
    findings, _ = _order_review(records, ["order_router"])
    assert "order_plan_not_a_permutation" in codes(findings)


def test_executed_order_that_is_not_a_prefix_is_caught():
    """Reflection may stop early, but it must never reorder what did run."""
    records = [record("order_router", "c1", agenda=AGENDA, planned=AGENDA,
                      executed=["deraining", "denoising"], policy="router")]
    findings, _ = _order_review(records, ["order_router"])
    assert "order_executed_reordered" in codes(findings)


def test_early_stop_prefix_is_accepted():
    records = [record("order_router", "c1", agenda=AGENDA, planned=AGENDA,
                      executed=["denoising"], policy="router")]
    findings, _ = _order_review(records, ["order_router"])
    assert findings == []


def test_policy_name_must_match_the_variant():
    """A run labelled reverse that executed agenda order must not look like a result."""
    records = [record("order_reverse", "c1", agenda=AGENDA, planned=AGENDA, policy="router")]
    findings, _ = _order_review(records, ["order_reverse"])
    assert "order_policy_mismatch" in codes(findings)


def test_unseeded_random_is_caught():
    records = [record("order_random", "c1", agenda=AGENDA,
                      planned=["deraining", "denoising", "brightening"], policy="random")]
    findings, _ = _order_review(records, ["order_random"])
    assert "order_random_unseeded" in codes(findings)


def test_identical_plans_are_a_warning_not_a_pass():
    """A case where every policy planned the same order cannot separate them."""
    records = [record("order_router", "c1", agenda=["denoising"], planned=["denoising"], policy="router"),
               record("order_reverse", "c1", agenda=["denoising"], planned=["denoising"], policy="reverse")]
    findings, _ = _order_review(records, ["order_router", "order_reverse"])
    flagged = [issue for issue in findings if issue["code"] == "order_identical_across_variants"]
    assert flagged and flagged[0]["severity"] == "warning"


def test_records_without_task_order_are_ignored_not_flagged():
    """Old run directories predate this field; the audit must stay usable on them."""
    findings, evidence = _order_review([{"variant": "full", "id": "c1"}], ["full"])
    assert findings == []
    assert evidence["cases"] == []
