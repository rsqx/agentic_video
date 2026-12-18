"""Pure-protocol tests for the unseen-combination dataset.

No frames are written here: the split, the case plan and its declarations are
pure functions, and the point of the protocol is that they can be inspected
before any data exists. Generation and auditing live in
``test_unseen_audit.py``.
"""
import random

import pytest

from baseline.agents.identifier import LEVELS, VIDEO_DEGRADATIONS
from baseline.data import degradations
from baseline.data.unseen_combinations import (DEFAULT_COMBO_SIZES, PROTOCOL_NAME, all_combinations,
                                               combo_sequence, combo_set, fold_combinations,
                                               parameter_record, plan_cases)


def _sources(train=3, val=1, test=2):
    rows, index = [], 0
    for split, count in (("train", train), ("val", val), ("test", test)):
        for _ in range(count):
            index += 1
            rows.append({"source_id": f"{split}-{index}", "source_sha256": f"{index:064x}",
                         "source_group": f"{split}-{index}", "split": split,
                         "video": f"/nonexistent/{index}"})
    return rows


def _plan(source_count=2, **overrides):
    options = dict(seed=7, combo_sizes=(2,), combos_per_cell=2, combos_per_source=1,
                   severities=["low"], unseen_combo_fraction=0.2,
                   held_out_sources=["test-5", "test-6"])
    options.update(overrides)
    sources = _sources(test=source_count)
    return plan_cases(sources, **options)


# --- the pool ----------------------------------------------------------------

def test_default_pool_size_is_the_arithmetic_we_documented():
    combos = all_combinations()
    assert len(combos) == 392
    assert len({combo_set(c) for c in combos}) == 84
    assert len(set(combos)) == 392 == sum(
        len(list(__import__("itertools").permutations(VIDEO_DEGRADATIONS, size)))
        for size in DEFAULT_COMBO_SIZES)


def test_pool_rejects_impossible_sizes():
    with pytest.raises(ValueError, match="integers >= 2"):
        all_combinations(sizes=(1,))
    with pytest.raises(ValueError, match="Duplicate"):
        all_combinations(sizes=(2, 2))
    with pytest.raises(ValueError, match="Cannot choose"):
        all_combinations(sizes=(9,))


# --- the split ---------------------------------------------------------------

def test_set_split_holds_out_whole_sets_so_every_order_is_unseen():
    combos = all_combinations()
    seen, unseen = fold_combinations(combos, 0, unseen_fraction=0.2)
    assert len(seen) == 67 and len(unseen) == 17
    for combo in combos:
        target = unseen if combo_set(combo) in unseen else seen
        assert combo_set(combo) in {combo_set(c) for c in target}
        # Set membership decides the pool for every permutation of the set.
        assert (combo_set(combo) in unseen) == (combo_set(combo) not in seen)


def test_sequence_split_holds_out_individual_orders():
    combos = all_combinations()
    seen, unseen = fold_combinations(combos, 0, unseen_fraction=0.2, identity="sequence")
    assert len(seen) + len(unseen) == 392
    # The same set can straddle the boundary, which is the point of this mode.
    straddling = {combo_set(c) for c in unseen} & {combo_set(c) for c in seen}
    assert straddling, "a sequence split that never straddles a set is really a set split"


def test_split_reproducible_and_seed_sensitive():
    combos = all_combinations()
    first = fold_combinations(combos, 3, unseen_fraction=0.2)
    assert first == fold_combinations(combos, 3, unseen_fraction=0.2)
    assert first != fold_combinations(combos, 4, unseen_fraction=0.2)


def test_split_refuses_a_bad_seed_or_fraction():
    combos = all_combinations()
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="strictly between"):
            fold_combinations(combos, 0, unseen_fraction=bad)
    with pytest.raises(ValueError, match="integer seed"):
        fold_combinations(combos, 1.5, unseen_fraction=0.2)
    with pytest.raises(ValueError, match="integer seed"):
        fold_combinations(combos, True, unseen_fraction=0.2)
    with pytest.raises(ValueError, match="identity"):
        fold_combinations(combos, 0, unseen_fraction=0.2, identity="bag")


def test_split_needs_two_units_to_hold_anything_out():
    with pytest.raises(ValueError, match="at least two"):
        fold_combinations([("noise", "dark"), ("dark", "noise")], 0, unseen_fraction=0.2)


# --- the case plan -----------------------------------------------------------

def test_plan_is_deterministic():
    assert _plan() == _plan()


def test_plan_records_set_and_sequence_for_every_case():
    plan, declaration = _plan()
    assert declaration["protocol"] == PROTOCOL_NAME
    assert declaration["combination_identity"] == "set"
    unseen = {tuple(s) for s in declaration["unseen_combinations"]}
    seen = {tuple(s) for s in declaration["seen_combinations"]}
    assert seen and unseen and seen.isdisjoint(unseen)
    for case in plan:
        operations = case["operations"]
        assert 2 <= len(operations) <= 3 and len(set(operations)) == len(operations)
        assert list(case["combo_set"]) == sorted(operations)
        assert list(case["combo_sequence"]) == operations
        assert case["combo_seen"] == (tuple(sorted(operations)) in seen)
        if case["cell"] == "test_unseen_combo":
            assert tuple(sorted(operations)) in unseen
        if case["cell"] == "test_seen_combo":
            assert tuple(sorted(operations)) in seen


def test_plan_keeps_sources_inside_their_split():
    plan, declaration = _plan()
    train_sources = {c["source_id"] for c in plan if c["cell"] in ("train", "val")}
    test_sources = {c["source_id"] for c in plan if c["cell"].startswith("test")}
    assert not (train_sources & test_sources)
    assert not (train_sources & set(declaration["held_out_sources"]))
    assert test_sources


def test_set_identity_draws_the_order_rather_than_inheriting_it():
    """Under set identity the split says nothing about order, so order is drawn.

    The declaration must say so; otherwise a reader would assume the recorded
    order was the held-out quantity.
    """
    plan, declaration = _plan(severities=list(LEVELS[1:]))
    assert "order is still drawn" in declaration["identity"]["note"]
    assert declaration["identity"]["also_audited"] == "sequence"
    # Every recorded sequence is a real permutation of its set.
    for case in plan:
        assert sorted(case["combo_sequence"]) == list(case["combo_set"])


def test_sequence_identity_uses_the_split_key_verbatim():
    plan, declaration = _plan(combo_identity="sequence")
    assert declaration["identity"]["primary"] == "sequence"
    assert "violated by construction" in declaration["identity"]["note"]
    unseen = {tuple(s) for s in declaration["unseen_combinations"]}
    for case in plan:
        if case["cell"] == "test_unseen_combo":
            assert tuple(case["combo_sequence"]) in unseen


def test_plan_refuses_a_missing_held_out_source():
    with pytest.raises(ValueError, match="held-out source"):
        _plan(held_out_sources=[])
    with pytest.raises(ValueError, match="positive integer"):
        _plan(combos_per_cell=0)
    with pytest.raises(ValueError, match="active levels"):
        _plan(severities=["none"])


def test_plan_needs_a_source_for_every_cell():
    with pytest.raises(ValueError, match="no sources"):
        _plan(source_count=0)


# --- parameters --------------------------------------------------------------

def test_parameter_record_matches_the_declared_table():
    record = parameter_record(["noise", "low frame rate"], "high")
    rank = LEVELS.index("high")
    assert record["noise"]["parameter"] == "noise_sigma"
    assert record["noise"]["value"] == degradations.PARAMETERS["noise_sigma"][rank]
    assert record["low frame rate"]["value"] == degradations.PARAMETERS["frame_drop_factor"][rank]
    assert set(record) == {"noise", "low frame rate"}
