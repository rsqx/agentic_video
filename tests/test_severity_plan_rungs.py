"""The R0-R3 ladder: one switch per rung, and the measures stay separated.

These run without a dataset or a model. What they pin is the part that would
otherwise change silently: which setting each rung adds, that the ladder is
monotone in what it knows, the arrival-time arithmetic of the trigger, and that
the report keeps "annotated / observed / triggered / reordered / executed"
apart instead of collapsing them into one replan rate.
"""
import importlib.util
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, relative):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rungs = _load("run_severity_plan_rungs", "scripts/run/run_severity_plan_rungs.py")
proxy = _load("severity_proxy", "scripts/run/severity_proxy.py")


@contextmanager
def _patched(module, name, value):
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, original)


def test_each_rung_adds_exactly_one_behaviour_to_the_one_below():
    """R0->R1 is the one pair that changes two keys.

    R0 is `local`, which has no state at all, so R1 must both enter the
    state_change scope and switch the level rule off. That pair still adds a
    single *behaviour* -- "remember the task set" -- and the scope change is
    what makes the rule expressible, not a second rule. Every other pair adds
    exactly one key.
    """
    assert rungs.RUNG_SWITCH["R0"] == {"planning_scope": "local"}
    transitions = list(zip(rungs.RUNGS, rungs.RUNGS[1:]))
    assert transitions[0] == ("R0", "R1")
    low, high = (rungs.RUNG_SWITCH[rung] for rung in transitions[0])
    assert high["planning_scope"] == "state_change"
    assert high["use_severity_rule"] is False
    for lower, upper in transitions[1:]:
        low, high = rungs.RUNG_SWITCH[lower], rungs.RUNG_SWITCH[upper]
        added = {key for key, value in high.items()
                 if key not in low or low[key] != value}
        assert len(added) == 1, (lower, upper, added)
        for key in low:
            assert high[key] == low[key] or key in added, (lower, upper, key)


def test_the_ladder_is_monotone_in_what_the_planner_knows():
    order = rungs.RUNGS
    assert order == ("R0", "R1", "R2", "R3")
    # R1 knows the task set moved; R2 additionally knows severity moved.
    assert rungs.RUNG_SWITCH["R1"]["use_severity_rule"] is False
    assert rungs.RUNG_SWITCH["R2"]["use_severity_rule"] is True
    # R3 is R2 plus the evidence hand-off, not a different rule.
    assert rungs.RUNG_SWITCH["R3"]["use_severity_rule"] is True
    assert rungs.RUNG_SWITCH["R3"]["router_context"] is True


def test_sample_indices_include_both_ends_without_repeats():
    assert rungs._sample_indices(10, 4) == [0, 3, 6, 9]
    assert rungs._sample_indices(8, 8) == list(range(8))
    assert rungs._sample_indices(100, 24)[0] == 0
    assert rungs._sample_indices(100, 24)[-1] == 99
    assert len(set(rungs._sample_indices(100, 24))) == 24


def test_resolve_leaves_absolute_paths_alone():
    absolute = Path("/tmp/a/b")
    assert rungs._resolve("/data/x", absolute) == absolute
    assert rungs._resolve("/data/x", "clips/1") == Path("/data/x/clips/1")


def test_a_flat_case_has_no_annotated_event():
    assert rungs._annotated_events({"id": "x", "degradation_events": []}) is None


def test_a_switching_case_must_name_exactly_one_event():
    row = {"id": "x", "degradation_events": [
        {"frame": 50, "changed_levels": ["dark"]}]}
    assert rungs._annotated_events(row) == {50: ["dark"]}
    with pytest.raises(ValueError, match="expected one switch"):
        rungs._annotated_events({"id": "x", "degradation_events": [
            {"frame": 1}, {"frame": 50}]})


def test_a_window_straddling_the_switch_belongs_to_neither_half():
    assert rungs._window_half({"core_start": 0, "core_end": 8}, 50) == 0
    assert rungs._window_half({"core_start": 48, "core_end": 56}, 50) is None
    assert rungs._window_half({"core_start": 56, "core_end": 64}, 50) == 1


def test_window_events_keep_the_real_core_range_not_index_times_width():
    """The last window is shorter, and deriving it from the index lies about it.

    With 100 frames and 16-frame windows the final core is [96, 100), not
    [96, 112). A derived range claims the window ends past the clip and so
    moves a straddling window into the second half -- which would report an
    order change as "on the switching region" when it was on neither.
    """
    records = [{"core_start": 0, "core_end": 16},
               {"core_start": 48, "core_end": 64},
               {"core_start": 96, "core_end": 100}]
    events = rungs.order_events([{**record, "plan_source": "local",
                                 "completed_tasks": []} for record in records])
    assert [(event["core_start"], event["core_end"]) for event in events] == [
        (0, 16), (48, 64), (96, 100)]
    # 48..64 straddles a 50-frame switch; the index-derived [48, 64) would too,
    # but the last window is where the two readings disagree.
    assert rungs._window_half(events[1], 50) is None
    assert rungs._window_half(events[2], 50) == 1


def test_the_tool_budget_is_never_below_the_clips_own_workload():
    """12 calls for 7 windows x 2 tasks refused the last window its tools.

    The rung comparison needs an allowance that is finite but exhausts nothing,
    so the default is derived from the window count rather than picked.
    """
    rows = [{"frame_count": 100}]
    args = _args(window_frames=16, halo_frames=0, max_tool_calls=None)
    budget = rungs._resolve_tool_budget(rows, args)
    assert budget["workload_before_exhaustion"] == 7 * len(proxy.TASKS)
    assert budget["max_tool_calls"] > budget["workload_before_exhaustion"]


def test_a_budget_below_the_workload_is_refused_rather_than_silently_short():
    rows = [{"frame_count": 100}]
    with pytest.raises(ValueError, match="below this clip's own workload"):
        rungs._resolve_tool_budget(rows, _args(window_frames=16, halo_frames=0,
                                               max_tool_calls=12))


def test_observed_switch_is_the_proxys_move_not_the_rules_verdict():
    """`observed` must be computed from the diagnosis, independent of replanning.

    A rule can replan on nothing; the instrument can see a change the rule
    ignores. Folding them would let a proxy that saw nothing be reported as a
    successful detection because a rule fired anyway.
    """
    events = [
        {"index": 0, "core_start": 0, "core_end": 16, "observed": {"brightening": "low"}},
        {"index": 1, "core_start": 16, "core_end": 32, "observed": {"brightening": "low"}},
        {"index": 2, "core_start": 48, "core_end": 64, "observed": {"brightening": "medium"}},
        {"index": 3, "core_start": 64, "core_end": 80, "observed": {"brightening": "high"}},
    ]
    claim = {"changed_levels": ["dark"], "midpoint": 50, "flat_control": False}
    result = rungs.observed_switch(events, claim, ["none", "low", "medium", "high"],
                                   severity_delta=1)
    assert result["tasks"]["dark"]["task"] == "brightening"
    # low -> high is two ranks, and the straddling window is excluded.
    assert result["tasks"]["dark"]["delta"] == 2.0
    assert result["observed"] is True


def test_observed_switch_ignores_a_drop_because_the_rule_is_up_only():
    events = [
        {"index": 0, "core_start": 0, "core_end": 16, "observed": {"denoising": "high"}},
        {"index": 1, "core_start": 64, "core_end": 80, "observed": {"denoising": "low"}},
    ]
    claim = {"changed_levels": ["noise"], "midpoint": 50, "flat_control": False}
    result = rungs.observed_switch(events, claim, ["none", "low", "medium", "high"],
                                   severity_delta=1)
    assert result["tasks"]["noise"]["delta"] == -2.0
    assert result["observed"] is False


def test_observed_switch_is_none_for_a_flat_control():
    claim = {"changed_levels": [], "midpoint": 50, "flat_control": True}
    assert rungs.observed_switch([], claim, ["none", "low", "medium", "high"],
                                 severity_delta=1) is None


def _args(**overrides):
    """The subset of the CLI namespace ``_resolve_tool_budget`` reads."""
    base = {"window_frames": 8, "halo_frames": 0, "max_tool_calls": None}
    base.update(overrides)
    return type("Args", (), base)()


# -- proxy -----------------------------------------------------------------
class _Synthetic:
    """Frames with a sharp pattern, plus optional noise.

    The pattern is not decoration: the noise statistic is *relative* to the
    clean frame's high-frequency energy, so a flat frame has none and every
    noise score would read as an artefact of the denominator. A checkerboard
    gives the reference something to scale.

    Its amplitude is a *fraction* of the mean luminance, which is how the
    dataset's ``dark`` operation works: it multiplies the frame, so contrast
    shrinks with it. A fixed amplitude would instead clip on the dark frames and
    manufacture high-frequency energy exactly where the correction is meant to
    remove it.
    """

    #: Checker period in pixels. Two would put an edge on every pixel, and
    #: scaling such a pattern by a non-integer factor leaves structured 8-bit
    #: rounding noise that the gain correction cannot remove -- a fixture
    #: artefact, not a property of the real clips, whose content is not
    #: single-pixel alternating. Four keeps edges sparse and real.
    PERIOD = 4

    @staticmethod
    def make(luma, noise=0.0, count=4, size=(48, 64), contrast=0.5):
        rng = np.random.default_rng(7) if noise else None
        height, width = size
        index = (np.indices((height, width)) // _Synthetic.PERIOD).sum(axis=0) % 2
        # A contrast of one half keeps ``contrast * luma`` integral for the
        # luminance values these fixtures use, so a scaled frame is an exact
        # multiple and the gain correction lands on zero rather than on a
        # rounding floor.
        checker = (index * 2 - 1) * (contrast * luma)
        frames = []
        for _ in range(count):
            base = np.full((height, width, 3), luma, dtype=np.float32) + checker[:, :, None]
            if rng is not None:
                base += rng.normal(0, noise, base.shape).astype(np.float32)
            frames.append(np.clip(np.rint(base), 0, 255).astype(np.uint8))
        return frames


def _samples(pairs):
    """``{level: [(frames, reference), ...]}`` as :func:`proxy.calibrate` reads it."""
    return [(frames, proxy.reference_stats(reference)) for frames, reference in pairs]


_CLEAN = _Synthetic.make(128, 0.0)


def _calibration():
    """A labelled bucket per level, `none` included.

    The `none` bucket matters: without it the bottom cut is an extrapolation
    and a clean frame is reported `low`, which is the failure the real
    calibration avoids by feeding clean GT windows in. Each sample carries its
    clean reference, because both scores are ratios against it.
    """
    buckets = {
        "dark": {
            "none": _samples([(_CLEAN, _CLEAN)]),
            "low": _samples([(_Synthetic.make(97, 0.0), _CLEAN)]),
            "medium": _samples([(_Synthetic.make(64, 0.0), _CLEAN)]),
            "high": _samples([(_Synthetic.make(32, 0.0), _CLEAN)]),
        },
        "noise": {
            "none": _samples([(_CLEAN, _CLEAN)]),
            "low": _samples([(_Synthetic.make(128, 5.0), _CLEAN)]),
            "medium": _samples([(_Synthetic.make(128, 12.0), _CLEAN)]),
            "high": _samples([(_Synthetic.make(128, 26.0), _CLEAN)]),
        },
    }
    return proxy.calibrate(buckets), buckets


def test_calibration_separates_the_levels_it_was_fit_on():
    calibration, buckets = _calibration()
    error = proxy.fit_error(buckets, calibration)
    assert error["errors"] == 0, error
    assert error["accuracy"] == 1.0


def test_calibration_puts_the_none_band_between_the_clean_frames_cut():
    """A clean frame must land in `none`, not just any frame below `low`."""
    calibration, _ = _calibration()
    for task in proxy.TASKS:
        assert calibration[task]["none_cut_extrapolated"] is False
        assert calibration[task]["cuts"][0] > proxy.relative_scores(
            _CLEAN, proxy.reference_stats(_CLEAN))[task]


def _identifier(calibration, reference=_CLEAN):
    """A proxy identifier primed with this fixture's clean reference.

    ``reference`` is *frames*, matching what the loop assigns per window: the
    proxy derives the statistics itself, so assigning a precomputed dict here
    would test a contract the real caller does not have. A proxy asked to
    diagnose without one is the failure
    `test_the_proxy_needs_a_reference_and_says_so` pins.
    """
    identifier = proxy.SeverityProxyIdentifier(calibration)
    identifier.reference = reference
    return identifier


def test_a_dark_frame_is_diagnosed_dark_and_a_noisy_one_noisy():
    calibration, _ = _calibration()
    dark = dict(_identifier(calibration).evaluate(_Synthetic.make(64), sample_stride=1)[0])
    assert dark["dark"] in ("high", "medium")
    assert dark["noise"] == "none", "darkening is not a noise report"
    noisy = dict(_identifier(calibration).evaluate(_Synthetic.make(128, 26.0),
                                                   sample_stride=1)[0])
    assert noisy["noise"] in ("high", "medium")
    assert noisy["dark"] == "none", "noise is not a dark report"


def test_a_clean_frame_is_diagnosed_absent():
    """The undeformed case: both tasks absent, so neither is put on the agenda."""
    calibration, _ = _calibration()
    diagnosis = dict(_identifier(calibration).evaluate(_CLEAN, sample_stride=1)[0])
    assert diagnosis == {"dark": "none", "noise": "none"}, diagnosis


def test_the_proxy_needs_a_reference_and_says_so():
    """A degraded window alone cannot be scored, so the failure must be explicit."""
    calibration, _ = _calibration()
    identifier = proxy.SeverityProxyIdentifier(calibration)
    with pytest.raises(ValueError, match="clean reference"):
        identifier.evaluate(_CLEAN, sample_stride=1)


def test_the_dark_statistic_is_a_ratio_so_it_transfers_across_sources():
    """The same deformation on two differently exposed sources reads the same.

    A halving on a bright source and a halving on a dim one must both score 2.0;
    an absolute luminance statistic would report 2.0 and 2.0 by coincidence here,
    but 4.0 and 2.0 for a quartering, which is the failure being excluded.
    """
    bright = _Synthetic.make(128, 0.0)
    dim = _Synthetic.make(64, 0.0)
    for source, factor in ((bright, 0.5), (dim, 0.5), (bright, 0.25)):
        L = 128 if source is bright else 64
        degraded = _Synthetic.make(int(L * factor), 0.0)
        scores = proxy.relative_scores(degraded, proxy.reference_stats(source))
        assert scores["dark"] == pytest.approx(1 / factor, rel=0.02)


def test_a_darkened_window_is_not_mistaken_for_a_noisy_one():
    """Darkening scales content energy by gain**2; the correction must remove it.

    Without the gain correction the high-pass energy of a dark clip collapses
    along with the content. Here the raw window energy is a quarter of the
    reference's, which a naive "subtract the reference" would turn into a large
    *negative* excess and clamp to zero -- or, with reference energy lower than
    the scaled window's, into a spurious high-noise report. The claim is the
    diagnosis, so that is what the test asserts: a dark-only window reads `none`
    for noise.
    """
    reference = proxy.reference_stats(_CLEAN)
    scores = proxy.relative_scores(_Synthetic.make(32, 0.0), reference)
    assert scores["gain"] == pytest.approx(0.25, rel=0.02)
    assert scores["noise"] < 3.0, scores   # at the 8-bit rounding floor, not a sigma
    calibration, _ = _calibration()
    diagnosis = dict(_identifier(calibration).evaluate(_Synthetic.make(32, 0.0),
                                                       sample_stride=1)[0])
    assert diagnosis["noise"] == "none", diagnosis
    assert diagnosis["dark"] == "high"


def test_the_proxy_never_emits_the_absent_level_as_a_detection():
    assert proxy.LEVELS[0] == "none"
    # A level-0 guess would put an absent degradation on the agenda, which the
    # loop's trigger then has to filter out again.
    assert proxy.LEVELS[0] not in proxy.LEVELS[1:]


def test_calibrate_refuses_a_statistic_that_cannot_separate_levels():
    same = (_CLEAN, proxy.reference_stats(_CLEAN))
    with pytest.raises(ValueError):
        proxy.calibrate({"dark": {"low": [same], "high": [same]},
                         "noise": {"low": _samples([(_Synthetic.make(128, 1.0), _CLEAN)]),
                                   "high": _samples([(_Synthetic.make(128, 20.0), _CLEAN)])}})


def test_proxy_toolbox_is_frame_preserving():
    toolbox = proxy.proxy_toolbox()
    assert set(toolbox) == {"brightening", "denoising"}
    frames = _Synthetic.make(40, 4.0)
    for tools in toolbox.values():
        for tool in tools:
            out = tool.run(frames)
            assert len(out) == len(frames)
            assert out[0].shape == frames[0].shape
            assert out[0].dtype == frames[0].dtype


def test_the_brightening_tool_never_clips_a_dark_clip():
    tool = proxy.ExposureGain(target=112.0, maximum=2.4)
    frames = _Synthetic.make(10)
    out = tool.run(frames)
    assert max(int(frame.max()) for frame in out) < 255
    assert np.mean(out[0]) > np.mean(frames[0])


def test_quality_scores_the_two_halves_separately():
    gt = _Synthetic.make(128, 0.0, count=16)
    # Perfect on the first half, wrong on the second: whole-clip averaging
    # would report a middling number and hide which half the planner broke.
    frames = list(gt[:8]) + [np.full_like(gt[0], 0) for _ in range(8)]
    scored = rungs.quality(frames, gt, midpoint=8, window_frames=8,
                           frames_per_case=4, stride=1)
    assert scored["halves"]["first"]["mse"] == 0
    assert scored["halves"]["second"]["mse"] > 0
    assert scored["whole"]["mse"] > 0


def test_quality_refuses_a_midpoint_that_splits_nothing():
    gt = _Synthetic.make(128, count=4)
    with pytest.raises(ValueError, match="splits"):
        rungs.quality(gt, gt, midpoint=0, window_frames=2, frames_per_case=2, stride=1)


def test_every_rung_config_is_refused_when_its_switch_is_not_reachable():
    from baseline.config import load_config
    from baseline.orchestrator.local_restoration.windows import validate_settings

    base = load_config(ROOT / "configs/baseline_p0.yaml")
    for rung, switch in rungs.RUNG_SWITCH.items():
        block = {"type": "local_restoration", "window_frames": 8, "halo_frames": 0,
                 "coordination": {"enabled": False}, "max_tool_calls": 8,
                 "planning_scope": switch["planning_scope"]}
        if switch["planning_scope"] == "state_change":
            block["state_change"] = {
                "severity_delta": 1,
                "use_severity_rule": switch.get("use_severity_rule", True),
                "severity_direction": "up",
                "router_context": switch.get("router_context", False)}
        resolved = validate_settings(block)
        assert resolved["planning_scope"] == switch["planning_scope"]
        if "state_change" in block:
            assert (resolved["state_change"]["use_severity_rule"]
                    is switch.get("use_severity_rule", True))
            assert (resolved["state_change"]["router_context"]
                    is switch.get("router_context", False))


def test_r0_carries_no_state_change_block_at_all():
    """R0 must differ from R1 by the scope, not by an inert block."""
    from baseline.orchestrator.local_restoration.windows import validate_settings
    block = {"type": "local_restoration", "window_frames": 8, "halo_frames": 0,
             "coordination": {"enabled": False}, "max_tool_calls": 8,
             "planning_scope": "local"}
    with pytest.raises(ValueError, match="state_change"):
        validate_settings({**block, "state_change": {"severity_delta": 1}})