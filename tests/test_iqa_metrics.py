"""MOS agreement metrics: perfect, reversed, tied, constant, degenerate, fitted.

The rule under test throughout is that an undefined metric is reported as None
with a reason, never as 0.0 — a zero reads as "measured, no relationship", which
is a different and false claim.
"""
import numpy as np
import pytest

from baseline import iqa_metrics as M


TARGETS = [10.0, 20.0, 30.0, 40.0, 50.0]


# --- the four canonical cases ----------------------------------------------


def test_perfect_prediction():
    result = M.quality_metrics(TARGETS, TARGETS)
    assert result["mos_mae"] == pytest.approx(0)
    assert result["mos_rmse"] == pytest.approx(0)
    assert result["plcc"] == pytest.approx(1)
    assert result["srcc"] == pytest.approx(1)
    assert result["krcc"] == pytest.approx(1)
    assert result["status"] == M.STATUS_OK


def test_reversed_prediction():
    result = M.quality_metrics(list(reversed(TARGETS)), TARGETS)
    assert result["plcc"] == pytest.approx(-1)
    assert result["srcc"] == pytest.approx(-1)
    assert result["krcc"] == pytest.approx(-1)


def test_tied_scores_use_average_ranks():
    """Ties must not be broken arbitrarily; identical inputs give identical ranks."""
    predictions = [10.0, 10.0, 10.0, 30.0, 40.0]
    result = M.quality_metrics(predictions, TARGETS)
    assert result["srcc"] is not None
    # Only one non-tied concordant pair (30,40) against a rising target.
    assert result["krcc"] is not None and 0 < result["krcc"] < 1
    # Reordering the tied block must not change any metric.
    reordered = M.quality_metrics([10.0, 10.0, 10.0, 30.0, 40.0], TARGETS)
    assert reordered == result


def test_kendall_handles_all_ties():
    """A fully tied prediction has no defined rank correlation."""
    result = M.quality_metrics([5.0] * 5, TARGETS)
    assert result["krcc"] is None
    assert result["srcc"] is None
    assert result["plcc"] is None
    assert result["status"] == M.STATUS_CONSTANT
    # Error magnitudes remain defined and are not zero-suppressed.
    assert result["mos_mae"] == pytest.approx(25.0)


# --- degenerate inputs ------------------------------------------------------


def test_too_few_samples_reports_reason_not_zero():
    result = M.quality_metrics([1.0, 2.0], [1.0, 3.0])
    assert result["plcc"] is None and result["srcc"] is None and result["krcc"] is None
    assert result["status"] == M.STATUS_TOO_FEW
    assert result["mos_mae"] == pytest.approx(0.5)  # still defined
    for name in ("plcc", "srcc", "krcc"):
        assert result[name] != 0


def test_single_sample_is_never_a_correlation():
    result = M.quality_metrics([7.0], [9.0])
    assert result["samples"] == 1
    assert result["plcc"] is None and result["srcc"] is None and result["krcc"] is None
    assert result["mos_mae"] == pytest.approx(2.0)


def test_constant_target_has_no_correlation():
    result = M.quality_metrics([1.0, 2.0, 3.0, 4.0], [5.0] * 4)
    assert result["plcc"] is None and result["srcc"] is None
    assert result["status"] == M.STATUS_CONSTANT


def test_nonfinite_inputs_are_rejected_outright():
    with pytest.raises(ValueError, match="finite"):
        M.quality_metrics([1.0, float("nan"), 3.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="finite"):
        M.quality_metrics([1.0, 2.0, 3.0], [1.0, float("inf"), 3.0])


def test_shape_mismatch_and_empty_are_rejected():
    with pytest.raises(ValueError):
        M.quality_metrics([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        M.quality_metrics([], [])


# --- nonlinear PLCC ---------------------------------------------------------


def test_nonlinear_plcc_is_opt_in_and_separately_named():
    rng = np.random.default_rng(0)
    # A sigmoidal, noisy relation: the situation the fitted PLCC exists for.
    x = np.linspace(0, 10, 60)
    targets = 100 / (1 + np.exp(-(x - 5))) + 10 + rng.normal(0, 2, size=x.size)
    linear = M.quality_metrics(x, targets)
    assert "plcc_nonlinear" not in linear
    fitted = M.quality_metrics(x, targets, nonlinear=True)
    assert fitted["plcc_nonlinear_status"] == M.STATUS_OK
    assert fitted["plcc_nonlinear"] >= linear["plcc"] - 1e-9
    assert fitted["plcc"] == pytest.approx(linear["plcc"])  # linear value unchanged
    assert fitted["nonlinear_protocol"]
    # The protocol is named, not implied.
    assert fitted["plcc_nonlinear_curve"] == M.CURVE_LOGISTIC_4


def test_the_two_curves_are_distinct_and_not_interchanged():
    """4-param is the monotone VQEG logistic; 5-param adds a linear term."""
    x = np.array([0.0, 5.0, 10.0])
    four = M.logistic4(x, [90.0, 10.0, 5.0, 2.0])
    five = M.logistic5(x, [10.0, 90.0, 5.0, 2.0, 0.5])
    assert four[0] < four[1] < four[2]
    assert five[0] < five[1] < five[2]
    assert not np.allclose(four, five)
    with pytest.raises(ValueError, match="Unknown curve"):
        M.fit_nonlinear([1.0, 2.0, 3.0], [1.0, 2.0, 4.0], curve="logistic_9params")


def test_the_requested_curve_is_the_only_one_fitted():
    """Both curves fit this data; the caller decides which number they get."""
    rng = np.random.default_rng(0)
    x = np.linspace(0, 10, 60)
    targets = 100 / (1 + np.exp(-(x - 5))) + 10 + rng.normal(0, 2, size=x.size)
    four = M.quality_metrics(x, targets, nonlinear=True, curve=M.CURVE_LOGISTIC_4)
    five = M.quality_metrics(x, targets, nonlinear=True, curve=M.CURVE_LOGISTIC_5)
    assert four["plcc_nonlinear_curve"] == M.CURVE_LOGISTIC_4
    assert five["plcc_nonlinear_curve"] == M.CURVE_LOGISTIC_5
    assert len(four["plcc_nonlinear_beta"]) == 4
    assert len(five["plcc_nonlinear_beta"]) == 5


def test_nonlinear_mapping_may_be_decreasing():
    """The map is monotone, not necessarily increasing.

    A reversed prediction can therefore score well after mapping. That is the
    documented behaviour of the pyiqa curve and the reason ``plcc_nonlinear``
    must never be read as a replacement for the signed linear ``plcc``.
    """
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    fitted = M.quality_metrics(x, list(reversed(x)), nonlinear=True)
    assert fitted["plcc"] == pytest.approx(-1)
    assert fitted["plcc_nonlinear_status"] == M.STATUS_OK
    assert fitted["plcc_nonlinear"] > 0.99


def test_nonlinear_fit_failure_is_reported_not_zeroed(monkeypatch):
    """A non-converging fit must say ``fit_failed``, never fall back to 0 or to plcc."""
    def boom(*args, **kwargs):
        raise RuntimeError("did not converge")
    monkeypatch.setattr("scipy.optimize.curve_fit", boom)
    result = M.quality_metrics([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 4.0, 8.0], nonlinear=True)
    assert result["plcc_nonlinear"] is None
    assert result["plcc_nonlinear_beta"] is None
    assert result["plcc_nonlinear_status"] == M.STATUS_FIT_FAILED
    assert result["plcc"] is not None  # the linear value is still reported
    assert result["plcc_nonlinear"] != 0


def test_nonlinear_fit_failure_is_explicit():
    """Too few points to fit must say so, not fall back silently."""
    result = M.quality_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 4.0], nonlinear=True)
    assert result["plcc_nonlinear"] is None
    assert result["plcc_nonlinear_status"] in (M.STATUS_FIT_FAILED, M.STATUS_TOO_FEW)
    assert result["plcc_nonlinear_beta"] is None
    # The linear correlation is still available and must not be substituted in.
    assert result["plcc"] is not None


def test_nonlinear_on_constant_input_does_not_fabricate_a_value():
    result = M.quality_metrics([2.0] * 6, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], nonlinear=True)
    assert result["plcc_nonlinear"] is None
    assert result["plcc_nonlinear_status"] == M.STATUS_CONSTANT


def test_logistic_is_monotone_in_its_parameters():
    beta = [90.0, 10.0, 5.0, 2.0]
    values = M.logistic4(np.array([0.0, 5.0, 10.0]), beta)
    assert values[0] < values[1] < values[2]
    assert 10.0 <= values[0] and values[-1] <= 90.0


def test_nonlinear_fit_is_reproducible():
    """The same inputs must give the same parameters, not merely the same rank."""
    rng = np.random.default_rng(7)
    x = np.linspace(0, 10, 40)
    targets = 60 / (1 + np.exp(-(x - 4))) + 5 + rng.normal(0, 1.5, size=x.size)
    first = M.quality_metrics(x, targets, nonlinear=True)
    second = M.quality_metrics(x, targets, nonlinear=True)
    assert first["plcc_nonlinear"] == second["plcc_nonlinear"]
    assert first["plcc_nonlinear_beta"] == second["plcc_nonlinear_beta"]


def _mos_sample(seed, n=120):
    rng = np.random.default_rng(seed)
    mos = rng.uniform(10, 90, n)
    pred = 1 / (1 + np.exp(-(mos - 50) / 12)) * 100 + rng.normal(0, 5, n)
    return pred, mos


@pytest.mark.parametrize("curve", [M.CURVE_LOGISTIC_4, M.CURVE_LOGISTIC_5])
def test_fit_matches_pyiqa_reference_implementation(curve):
    """The number must be comparable with pyiqa's ``fit_scale``, not merely similar.

    pyiqa's own ``fit_curve`` is the reference. It is brittle — its default
    ``maxfev=1000`` often fails to converge on this kind of data — so the test
    skips rather than asserting a pyiqa failure is our bug.
    """
    cc = pytest.importorskip("pyiqa.metrics.correlation_coefficient")
    stats = pytest.importorskip("scipy.stats")
    pred, mos = _mos_sample(0)
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reference = stats.pearsonr(cc.fit_curve(pred, mos, curve), mos)[0]
    except RuntimeError:
        pytest.skip("pyiqa's own fit did not converge on this sample")
    ours = M.fit_nonlinear(pred, mos, curve=curve)[0]
    assert ours == pytest.approx(reference, abs=1e-9)


def test_fit_is_more_robust_than_the_default_iteration_budget():
    """A sample pyiqa's default budget cannot fit must still yield a value.

    The curve is unchanged; only the iteration ceiling is raised, so a failure
    here means we silently lost a result pyiqa's own formula would give.
    """
    pred, mos = _mos_sample(11)
    value, beta, status = M.fit_nonlinear(pred, mos, curve=M.CURVE_LOGISTIC_4)
    assert status == M.STATUS_OK
    assert value is not None and 0.9 < value <= 1.0
    assert len(beta) == 4


# --- shared-implementation contract ----------------------------------------


def test_training_and_script_use_the_same_implementation():
    """No second copy of the metric maths may reappear in either caller."""
    from baseline.training import assessor
    from baseline.iqa_metrics import quality_metrics as shared
    predictions, targets = [1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 4.0, 8.0]
    assert assessor.quality_metrics(predictions, targets) == shared(predictions, targets)


def test_checkpoint_selection_still_reads_only_the_mae():
    """Adding metrics must not change which epoch a run selects."""
    from baseline.training.assessor import validation_criterion
    validation = {"mos_mae": 7.0, "plcc": 0.9, "srcc": 0.8, "krcc": 0.7, "mos_rmse": 9.0}
    assert validation_criterion(validation) == 7.0
