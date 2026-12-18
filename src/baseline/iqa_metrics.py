"""Shared MOS/prediction agreement metrics.

One implementation, used by training validation and by offline evaluation, so
the numbers reported in a run's history and the numbers reported by a separate
evaluation script cannot drift apart.

Conventions
-----------
* ``mos_mae`` / ``mos_rmse`` use the MOS scale directly.
* ``srcc`` / ``krcc`` are rank correlations and are invariant to any monotone
  rescaling, so they are computed on the raw values.
* ``plcc`` is linear Pearson on the raw values; ``plcc_nonlinear`` is Pearson
  after a fitted logistic map and is reported under a different name with its
  fit protocol recorded. They are never interchanged.

Degenerate inputs return ``None`` rather than a number. A sample that is too
small, a constant prediction, or a failed fit has no defined correlation, and
returning 0.0 there would read as "measured, no relationship" instead of
"not measurable". Every entry also carries a ``status`` string so a caller can
distinguish the reasons.
"""
import numpy as np

# Below this many samples no correlation is reported. Pearson on 2 points is
# always exactly +/-1 whatever the values, so it measures nothing; 3 is kept
# because the existing contract reports it and because MAE/RMSE remain defined
# at any size. The threshold is deliberately not raised further: doing so would
# silently rewrite previously-reported correlations on small subsets.
MIN_SAMPLES = 3

STATUS_OK = "ok"
STATUS_TOO_FEW = "too_few_samples"
STATUS_CONSTANT = "constant_input"
STATUS_FIT_FAILED = "fit_failed"


def _finite_vectors(predictions, targets):
    predictions = np.asarray(predictions, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if predictions.shape != targets.shape or predictions.ndim != 1 or not predictions.size:
        raise ValueError("Quality metrics require matching nonempty vectors")
    if not np.isfinite(predictions).all() or not np.isfinite(targets).all():
        raise ValueError("Quality metrics require finite scores")
    return predictions, targets


def _ranks(values):
    """Average ranks, so ties share the mean of the ranks they cover."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def _pearson(a, b):
    if len(a) < MIN_SAMPLES or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    value = float(np.corrcoef(a, b)[0, 1])
    return value if np.isfinite(value) else None


def kendall_tau_b(predictions, targets):
    """Kendall tau-b: rank correlation with the usual tie correction.

    tau-b divides the tie-corrected concordance by the geometric mean of the two
    tie corrections, so a constant vector cannot produce a spurious value.
    """
    predictions, targets = _finite_vectors(predictions, targets)
    n = len(predictions)
    if n < MIN_SAMPLES or np.ptp(predictions) == 0 or np.ptp(targets) == 0:
        return None
    concordant = discordant = ties_pred = ties_target = 0
    for i in range(n - 1):
        dp = predictions[i + 1:] - predictions[i]
        dt = targets[i + 1:] - targets[i]
        product = dp * dt
        concordant += int(np.sum(product > 0))
        discordant += int(np.sum(product < 0))
        ties_pred += int(np.sum((dp == 0) & (dt != 0)))
        ties_target += int(np.sum((dp != 0) & (dt == 0)))
    n0 = n * (n - 1) / 2
    denominator = np.sqrt((n0 - ties_pred) * (n0 - ties_target))
    if denominator == 0:
        return None
    return float((concordant - discordant) / denominator)


CURVE_LOGISTIC_4 = "logistic_4params"
CURVE_LOGISTIC_5 = "logistic_5params"
CURVES = (CURVE_LOGISTIC_4, CURVE_LOGISTIC_5)

# The two mapping curves are transcribed from pyiqa
# (``pyiqa/metrics/correlation_coefficient.py``, ``fit_curve``) so a number
# produced here is directly comparable with pyiqa's ``fit_scale`` output. They
# are *not* interchangeable: the 4-parameter form is the monotone VQEG logistic,
# while the 5-parameter form adds a linear term and a free asymptote
# (``b1 * (0.5 - 1/(1 + exp(b2*(x - b3)))) + b4 * x + b5``, from DBCNN). Naming a
# generic "logistic" would hide that difference.
def logistic4(x, beta):
    b1, b2, b3, b4 = beta
    return (b1 - b2) / (1 + np.exp(-(x - b3) / b4)) + b2


def logistic5(x, beta):
    b1, b2, b3, b4, b5 = beta
    return b1 * (0.5 - 1.0 / (1 + np.exp(b2 * (x - b3)))) + b4 * x + b5


def _mapping(curve):
    if curve == CURVE_LOGISTIC_4:
        return logistic4
    if curve == CURVE_LOGISTIC_5:
        return logistic5
    raise ValueError(f"Unknown curve {curve!r}; expected one of {CURVES}")


def fit_nonlinear(predictions, targets, *, curve=CURVE_LOGISTIC_4):
    """Fit a MOS-mapping curve and return (correlation, parameters, status).

    ``curve`` selects one of the two pyiqa curves (see ``logistic4`` /
    ``logistic5``). The requested curve is the only one fitted: silently
    switching curves depending on which fits better would make the reported
    number uninterpretable, and the two protocols are not comparable.

    If the fit does not converge the result is ``(None, None, fit_failed)`` —
    never a silent fallback to the linear correlation, because the two mean
    different things and ``plcc`` is reported separately.
    """
    import warnings
    from scipy.optimize import OptimizeWarning, curve_fit
    predictions, targets = _finite_vectors(predictions, targets)
    mapping = _mapping(curve)
    if len(predictions) < MIN_SAMPLES:
        return None, None, STATUS_TOO_FEW
    if np.ptp(predictions) == 0 or np.ptp(targets) == 0:
        return None, None, STATUS_CONSTANT
    if curve == CURVE_LOGISTIC_4:
        lo, hi = float(np.min(targets)), float(np.max(targets))
        spread = float(np.std(predictions))
        if hi == lo or spread == 0:
            return None, None, STATUS_CONSTANT
        # pyiqa's own initialisation. ``spread / 4`` keeps the sigmoid's width
        # on the scale of the score distribution instead of allowing a
        # near-step at the first iterate.
        initial = [hi, lo, float(np.mean(predictions)), spread / 4.0]
    else:
        initial = [10.0, 0.0, float(np.mean(targets)), 0.1, 0.1]
    # curve_fit expands the parameter vector positionally, so it needs the
    # separate-argument form rather than the tuple form used elsewhere.
    def model(x, *beta):
        return mapping(x, beta)
    try:
        # ``pcov`` is never used; the fit is judged by the correlation of its own
        # output, so an unestimable covariance is not a failure and must not
        # print a warning on every evaluation.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            beta, _ = curve_fit(model, predictions, targets, p0=initial, maxfev=20000)
    except Exception:
        return None, None, STATUS_FIT_FAILED
    mapped = mapping(predictions, beta)
    if not np.isfinite(mapped).all():
        return None, None, STATUS_FIT_FAILED
    # A map that collapses to a constant has no correlation of its own; that is
    # a failed fit, not a perfect one.
    if np.ptp(mapped) == 0:
        return None, None, STATUS_FIT_FAILED
    value = _pearson(mapped, targets)
    if value is None:
        return None, None, STATUS_FIT_FAILED
    return value, [float(b) for b in beta], STATUS_OK


def quality_metrics(predictions, targets, *, nonlinear=False, curve=CURVE_LOGISTIC_4):
    """MAE/RMSE, SRCC, KRCC, linear PLCC, and optionally a fitted PLCC.

    ``plcc`` and ``plcc_nonlinear`` are deliberately separate keys. The fitted
    value is opt-in because it has more freedom to fit a small sample and is not
    comparable to the linear value. ``curve`` is recorded verbatim in the result
    so a reader can tell which mapping protocol produced the number.
    """
    predictions, targets = _finite_vectors(predictions, targets)
    n = len(targets)
    errors = predictions - targets
    result = {
        "mos_mae": float(np.abs(errors).mean()),
        "mos_rmse": float(np.sqrt(np.mean(errors ** 2))),
        "samples": n,
    }
    if n < MIN_SAMPLES:
        result.update(plcc=None, srcc=None, krcc=None, status=STATUS_TOO_FEW,
                      nonlinear_protocol="not_applicable_too_few_samples")
    elif np.ptp(predictions) == 0 or np.ptp(targets) == 0:
        # Either side being constant makes every correlation undefined;
        # MAE/RMSE still hold. Reported as one status because the remedy differs
        # per case and the values themselves make it obvious which side it was.
        result.update(plcc=None, srcc=None, krcc=None, status=STATUS_CONSTANT,
                      nonlinear_protocol="not_applicable_constant_input")
    else:
        result.update(plcc=_pearson(predictions, targets),
                      srcc=_pearson(_ranks(predictions), _ranks(targets)),
                      krcc=kendall_tau_b(predictions, targets),
                      status=STATUS_OK,
                      nonlinear_protocol=f"{curve}_fitted_on_predictions_pyiqa_style")
    if nonlinear:
        value, beta, status = fit_nonlinear(predictions, targets, curve=curve)
        result["plcc_nonlinear"] = value
        result["plcc_nonlinear_beta"] = beta
        result["plcc_nonlinear_status"] = status
        result["plcc_nonlinear_curve"] = curve
    return result
