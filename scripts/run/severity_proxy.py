"""Pixel-statistics severity diagnosis for the R0-R3 planning-rung comparison.

The rung comparison needs a diagnosis that (a) responds to the same cue the
severity dataset was built from, and (b) costs nothing, so a difference between
rungs cannot be attributed to model noise. This module provides that: it maps a
window's frames to ``dark``/``noise`` levels on the production four-level
vocabulary (``none``, ``low``, ``medium``, ``high``) from luminance and
high-frequency energy.

Both statistics are read *relative to the clean frames of the same window*. The
dataset's degradation is a deformation of the clean content, not an intrinsic
property of the degraded frames, so an absolute luminance or an absolute
residual cannot rank severity: a clean bright shot sits at luma 121 while a
different clean shot sits at 72, and the same absolute value means opposite
things on the two.

Calibration is deliberately separate from the classifier: :func:`calibrate`
takes the labelled val split and returns the cut points, which a caller writes
into protocol.json before running anything. Thresholds chosen on val and frozen
there are what makes the test-split numbers a measurement rather than a fit.

What this is not: a stand-in for the Qwen Identifier. It has no semantic
understanding and cannot report the other six categories. It is an instrument
for one question -- "given frames whose dark/noise severity moved, did the
planner notice in time to change the order".
"""
import math

import cv2
import numpy as np

#: The production scale. Index 0 is a real diagnosis: an undeformed window must
#: be reportable as absent, or the loop routes a task that has nothing to fix.
LEVELS = ("none", "low", "medium", "high")

#: Tasks the proxy can diagnose. ``dark`` maps to brightening and ``noise`` to
#: denoising in the loop's own table, which is what the severity dataset varies.
TASKS = ("dark", "noise")

#: A 3x3 box blur as a high-pass filter leaves ``8/9`` of a white-noise
#: variance, so a variance measured on ``gray - blur(gray)`` is scaled back to
#: the sigma of the noise that produced it. Written out because the factor comes
#: from the kernel coefficients and is otherwise a magic number.
_BOX_BLUR_VARIANCE_FACTOR = 8.0 / 9.0


def frame_stats(frames):
    """Per-frame (mean luminance, high-pass variance) on the luma channel.

    The residual is the variance of ``gray - box_blur(gray)`` rather than a
    median deviation. The median version saturates on 8-bit data -- every
    ``medium`` and ``high`` window returned exactly the same integer value,
    because an absolute deviation under a few grey levels is mostly rounding --
    so it cannot rank the top two levels. A variance keeps the continuous part
    of the distribution, and seeded Gaussian noise adds to it in proportion to
    its sigma squared, which is what makes the levels separable.
    """
    if not frames:
        raise ValueError("frame_stats needs at least one frame")
    luma, highpass = [], []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        luma.append(float(np.mean(gray)))
        highpass.append(float(np.var(gray - cv2.blur(gray, (3, 3)))))
    return luma, highpass


def reference_stats(reference_frames):
    """The clean frame's statistics, the baseline severity is read against.

    Severity in this dataset is a *relative* deformation: ``dark`` scales the
    clean frame's values and ``noise`` adds to its high-frequency energy.
    Measuring against the window's own clean reference removes the dependence on
    the source: a ratio of 2.5 is ``medium`` dark whether the clean shot was
    bright or dim.
    """
    if not reference_frames:
        raise ValueError("reference_stats needs the clean frames of the same window")
    luma, highpass = frame_stats(reference_frames)
    return {"luma": float(np.median(luma)), "highpass": float(np.median(highpass))}


def relative_scores(frames, reference):
    """``dark`` and ``noise`` severity against the clean reference.

    dark  = reference_luma / window_luma        -- 1.0 is untouched, larger is darker
    noise = sqrt(9/8 * excess high-pass energy) -- an additive sigma, 0 is untouched

    ``noise`` needs the dark gain removed. Darkening scales the *content's*
    high-frequency energy by ``gain**2`` but leaves added noise alone, so the
    difference ``window - reference * gain**2`` is the noise contribution. Without
    that correction a badly darkened window would be read as heavily noisy.

    Both scores rise with severity, so one comparison direction serves both.
    """
    luma, highpass = frame_stats(frames)
    window_luma = float(np.median(luma))
    window_highpass = float(np.median(highpass))
    if reference["luma"] <= 0:
        raise ValueError("reference luminance must be positive")
    gain = window_luma / reference["luma"]
    excess = window_highpass - reference["highpass"] * gain ** 2
    return {"dark": reference["luma"] / max(window_luma, 1e-6),
            "noise": math.sqrt(max(excess, 0.0) / _BOX_BLUR_VARIANCE_FACTOR),
            "window_luma": window_luma, "window_highpass": window_highpass,
            "gain": gain}


def _midpoint_cuts(scores, labels):  # noqa: C901 - kept linear for readability
    """Cut points halfway between the *observed* centres of adjacent levels.

    A least-squares fit was the first attempt and it extrapolated badly: with
    labels only on ``low``/``medium``/``high``, the fitted ``none``/``low``
    boundary can land between two observed levels, so a perfectly clean frame
    is labelled ``low``. Level centres from grouped medians do not move that
    way -- every cut is a fact about the frames it separates.

    The ``none``/``low`` cut needs ``none`` frames, which the severity dataset
    does not render. Callers supply them from the case's own clean GT windows --
    the same instrument pointed at the undeformed reference -- so all three
    boundaries are facts about frames rather than an extrapolation. When no
    ``none`` frames exist the cut is placed one level-width below the lowest
    observed centre and the result says so.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if scores.size < 2 or np.ptp(scores) == 0:
        raise ValueError("calibration needs at least two distinct statistic values")
    present = sorted({int(label) for label in labels.tolist()})
    if len(present) < 2:
        raise ValueError(f"calibration needs at least two distinct levels, got {present}")
    centres = {int(label): float(np.median(scores[labels == label])) for label in present}
    if any(centres[a] >= centres[b] for a, b in zip(present, present[1:])):
        raise ValueError("severity must rise with the statistic; "
                         "the statistic or its direction is wrong")
    cuts = []
    if 0 not in centres:
        # No clean sample: open the bottom one level-width below the lowest
        # centre, and say so in the returned record.
        lowest = present[0]
        cuts.append(centres[lowest] - (centres[present[1]] - centres[lowest]))
        # Boundaries above `lowest` are the usual adjacent-level midpoints; the
        # artificial bottom cut is already appended.
        for a, b in zip(present, present[1:]):
            cuts.append((centres[a] + centres[b]) / 2.0)
    else:
        for a, b in zip(present, present[1:]):
            cuts.append((centres[a] + centres[b]) / 2.0)
    return {"centres": {LEVELS[label]: centres[label] for label in present},
            "cuts": [float(cut) for cut in cuts],
            "none_cut_extrapolated": 0 not in centres}


def _level_from_cuts(score, cuts):
    """Map a severity score to a level, counting the boundaries it passes.

    ``cuts`` are ascending in the same severity space. A score below the first
    cut is ``none``; this is the whole point of having a cut there, since a
    classifier that starts at ``low`` can never report an absent degradation
    and would put an inert task on every agenda.
    """
    if not cuts:
        raise ValueError("cuts must not be empty")
    index = 0
    for cut in cuts:
        if score >= cut:
            index += 1
    return index


def calibrate(frames_by_level):
    """Fit both classifers on labelled frames.

    ``frames_by_level`` maps ``{"dark": {level: [frames...]}, ...}`` where each
    list holds the frames of windows whose label is that level. The val split
    supplies it; the returned mapping is frozen into protocol.json.
    """
    calibration = {}
    for task in TASKS:
        buckets = frames_by_level.get(task) or {}
        scores, labels = [], []
        for level, samples in buckets.items():
            # Each sample is ``(frames, reference_stats)``: the severity is a
            # deformation of the clean reference, so the reference travels with
            # the frames rather than being guessed from the window itself.
            if level not in LEVELS:
                raise ValueError(f"unknown level {level!r} for {task!r}")
            index = LEVELS.index(level)
            for frames, reference in samples:
                scores.append(relative_scores(frames, reference)[task])
                labels.append(index)
        if not scores:
            raise ValueError(f"no labelled frames for {task!r}; cannot calibrate")
        fit = _midpoint_cuts(scores, labels)
        calibration[task] = {**fit, "samples": len(scores),
                             "levels_seen": sorted({LEVELS[label] for label in labels}),
                             "statistic": "reference_luma / window_luma" if task == "dark"
                                          else "sqrt(9/8 * (window - reference*gain^2) "
                                               "high-pass variance)"}
    return calibration


def fit_error(frames_by_level, calibration):
    """Fraction of val windows the frozen calibration labels incorrectly."""
    wrong, total = 0, 0
    for task in TASKS:
        spec = calibration[task]
        for level, samples in (frames_by_level.get(task) or {}).items():
            if level not in LEVELS:
                raise ValueError(f"unknown level {level!r} for {task!r}")
            for frames, reference in samples:
                guess = LEVELS[_level_from_cuts(
                    relative_scores(frames, reference)[task], spec["cuts"])]
                total += 1
                wrong += guess != level
    return {"errors": wrong, "total": total,
            "accuracy": (total - wrong) / total if total else None}


class SeverityProxyIdentifier:
    """An Identifier-shaped classifier driven by frozen cut points.

    Deliberately duck-typed rather than inheriting from the real Identifier:
    the loop only calls ``evaluate(frames, sample_stride=..., fps=...)`` and
    reads the returned ``[(degradation, level), ...]``. Keeping it independent
    means a change to the Qwen class cannot silently alter what the proxy
    measures.
    """

    def __init__(self, calibration, *, degradations=TASKS, reference=None):
        for task in degradations:
            if task not in calibration:
                raise ValueError(f"calibration has no cut points for {task!r}")
        self.calibration = calibration
        self.degradations = list(degradations)
        self.levels = list(LEVELS)
        self.last_stats = None
        # Per-window clean baseline, set by the loop that owns the geometry.
        # The loop assigns the *frames*; the statistics are derived here once per
        # window (in ``evaluate``) rather than in the setter, because the loop
        # never calls a setter and a property that recomputed on every access
        # would scan the reference clip again for each of the two tasks.
        self.reference = reference
        self._reference_frames = reference
        self._reference_stats = reference_stats(reference) if reference else None

    def _reference_for(self):
        """Statistics for the current clean window, recomputed when it changes."""
        frames = self.reference
        if frames is None:
            raise ValueError(
                "SeverityProxyIdentifier needs a clean reference for the window; "
                "set `reference` before evaluating")
        if frames is not self._reference_frames:
            # Identity, not equality: the loop hands each window a fresh slice,
            # and comparing frame arrays element-wise would cost a full clip
            # scan per window for no benefit.
            self._reference_frames = frames
            self._reference_stats = reference_stats(frames)
        return self._reference_stats

    def evaluate(self, frames, sample_stride=8, *, fps=None):
        """Diagnose the window against a clean reference of the same content.

        Severity here is *relative* (see :func:`relative_scores`), so a window
        cannot be diagnosed from itself alone: the reference arrives through
        ``self.reference``, which the caller sets per window. A run that has no
        clean reference is a run this proxy cannot serve, and it says so rather
        than inventing a baseline from the degraded frames.

        A window's diagnosis uses the whole window, not a strided sample: the
        severity dataset switches at a fixed midpoint, and subsampling that
        point can straddle it. Cost is one 3x3 box blur per frame, so there is
        no budget argument for skipping frames.
        """
        if not frames:
            raise ValueError("SeverityProxyIdentifier needs frames")
        scores = relative_scores(frames, self._reference_for())
        self.last_stats = dict(scores)
        diagnosis = []
        for task in self.degradations:
            spec = self.calibration[task]
            level = LEVELS[_level_from_cuts(scores[task], spec["cuts"])]
            diagnosis.append((task, level))
        return [diagnosis]


def proxy_toolbox(*, brighten="exposure", denoise="bilateral"):
    """The pair of frame-preserving tools the rung comparison executes.

    Both are deterministic and CPU-only, so an output difference between rungs
    is attributable to order and nothing else. Their parameters are fixed in
    one place rather than per group.
    """
    tools = {}
    if brighten == "exposure":
        tools["brightening"] = [ExposureGain()]
    if denoise == "bilateral":
        tools["denoising"] = [BilateralDenoise()]
    return tools


class ExposureGain:
    """Scale frames toward a mid grey target, capped so a dark clip never clips."""

    tool_name = "rung_exposure_gain"

    def __init__(self, target=112.0, maximum=2.4):
        self.target = float(target)
        self.maximum = float(maximum)

    def run(self, frames):
        luma, _ = frame_stats(frames)
        gain = float(np.clip(self.target / max(1.0, float(np.median(luma))), 1.0, self.maximum))
        return [np.clip(np.rint(frame.astype(np.float32) * gain), 0, 255).astype(np.uint8)
                for frame in frames]


class BilateralDenoise:
    """Edge-preserving blur: removes seeded Gaussian noise without flattening detail."""

    tool_name = "rung_bilateral"

    def __init__(self, diameter=5, sigma_color=34.0, sigma_space=2.0):
        self.diameter = int(diameter)
        self.sigma_color = float(sigma_color)
        self.sigma_space = float(sigma_space)

    def run(self, frames):
        return [cv2.bilateralFilter(frame, self.diameter, self.sigma_color, self.sigma_space)
                for frame in frames]