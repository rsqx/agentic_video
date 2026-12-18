"""Frame-wise IQA with optional full-reference comparison.

Two evaluation modes, distinguished only by whether a reference exists:

* reference present  -- strict alignment and all six metrics, as before;
* reference absent   -- no-reference metrics only; full-reference metrics are
  reported as ``not_applicable`` rather than as zero, and the output frames are
  never reused as a stand-in reference.

``metric_status`` makes the difference between "could not be computed" and
"computed and perfect" explicit. Perfect reconstruction PSNR is mathematically
+inf, so it is encoded as ``None`` plus a ``perfect`` status; a metric that was
skipped because no reference exists is ``None`` plus ``not_applicable``. The two
must never be conflated, and neither may be silently reported as 0.
"""
import math
import cv2
import numpy as np
from baseline.iqa import IQAMetrics, OPTIONAL_METRICS, metric_spec
from baseline.video_io import validate_frames

METRICS = ("psnr", "ssim", "lpips", "maniqa", "clipiqa", "musiq")
FULL_REFERENCE = {"psnr", "ssim", "lpips"}
NO_REFERENCE = tuple(m for m in METRICS if m not in FULL_REFERENCE)

# Explicit metric states. ``ok`` is the only one carrying a usable value.
STATUS_OK = "ok"
STATUS_NOT_APPLICABLE = "not_applicable"
STATUS_PERFECT = "perfect"


def metrics_for(reference_present, extra=()):
    """Metric names that can be computed in this mode.

    ``extra`` names optional metrics (see ``baseline.iqa.OPTIONAL_METRICS``).

    An unknown name always raises: that is a naming error in the caller, not a
    property of the data. A known metric whose checkpoint is missing raises
    ``MissingWeightsError`` only when it would actually be scored; a
    full-reference extra in a no-reference run cannot be scored whatever the
    checkpoint situation, so it degrades to ``not_applicable`` like the built-in
    full-reference metrics instead of failing the whole run. Without that split a
    mixed manifest — some rows with a reference, some without — could not be
    evaluated at all.
    """
    usable = []
    for name in extra:
        spec = OPTIONAL_METRICS.get(name)
        if spec is None:
            metric_spec(name)  # raises ValueError naming the accepted variants
        if not reference_present and spec["kind"] == "full_reference":
            continue
        metric_spec(name)  # raises MissingWeightsError
        usable.append(name)
    names = list(METRICS) + usable
    if not reference_present:
        return tuple(n for n in names if n not in FULL_REFERENCE)
    return tuple(names)


def _row_means(rows, metrics):
    """Per-metric mean over frames, plus the denominator actually used.

    Every metric in ``metrics`` keeps a key. A metric that was not computed
    (no reference) is present with value ``None`` and denominator 0, so callers
    can tell "absent from this run" from "absent from the schema".
    """
    means, denominators = {}, {}
    for metric in metrics:
        values = [row[metric] if row.get("metric_status", {}).get(metric) == STATUS_OK else None
                  for row in rows]
        valid = [value for value in values if value is not None]
        means[metric] = float(np.mean(valid)) if valid else None
        denominators[metric] = len(valid)
    return means, denominators


def evaluate_frames(frames, reference=None, *, device="cpu", scorer=None,
                    alignment="strict", sample_stride=1, extra_metrics=()):
    validate_frames(frames)
    reference_present = reference is not None
    if reference_present:
        validate_frames(reference, expected_count=len(frames))
    if alignment not in ("strict", "resize_output_to_gt"):
        raise ValueError("Unknown alignment policy")
    if not isinstance(sample_stride, int) or sample_stride < 1:
        raise ValueError("sample_stride must be a positive integer")
    if reference_present and alignment == "strict" and frames[0].shape != reference[0].shape:
        raise ValueError("Output/GT resolution mismatch; choose resize_output_to_gt explicitly")
    scorer = scorer or IQAMetrics(device)
    metrics = metrics_for(reference_present, extra_metrics)
    # Full-reference means both a built-in FR metric and an optional FR metric.
    full_reference = FULL_REFERENCE | {n for n in metrics
                                       if OPTIONAL_METRICS.get(n, {}).get("kind") == "full_reference"}
    rows = []
    for index in range(0, len(frames), sample_stride):
        frame = frames[index]
        gt = reference[index] if reference_present else None
        aligned = frame
        if reference_present and frame.shape != gt.shape:
            aligned = cv2.resize(frame, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
        row = {"frame": index, "metric_status": {}}
        for metric in metrics:
            if metric in full_reference and not reference_present:
                # Not a zero and not the input standing in for a reference.
                row[metric] = None
                row["metric_status"][metric] = STATUS_NOT_APPLICABLE
                continue
            value = float(scorer.score(metric, aligned, gt) if metric in full_reference
                          else scorer.score(metric, frame))
            if metric == "psnr" and value == math.inf:
                row[metric] = None
                row["metric_status"][metric] = STATUS_PERFECT
                row["psnr_perfect"] = True
            elif not math.isfinite(value):
                raise ValueError(f"Non-finite {metric} at frame {index}")
            else:
                row[metric] = value
                row["metric_status"][metric] = STATUS_OK
        # Unrequested metrics still get a key so the schema is stable for every
        # row, whichever mode produced it.
        for metric in METRICS + tuple(extra_metrics):
            if metric not in row:
                row[metric] = None
                row["metric_status"][metric] = STATUS_NOT_APPLICABLE
        rows.append(row)
    means, denominators = _row_means(rows, METRICS + tuple(extra_metrics))
    return {"metrics": means,
            "per_frame": rows, "frame_count": len(frames),
            "sample_stride": sample_stride, "alignment": alignment, "color_space": "RGB",
            "nr_resolution": "native_output", "aggregation": "arithmetic_mean_per_frame",
            "reference": "present" if reference_present else "absent",
            "metrics_computed": list(metrics),
            "not_applicable": sorted({m for m in METRICS + tuple(extra_metrics)
                                      if m not in metrics}),
            "metric_denominators": denominators,
            "psnr_infinite": any(row.get("psnr_perfect", False) for row in rows),
            "directions": {m: ("lower" if m == "lpips"
                               else OPTIONAL_METRICS.get(m, {}).get("direction", "higher"))
                           for m in METRICS + tuple(extra_metrics)}}
