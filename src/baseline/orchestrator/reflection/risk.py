"""Paired, no-reference measurements. Scores are diagnostics, never GT labels."""
from collections import Counter

import cv2
import numpy as np

from ..local_restoration.seams import input_alignment


def _features(frames):
    images = [cv2.resize(frame, (96, 64), interpolation=cv2.INTER_AREA) for frame in frames]
    gray = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images]
    # One exposure scale per clip preserves within-clip brightness fluctuations.
    scale = max(16., float(np.median([image.mean() for image in gray])))
    luma = [image.astype(np.float32) / scale for image in gray]
    edges = [cv2.magnitude(cv2.Sobel(image, cv2.CV_32F, 1, 0),
                           cv2.Sobel(image, cv2.CV_32F, 0, 1)) / 8 for image in luma]
    chroma = [cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2YCrCb)[..., 1:]
              for image in images]
    return gray, luma, edges, chroma


def _warp(image, mapping):
    return cv2.remap(image, mapping, None, cv2.INTER_LINEAR)


def measure(before, after):
    """Measure excess warp residual and attenuation of temporally stable edges."""
    result = dict(temporal_risk=None, temporal_p95=None, content_risk=None,
                  color_risk=None, motion_risk=None,
                  valid_pairs=0, alignment_coverage=None)
    if len(before) != len(after) or any(a.shape != b.shape for a, b in zip(before, after)):
        return dict(result, status="geometry_changed")
    if len(before) < 2:
        return dict(result, status="insufficient_context")
    gray, source, edges, colors = _features(before)
    restored_gray, output, candidate_edges, restored_colors = _features(after)
    color_changes, motion_changes, source_motion = [], [], []
    y, x = np.indices(gray[0].shape, dtype=np.float32)
    grid = np.stack((x, y), axis=-1)
    changes, losses, fractions = [], [], []
    skipped = Counter()
    for i in range(len(gray) - 1):
        left, right = gray[i:i+2]
        # Large discontinuities are ambiguous (cut, flash or a sudden exposure change).
        if cv2.absdiff(left, right).mean() > 65:
            skipped["discontinuity"] += 1
            continue
        try:
            mapping, valid, flow = input_alignment(
                cv2.equalizeHist(left), cv2.equalizeHist(right), grid)
        except cv2.error:
            skipped["flow_error"] += 1
            continue
        fractions.append(float(valid.mean()))
        if fractions[-1] < 0.6:
            skipped["low_coverage"] += 1
            continue
        source_motion.append(float(np.linalg.norm(flow[valid], axis=-1).mean() / np.hypot(*left.shape)))
        original = np.abs(source[i] - _warp(source[i+1], mapping))
        restored = np.abs(output[i] - _warp(output[i+1], mapping))
        changes.append(float(np.maximum(restored - original, 0)[valid].mean()))
        source_color = np.abs(colors[i] - _warp(colors[i+1], mapping))
        output_color = np.abs(restored_colors[i] - _warp(restored_colors[i+1], mapping))
        color_changes.append(float(np.maximum(output_color - source_color, 0)[valid].mean()))
        # Flow discrepancies need texture and reliable correspondence in both clips.
        if np.any(valid & (edges[i] > 0.05)):
            try:
                _, target_valid, target_flow = input_alignment(
                    cv2.equalizeHist(restored_gray[i]), cv2.equalizeHist(restored_gray[i+1]), grid)
                support = valid & target_valid & (edges[i] > 0.05) & (candidate_edges[i] > 0.05)
                if support.mean() >= 0.01:
                    error = np.linalg.norm(target_flow[support] - flow[support], axis=-1)
                    motion_changes.append(float(error.mean() / np.hypot(*left.shape)))
            except cv2.error:
                skipped["motion_flow_error"] += 1
        stable = valid & (original < 0.08) & (edges[i] > 0.05)
        stable &= _warp(edges[i+1], mapping) > 0.05
        if stable.any():
            loss = np.maximum(edges[i] - candidate_edges[i], 0)
            losses.append(float(loss[stable].sum() / edges[i][stable].sum()))
    result.update(valid_pairs=len(changes), total_pairs=len(gray)-1, skipped=dict(skipped),
                  alignment_coverage=float(np.mean(fractions)) if fractions else None)
    if not changes:
        return dict(result, status="no_valid_pairs")
    return dict(result, status="partial" if skipped else "measured",
                temporal_risk=float(np.mean(changes)),
                color_risk=float(np.mean(color_changes)),
                motion_pairs=len(motion_changes), source_motion=float(np.mean(source_motion)),
                motion_risk=float(np.mean(motion_changes)) if motion_changes else None,
                temporal_p95=float(np.percentile(changes, 95)),
                content_risk=float(np.mean(losses)) if losses else None)


def severity_changes(before, after, levels, task, task_for):
    """Use only categories observed throughout both sets of checks."""
    def worst(checks):
        rows = [dict(check) for check in checks]
        if not rows:
            return {}
        common = set.intersection(*(set(row) for row in rows))
        return {key: max(levels.index(row[key]) for row in rows) for key in common}

    start, end = worst(before), worst(after)
    keys = sorted(start.keys() & end.keys())
    target = [k for k in keys if task_for(k) == task]
    gain = None
    if target:
        gain = max(start[k] for k in target) - max(end[k] for k in target)
    return {"target_gain_levels": gain, "compared_categories": keys,
            "worsened": [k for k in keys if k not in target and end[k] > start[k]]}
