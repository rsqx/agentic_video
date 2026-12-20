"""Paired four-frame probes for temporal window boundaries."""
from functools import lru_cache

import cv2
import numpy as np


def _feature(frame):
    small = cv2.resize(frame, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    horizontal = np.diff(small, axis=1, prepend=small[:, :1])
    vertical = np.diff(small, axis=0, prepend=small[:1, :])
    return np.concatenate((small, np.abs(horizontal), np.abs(vertical)), axis=2)


def seam_score(frames, boundary, shot_start, shot_end):
    """Score an anomaly using two frames on either side of a temporal seam."""
    if not shot_start + 2 <= boundary <= shot_end - 2:
        return None
    before_previous, before, after, after_next = (
        _feature(frames[index]) for index in (boundary - 2, boundary - 1,
                                               boundary, boundary + 1))
    left_change = before - before_previous
    seam_change = after - before
    right_change = after_next - after
    expected = (left_change + right_change) * 0.5
    return float(np.mean(np.abs(seam_change - expected)))


def introduced_seam(input_frames, output_frames, boundary, shot_start, shot_end,
                    *, threshold):
    input_score = seam_score(input_frames, boundary, shot_start, shot_end)
    output_score = seam_score(output_frames, boundary, shot_start, shot_end)
    if input_score is None or output_score is None:
        return {"status": "insufficient_context", "input_score": input_score,
                "output_score": output_score, "introduced": False}
    increase = output_score - input_score
    return {"status": "checked", "input_score": input_score,
            "output_score": output_score, "increase": increase,
            "threshold": threshold, "introduced": increase > threshold}


def _flow(left, right):
    return cv2.calcOpticalFlowFarneback(left, right, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def input_alignment(left, right, grid):
    """Return the input-derived warp and forward/backward consistency mask."""
    forward, backward = _flow(left, right), _flow(right, left)
    mapping = grid + forward
    consistent = np.linalg.norm(
        forward + cv2.remap(backward, mapping, None, cv2.INTER_LINEAR), axis=-1) <= 1.5
    valid = (consistent & (mapping[..., 0] >= 0) & (mapping[..., 0] <= left.shape[1] - 1)
             & (mapping[..., 1] >= 0) & (mapping[..., 1] <= left.shape[0] - 1))
    return mapping, valid, forward


def _visual_band(frames, boundary):
    features, grays = [], []
    for index in range(boundary - 2, boundary + 2):
        image = cv2.resize(frames[index], (64, 48), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        values = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2YCrCb)
        luma = values[..., 0]
        edge = (np.abs(cv2.Sobel(luma, cv2.CV_32F, 1, 0))
                + np.abs(cv2.Sobel(luma, cv2.CV_32F, 0, 1))) / 8
        features.append(np.concatenate((values, edge[..., None]), axis=-1))
        grays.append(cv2.equalizeHist(gray))
    return features, grays


def _pair_values(left, right, mapping, valid, flow):
    difference = cv2.remap(right, mapping, None, cv2.INTER_LINEAR)[valid] - left[valid]
    displacement = np.clip(flow[valid] / 48, -1, 1)
    return (float(difference[:, 0].mean()),
            float(np.abs(difference[:, 1:3]).mean()),
            float(np.abs(difference[:, 3]).mean()),
            float(np.linalg.norm(displacement, axis=-1).mean()),
            *displacement.mean(axis=0))


def _components(pairs):
    before, across, after = np.asarray(pairs)
    values = np.abs(across - (before + after) / 2)
    motion = max(values[3], np.linalg.norm(values[4:]))
    return {"luminance": float(values[0]), "chroma": float(values[1]),
            "texture": float(values[2]), "motion": float(min(motion, 1))}


class SeamProbe:
    """Score the input and each candidate on matching, input-derived supports."""

    def __init__(self, frames, *, threshold, motion_compensation=False, min_alignment_fraction=0.6):
        self.frames = frames
        self.threshold = threshold
        self.motion_compensation = motion_compensation
        self.min_alignment_fraction = min_alignment_fraction
        self._alignment = lru_cache(maxsize=16)(self._input_alignment)

    def _input_alignment(self, boundary):
        features, grays = _visual_band(self.frames, boundary)
        y, x = np.indices(grays[0].shape, dtype=np.float32)
        grid = np.stack((x, y), axis=-1)
        mappings, pairs, fractions = [], [], []
        for index, (left, right) in enumerate(zip(grays, grays[1:])):
            mapping, valid, forward = input_alignment(left, right, grid)
            fraction = float(valid.mean())
            if fraction < self.min_alignment_fraction:
                return None, None, fraction
            fractions.append(fraction)
            mappings.append((mapping, valid))
            pairs.append(_pair_values(features[index], features[index + 1], mapping, valid, forward))
        return mappings, _components(pairs), min(fractions)

    def __call__(self, output, boundary, shot_start, shot_end):
        if not self.motion_compensation or not shot_start + 2 <= boundary <= shot_end - 2:
            return introduced_seam(self.frames, output, boundary, shot_start, shot_end,
                                   threshold=self.threshold)

        try:
            mappings, input_components, fraction = self._alignment(boundary)
        except cv2.error:
            mappings, fraction = None, None
        if mappings is None:
            evidence = introduced_seam(self.frames, output, boundary, shot_start, shot_end,
                                       threshold=self.threshold)
            return {**evidence, "method": "rgb_edges", "alignment_fraction": fraction,
                    "alignment_status": "low_coverage" if fraction is not None else "flow_error"}

        features, grays = _visual_band(output, boundary)
        try:
            pairs = [_pair_values(features[index], features[index + 1], mapping, valid,
                                  _flow(grays[index], grays[index + 1]))
                     for index, (mapping, valid) in enumerate(mappings)]
        except cv2.error:
            return {"status": "alignment_error", "method": "motion_compensated",
                    "input_score": None, "output_score": None, "introduced": False}
        output_components = _components(pairs)
        input_score = sum(input_components.values()) / len(input_components)
        output_score = sum(output_components.values()) / len(output_components)
        increase = output_score - input_score
        return {"status": "checked", "input_score": input_score, "output_score": output_score,
                "increase": increase, "threshold": self.threshold,
                "introduced": increase > self.threshold, "method": "motion_compensated",
                "alignment_fraction": fraction, "alignment_status": "passed",
                "input_components": input_components, "output_components": output_components}
