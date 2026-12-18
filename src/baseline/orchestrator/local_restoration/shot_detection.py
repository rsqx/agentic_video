"""Detect hard cuts from low-resolution frame changes."""
from bisect import bisect_left

import cv2
import numpy as np


def _descriptor(frame):
    image = cv2.resize(frame, (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    luma = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    structure = np.clip((luma - luma.mean()) / max(float(luma.std()), 0.04), -2, 2) / 4
    chroma = (image - luma[..., None]) / np.maximum(luma[..., None], 0.15)
    return structure, np.clip(chroma, -1, 1)


def _distance(left, right):
    structure = np.mean(np.abs(left[0] - right[0]))
    chroma = np.mean(np.abs(left[1] - right[1]))
    return float(0.8 * structure + 0.2 * chroma)


def detect_shot_boundaries(frames, *, threshold, min_shot_frames):
    """Return separated hard cuts, suppressing single-frame excursions."""
    candidates = []
    previous = _descriptor(frames[0])
    before_previous = None
    pending = None
    for index, frame in enumerate(frames[1:], 1):
        current = _descriptor(frame)
        distance = _distance(previous, current)
        if pending is not None:
            if distance >= threshold and _distance(before_previous, current) < threshold / 2:
                pending = None
                before_previous, previous = previous, current
                continue
            candidates.append(pending)
        pending = (index, distance) if distance >= threshold else None
        before_previous, previous = previous, current
    if pending is not None:
        candidates.append(pending)

    positions, scores = [0, len(frames)], {}
    for index, score in sorted(candidates, key=lambda candidate: -candidate[1]):
        slot = bisect_left(positions, index)
        if min(index - positions[slot - 1], positions[slot] - index) >= min_shot_frames:
            positions.insert(slot, index)
            scores[index] = score
    return [{"frame": index, "score": scores[index]} for index in positions[1:-1]]
