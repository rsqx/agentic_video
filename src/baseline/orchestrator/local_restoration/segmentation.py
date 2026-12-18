"""Confirm degradation boundaries from observations within each shot."""
import cv2
import numpy as np


def screen_clip(frames):
    """Cheap exposure and high-frequency measurements for selecting observations."""
    signals = []
    for frame in frames:
        step = max(1, min(frame.shape[:2]) // 96)
        sample = cv2.cvtColor(np.ascontiguousarray(frame[::step, ::step]), cv2.COLOR_BGR2GRAY)
        residual = np.abs(sample.astype(np.float32) - cv2.medianBlur(sample, 3))
        signals.append((float(np.median(sample)) / 255, float(np.mean(residual)) / 255))
    return np.median(signals, axis=0).tolist()


def _change_reason(reference, current, level_rank, severity_delta):
    if reference.keys() != current.keys():
        return "task_set_changed"
    if any(abs(level_rank[current[task]] - level_rank[reference[task]]) >= severity_delta
           for task in current):
        return "severity_changed"
    return None


def _refine_boundary(coarse, lower, upper, radius, classify):
    """Search a bounded neighbourhood for adjacent old/new observations."""
    left, right = max(lower, coarse - radius), min(upper, coarse + radius)
    probe_frames = min(2, radius)
    # Probe the coarse boundary first, then bisect towards the observed change.
    position = coarse
    for _ in range(4):
        before = classify(max(lower - radius, position - probe_frames), position)
        after = classify(position, min(upper + radius, position + probe_frames))
        if (before, after) == ("old", "new"):
            return position
        if before == after == "old":
            left = position + 1
        elif before == after == "new":
            right = position - 1
        else:
            break
        if left > right:
            break
        position = (left + right) // 2
    return coarse


def plan_segments(shots, observe, levels, *, observation_frames, confirmation_windows,
                  min_segment_frames, severity_delta, release_delta=None, screen=None,
                  screening_threshold=None, screening_stride=4, refinement_frames=0):
    """Return segments and the observations supporting their internal boundaries.

    A segment's first observation stays its reference so gradual changes can
    accumulate. A new state must differ from that reference and persist across
    compatible observations. Confirmation places the boundary at the start
    of the first qualifying observation.
    """
    level_rank = {level: rank for rank, level in enumerate(levels)}
    release_delta = severity_delta - 1 if release_delta is None else release_delta
    observations, refinements, segments, boundaries = [], [], [], []
    for shot, (shot_start, shot_end) in enumerate(shots):
        segment_start = shot_start
        reference, candidate = None, None
        candidate_reason, confirmations = None, 0
        for index, start in enumerate(range(shot_start, shot_end, observation_frames)):
            end = min(start + observation_frames, shot_end)
            current = {"shot": shot, "start": start, "end": end}
            if screen is not None:
                signals = screen(start, end)
                current["screen_signals"] = signals
                if reference is not None and candidate is None and index % screening_stride:
                    difference = max(abs(a - b) for a, b in zip(
                        signals, reference["screen_signals"], strict=True))
                    current["screen_difference"] = difference
                    if difference < screening_threshold:
                        current["screened_out"] = True
                        observations.append(current)
                        continue
            current["task_severities"] = observe(start, end)
            observations.append(current)
            if reference is None:
                reference = current
                continue

            severities = current["task_severities"]
            reason = _change_reason(reference["task_severities"], severities,
                                    level_rank, severity_delta)
            if (candidate is not None
                    and _change_reason(reference["task_severities"], severities,
                                       level_rank, release_delta + 1) is not None
                    and _change_reason(candidate["task_severities"], severities,
                                       level_rank, severity_delta) is None):
                confirmations += 1
            else:
                candidate = None
                if (reason is None
                        or min(start - segment_start, shot_end - start) < min_segment_frames):
                    continue
                candidate, candidate_reason, confirmations = current, reason, 1

            if confirmations >= confirmation_windows:
                coarse = boundary = candidate["start"]
                if refinement_frames:
                    def classify(probe_start, probe_end):
                        state = observe(probe_start, probe_end)
                        matches_old = _change_reason(reference["task_severities"], state,
                                                     level_rank, severity_delta) is None
                        matches_new = _change_reason(candidate["task_severities"], state,
                                                     level_rank, severity_delta) is None
                        side = None
                        if matches_old != matches_new:
                            side = "old" if matches_old else "new"
                        refinements.append({"shot": shot, "boundary": coarse,
                                            "start": probe_start, "end": probe_end,
                                            "task_severities": state, "matched": side})
                        return side

                    boundary = _refine_boundary(
                        coarse, segment_start + min_segment_frames,
                        min(shot_end - min_segment_frames, candidate["end"] - 1),
                        refinement_frames,
                        lambda start, stop: classify(max(segment_start, start), min(shot_end, stop)))
                segments.append({"shot": shot, "start": segment_start, "end": boundary})
                boundaries.append({"shot": shot, "frame": boundary,
                                   "coarse_frame": coarse,
                                   "reason": candidate_reason,
                                   "reference_start": reference["start"],
                                   "confirmation_windows": confirmations,
                                   "confirmation_end": end})
                segment_start, reference, candidate = boundary, candidate, None

        segments.append({"shot": shot, "start": segment_start, "end": shot_end})
    return {"segments": segments, "boundaries": boundaries, "observations": observations,
            "refinement_observations": refinements}
