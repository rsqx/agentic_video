"""Shot-local window plan: which frames each window reads, and which it owns.

One window is one execution slot. It *reads* ``[input_start, input_end)`` --
its core plus ``halo_frames`` on each side, clipped to the shot -- and *owns*
``[core_start, core_end)``. Only the owned range is taken from the result, so
neighbouring windows can never contribute a frame twice and the stitched clip
has exactly the input's frame count.

The plan uses frame counts and supplied boundaries. Cores are contiguous,
disjoint, and cover the shot.
"""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

LOCAL_KEYS = ("type", "window_frames", "halo_frames", "planning_scope",
              "coordination", "max_tool_calls", "state_change", "adaptive_segmentation",
              "shot_detection", "reflection_policy")
# Both scopes are implemented: ``global`` plans once on the shot and passes that
# plan to every window; ``local`` lets each window diagnose and plan on its core.
IMPLEMENTED_SCOPES = ("global", "local", "state_change")
STATE_CHANGE_KEYS = ("severity_delta", "use_severity_rule", "severity_direction",
                     "router_context", "adaptive_trigger", "post_commit", "failure_feedback",
                     "max_task_commits", "paired_experience_path")
REFLECTION_POLICY_KEYS = ("post_commit", "failure_feedback", "max_task_commits")


@dataclass(frozen=True)
class Window:
    """One window's input range and the sub-range it owns.

    ``core_start``/``core_end``/``input_start``/``input_end`` are frame indices
    in the whole clip; ``shot`` names the shot the window belongs to. A window
    never crosses a shot boundary, and its halo is clipped to its shot, so the
    last frame of one shot can never be read as the context of the next.
    """

    index: int
    core_start: int
    core_end: int
    input_start: int
    input_end: int
    shot: int = 0

    @property
    def core_length(self):
        return self.core_end - self.core_start

    @property
    def core_offset(self):
        """Where the owned range begins inside the window's result."""
        return self.core_start - self.input_start


def plan_shots(frame_count, shot_boundaries=None):
    """Half-open shot ranges, from explicit start indices.

    ``shot_boundaries`` are the first frame indices of shots 2..n; 0 and
    ``frame_count`` are implied. ``None`` means "the whole clip is one shot",
    which is the only thing the code can assume without being told: a cut
    cannot be inferred from frame content here.
    """
    if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count < 1:
        raise ValueError(f"frame_count must be a positive integer, got {frame_count!r}")
    boundaries = _validate_boundaries(frame_count, shot_boundaries, "shot_boundaries")
    edges = [0, *boundaries, frame_count]
    return list(zip(edges, edges[1:]))


def _validate_boundaries(frame_count, boundaries, name):
    if boundaries is None:
        return []
    boundaries = list(boundaries)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in boundaries):
        raise ValueError(f"{name} must be frame indices, got {boundaries!r}")
    if boundaries != sorted(set(boundaries)):
        raise ValueError(f"{name} must be strictly increasing, got {boundaries!r}")
    if boundaries and (boundaries[0] <= 0 or boundaries[-1] >= frame_count):
        raise ValueError(f"{name} must fall inside 1..{frame_count - 1}, got {boundaries!r}")
    return boundaries


def plan_windows(frame_count, *, window_frames, halo_frames=0, shot_boundaries=None,
                 segment_boundaries=None):
    """Tile each segment with cores of at most ``window_frames`` frames.

    Optional segment boundaries restart the core grid inside a shot. Halo
    context can reach into neighbouring segments of the same shot.
    """
    for name, value in (("frame_count", frame_count), ("window_frames", window_frames)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if isinstance(halo_frames, bool) or not isinstance(halo_frames, int) or halo_frames < 0:
        raise ValueError(f"halo_frames must be a non-negative integer, got {halo_frames!r}")
    shots = plan_shots(frame_count, shot_boundaries)
    boundaries = _validate_boundaries(frame_count, segment_boundaries, "segment_boundaries")
    windows = []
    for shot_index, (shot_start, shot_end) in enumerate(shots):
        left = bisect_right(boundaries, shot_start)
        right = bisect_left(boundaries, shot_end)
        edges = [shot_start, *boundaries[left:right], shot_end]
        for segment_start, segment_end in zip(edges, edges[1:]):
            for start in range(segment_start, segment_end, window_frames):
                end = min(start + window_frames, segment_end)
                windows.append(Window(index=len(windows), core_start=start, core_end=end,
                                      input_start=max(shot_start, start - halo_frames),
                                      input_end=min(shot_end, end + halo_frames),
                                      shot=shot_index))
    _check_partition(windows, frame_count)
    return windows


def _check_partition(windows, frame_count):
    covered = 0
    shot = -1
    for window in windows:
        if window.shot < shot:
            raise ValueError("windows are not ordered by shot")
        shot = window.shot
        if window.core_start != covered:
            raise ValueError("window cores are not contiguous")
        if window.core_length < 1:
            raise ValueError("window core is empty")
        if not (0 <= window.input_start <= window.core_start
                and window.core_end <= window.input_end <= frame_count):
            raise ValueError("window input range does not contain its core")
        covered = window.core_end
    if covered != frame_count:
        raise ValueError(f"window cores cover {covered} of {frame_count} frames")


def _validate_adaptive_segmentation(block, window_frames):
    if not isinstance(block, dict):
        raise ValueError("adaptive_segmentation must be a mapping")
    observation_frames = block.get("observation_frames", max(window_frames // 2, 1))
    defaults = {"observation_frames": observation_frames, "confirmation_windows": 2,
                "min_segment_frames": observation_frames, "severity_delta": 2}
    extra = sorted(set(block).difference(
        defaults, {"enabled", "release_delta", "screening_threshold", "screening_stride",
                   "refinement_frames"}))
    if extra:
        raise ValueError(f"Unknown adaptive_segmentation settings: {extra}")
    enabled = block.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("adaptive_segmentation.enabled must be a boolean")
    resolved = {**defaults, **block}
    for name in defaults:
        value = resolved[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"adaptive_segmentation.{name} must be a positive integer")
    release = block.get("release_delta")
    if "release_delta" in block and (
            type(release) is not int or not 0 <= release < resolved["severity_delta"]):
        raise ValueError("adaptive_segmentation.release_delta must be in [0, severity_delta)")
    screening = block.get("screening_threshold")
    if screening is not None and (type(screening) not in (int, float) or not 0 < screening <= 1):
        raise ValueError("adaptive_segmentation.screening_threshold must be in (0, 1] or null")
    stride = block.get("screening_stride", 4)
    if type(stride) is not int or stride < 1:
        raise ValueError("adaptive_segmentation.screening_stride must be a positive integer")
    refinement = block.get("refinement_frames", 0)
    if type(refinement) is not int or not 0 <= refinement < observation_frames:
        raise ValueError("adaptive_segmentation.refinement_frames must be in [0, observation_frames)")
    return {**resolved, "enabled": enabled}


def _validate_shot_detection(block):
    if not isinstance(block, dict):
        raise ValueError("shot_detection must be a mapping")
    defaults = {"enabled": False, "threshold": 0.20, "min_shot_frames": 4}
    extra = sorted(set(block) - defaults.keys())
    if extra:
        raise ValueError(f"Unknown shot_detection settings: {extra}")
    resolved = {**defaults, **block}
    if type(resolved["enabled"]) is not bool:
        raise ValueError("shot_detection.enabled must be a boolean")
    threshold = resolved["threshold"]
    if type(threshold) not in (int, float) or not 0 < threshold <= 1:
        raise ValueError("shot_detection.threshold must be in (0, 1]")
    minimum = resolved["min_shot_frames"]
    if type(minimum) is not int or minimum < 1:
        raise ValueError("shot_detection.min_shot_frames must be a positive integer")
    return resolved


def severity_reachability(levels, *, trigger_level, severity_delta,
                          severity_direction="up"):
    """Whether a same-task severity change can reach ``severity_delta`` at all.

    ``trigger_level`` is the lowest level that routes, so a task stays active
    only between ``trigger`` and the top of the vocabulary. With a four-level
    list and trigger ``medium`` that span is 1, and a threshold of 2 can never
    be reached by a severity change -- such a run would only ever replan on
    task-set changes, and reporting it as a severity ablation would be wrong.

    Returns ``{"reachable": bool, "max_change": int, "span": [low, high]}``.
    """
    levels = list(levels)
    if not levels:
        raise ValueError("levels must be a non-empty list")
    if trigger_level not in levels:
        raise ValueError(f"trigger_level {trigger_level!r} is not in {levels}")
    if isinstance(severity_delta, bool) or not isinstance(severity_delta, int) \
            or severity_delta < 1:
        raise ValueError(f"severity_delta must be an integer >= 1, got {severity_delta!r}")
    if severity_direction not in ("up", "both"):
        raise ValueError(f"severity_direction must be 'up' or 'both', "
                         f"got {severity_direction!r}")
    low = levels.index(trigger_level)
    high = len(levels) - 1
    span = high - low
    max_change = span if severity_direction == "both" else span
    return {"reachable": max_change >= severity_delta, "max_change": max_change,
            "span": [levels[low], levels[high]], "levels": levels,
            "trigger_level": trigger_level, "severity_delta": severity_delta}


def validate_settings(settings):
    """Validate the ``orchestrator`` block for ``local_restoration``.

    Returns the resolved settings. Unknown keys are refused rather than
    ignored: a misspelled ``window_frame`` would otherwise run a different
    experiment under the intended label.
    """
    if not isinstance(settings, dict):
        raise ValueError("orchestrator must be a mapping")
    unknown = sorted(set(settings) - set(LOCAL_KEYS))
    if unknown:
        raise ValueError(f"Unknown local_restoration settings: {unknown}")
    if settings.get("type") != "local_restoration":
        raise ValueError("local_restoration settings need type: local_restoration")
    if "window_frames" not in settings:
        raise ValueError("local_restoration needs window_frames")
    window_frames = settings["window_frames"]
    if isinstance(window_frames, bool) or not isinstance(window_frames, int) or window_frames < 1:
        raise ValueError(f"window_frames must be a positive integer, got {window_frames!r}")
    halo_frames = settings.get("halo_frames", 0)
    if isinstance(halo_frames, bool) or not isinstance(halo_frames, int) or halo_frames < 0:
        raise ValueError(f"halo_frames must be a non-negative integer, got {halo_frames!r}")
    if "planning_scope" not in settings:
        raise ValueError("local_restoration needs planning_scope")
    scope = settings["planning_scope"]
    if scope not in ("global", "local", "state_change"):
        raise ValueError(f"planning_scope must be 'global', 'local' or "
                         f"'state_change', got {scope!r}")
    if scope not in IMPLEMENTED_SCOPES:
        raise ValueError(f"planning_scope {scope!r} is not implemented")
    coordination = settings.get("coordination", {"enabled": False})
    if not isinstance(coordination, dict):
        raise ValueError("coordination must be a mapping")
    extra = sorted(set(coordination) -
                   {"enabled", "max_repairs_per_boundary", "seam_threshold",
                    "min_seam_improvement", "quality_tolerance", "motion_compensation",
                    "min_alignment_fraction", "repair_band_frames", "repair_tool_call_penalty"})
    if extra:
        raise ValueError(f"Unknown coordination settings: {extra}")
    enabled = coordination.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(f"coordination.enabled must be a boolean, got {enabled!r}")
    if enabled and scope not in ("local", "state_change"):
        raise ValueError("cross-window coordination requires planning_scope: local or state_change")
    max_repairs = coordination.get("max_repairs_per_boundary", 1)
    if (isinstance(max_repairs, bool) or not isinstance(max_repairs, int)
            or not 1 <= max_repairs <= 2):
        raise ValueError("coordination.max_repairs_per_boundary must be 1 or 2")
    seam_threshold = coordination.get("seam_threshold", 0.02)
    min_improvement = coordination.get("min_seam_improvement", 0.005)
    quality_tolerance = coordination.get("quality_tolerance", 0.0)
    for name, value in (("seam_threshold", seam_threshold),
                        ("min_seam_improvement", min_improvement)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not 0 <= value <= 1):
            raise ValueError(f"coordination.{name} must be in [0, 1]")
    if (isinstance(quality_tolerance, bool)
            or not isinstance(quality_tolerance, (int, float))
            or not 0 <= quality_tolerance <= 100):
        raise ValueError("coordination.quality_tolerance must be in [0, 100]")
    motion = coordination.get("motion_compensation", False)
    alignment = coordination.get("min_alignment_fraction", 0.6)
    band = coordination.get("repair_band_frames", 0)
    penalty = coordination.get("repair_tool_call_penalty", 0.005)
    if type(motion) is not bool:
        raise ValueError("coordination.motion_compensation must be a boolean")
    if type(alignment) not in (int, float) or not 0 < alignment <= 1:
        raise ValueError("coordination.min_alignment_fraction must be in (0, 1]")
    if type(band) is not int or band < 0:
        raise ValueError("coordination.repair_band_frames must be a non-negative integer")
    if type(penalty) not in (int, float) or not 0 <= penalty <= 1:
        raise ValueError("coordination.repair_tool_call_penalty must be in [0, 1]")
    block = settings.get("state_change")
    severity_delta, use_severity_rule, severity_direction = 2, True, "up"
    router_context = False
    if block is not None and scope != "state_change":
        raise ValueError("state_change settings require planning_scope: state_change")
    if block is not None:
        if not isinstance(block, dict):
            raise ValueError("state_change must be a mapping")
        extra = sorted(set(block) - set(STATE_CHANGE_KEYS))
        if extra:
            raise ValueError(f"Unknown state_change settings: {extra}")
        severity_delta = block.get("severity_delta", 2)
        if (isinstance(severity_delta, bool) or not isinstance(severity_delta, int)
                or severity_delta < 1):
            raise ValueError(f"state_change.severity_delta must be an integer >= 1, "
                             f"got {severity_delta!r}")
        use_severity_rule = block.get("use_severity_rule", True)
        if not isinstance(use_severity_rule, bool):
            raise ValueError(f"state_change.use_severity_rule must be a boolean, "
                             f"got {use_severity_rule!r}")
        severity_direction = block.get("severity_direction", "up")
        if severity_direction not in ("up", "both"):
            raise ValueError(f"state_change.severity_direction must be 'up' or 'both', "
                             f"got {severity_direction!r}")
        router_context = block.get("router_context", False)
        if not isinstance(router_context, bool):
            raise ValueError(f"state_change.router_context must be a boolean, "
                             f"got {router_context!r}")
        for key in ("post_commit", "failure_feedback"):
            if type(block.get(key, False)) is not bool:
                raise ValueError(f"state_change.{key} must be a boolean")
        limit = block.get("max_task_commits", 1)
        if type(limit) is not int or limit < 1:
            raise ValueError("state_change.max_task_commits must be a positive integer")
        if "adaptive_trigger" in block:
            from .state_change import adaptive_settings
            block = dict(block)
            block["adaptive_trigger"] = adaptive_settings(block["adaptive_trigger"])
            if not use_severity_rule:
                raise ValueError("adaptive_trigger requires use_severity_rule")
        if "paired_experience_path" in block:
            if (not router_context or not isinstance(block["paired_experience_path"], str)
                    or not block["paired_experience_path"].strip()):
                raise ValueError("paired_experience_path requires router_context and a string path")
    reflection_policy = settings.get("reflection_policy", {})
    if not isinstance(reflection_policy, dict):
        raise ValueError("reflection_policy must be a mapping")
    extra = sorted(set(reflection_policy) - set(REFLECTION_POLICY_KEYS))
    if extra:
        raise ValueError(f"Unknown reflection_policy settings: {extra}")
    for key in ("post_commit", "failure_feedback"):
        if type(reflection_policy.get(key, False)) is not bool:
            raise ValueError(f"reflection_policy.{key} must be a boolean")
    # Legacy state_change keys are still readable. New keys win individually.
    reflection_policy = {**{k: v for k, v in (block or {}).items()
                            if k in REFLECTION_POLICY_KEYS}, **reflection_policy}
    max_task_commits = reflection_policy.get("max_task_commits", 1)
    if type(max_task_commits) is not int or max_task_commits < 1:
        raise ValueError("reflection_policy.max_task_commits must be a positive integer")
    max_tool_calls = settings.get("max_tool_calls")
    if max_tool_calls is not None and (
            isinstance(max_tool_calls, bool) or not isinstance(max_tool_calls, int)
            or max_tool_calls < 0):
        raise ValueError(f"max_tool_calls must be a non-negative integer or null, "
                         f"got {max_tool_calls!r}")
    resolved = {
        "type": "local_restoration", "window_frames": window_frames,
        "halo_frames": halo_frames, "planning_scope": scope,
        "coordination": {
            "enabled": enabled,
            "max_repairs_per_boundary": max_repairs,
            "seam_threshold": float(seam_threshold),
            "min_seam_improvement": float(min_improvement),
            "quality_tolerance": float(quality_tolerance),
            **{key: coordination[key] for key in
               ("motion_compensation", "min_alignment_fraction", "repair_band_frames",
                "repair_tool_call_penalty") if key in coordination},
        },
        "max_tool_calls": max_tool_calls,
        "reflection_policy": {**reflection_policy,
                              "max_task_commits": max_task_commits},
        "state_change": {"severity_delta": severity_delta,
                         "use_severity_rule": use_severity_rule,
                         "severity_direction": severity_direction,
                         "router_context": router_context,
                         **{key: value for key, value in (block or {}).items()
                            if key in ("adaptive_trigger", "paired_experience_path")}},
    }
    if "adaptive_segmentation" in settings:
        resolved["adaptive_segmentation"] = _validate_adaptive_segmentation(
            settings["adaptive_segmentation"], window_frames)
    if "shot_detection" in settings:
        resolved["shot_detection"] = _validate_shot_detection(settings["shot_detection"])
    return resolved
