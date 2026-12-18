"""Shared shot metadata and coordination accounting for batch inference."""


def validated_shot_boundaries(value, frame_count=None):
    if not isinstance(value, list) or any(type(index) is not int or index < 1 for index in value):
        raise ValueError("shot_boundaries must be a list of positive integer frame indices")
    if any(left >= right for left, right in zip(value, value[1:])):
        raise ValueError("shot_boundaries must be strictly increasing")
    if frame_count is not None and (type(frame_count) is not int or frame_count < 1):
        raise ValueError("frame_count must be a positive integer")
    if value and frame_count is not None and value[-1] >= frame_count:
        raise ValueError("shot_boundaries must be smaller than frame_count")
    return value.copy()


def shot_cli_args(config, boundaries):
    orchestrator = config.get("orchestrator") or {}
    if orchestrator.get("type") == "local_restoration" and boundaries is not None:
        if boundaries or orchestrator.get("shot_detection", {}).get("enabled"):
            return ["--shot-boundaries", *map(str, boundaries)]
    return []


def planning_fields(summary):
    """Per-case planning evidence, present whether or not windows were used.

    ``coordination_fields`` is window-only, so a whole-clip run recorded nothing
    about why it planned the way it did. These keys are the ones a report needs
    to say which windows re-planned and what the Router saw.
    """
    return {
        "plan_source": summary.get("plan_source"),
        "task_severities": summary.get("task_severities"),
        "plan_decisions": [{key: window.get(key) for key in
                            ("index", "shot", "plan_source", "plan_decision")}
                           for window in summary.get("windows", [])],
        "shot_plan": summary.get("shot_plan"),
        "protocol_resolution": summary.get("protocol_resolution"),
    }


def coordination_fields(summary):
    """Keep recorded attempts distinct from changes that reached the output."""
    if "windows" not in summary:
        return {}
    records = summary.get("coordination", [])
    cost = summary.get("cost") or {}
    window_calls = cost.get("first_pass_tool_calls")
    if window_calls is None:
        window_calls = sum(window["tool_calls"] for window in summary["windows"])
    total_calls = summary["tool_calls"]
    return {
        "shots": summary.get("shots", []),
        "first_pass_tool_calls": window_calls,
        "coordination_tool_calls": total_calls - window_calls,
        "coordination_seconds": summary.get("timing", {}).get("stages", {}).get("coordination", 0),
        "coordination": records,
        "coordination_commits": sum(row.get("status") == "accepted" for row in records),
        "pending_repairs": summary.get("pending_repairs", []),
        "budget": summary.get("budget"),
        "cost": summary.get("cost"),
    }
