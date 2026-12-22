"""Window-local engineering reflection policies."""

from math import isfinite

FLAGS = ("post_commit", "failure_feedback", "audit_risk", "risk_gate", "partial_recovery",
         "early_stop", "lookahead")


def resolve_policy(settings):
    """Explicit reflection settings take precedence over old state_change keys."""
    explicit = settings.get("reflection_policy", {})
    if not isinstance(explicit, dict):
        raise ValueError("reflection_policy must be a mapping")
    legacy = settings.get("state_change") or {}
    policy = {key: legacy[key] for key in ("post_commit", "failure_feedback", "max_task_commits")
              if key in legacy}
    policy.update(explicit)
    unknown = sorted(set(policy) - set(FLAGS) - {
        "max_task_commits", "risk_limits", "patience", "min_gain_levels",
        "cumulative_limits", "cost_per_call", "repair_priors", "risk_penalty",
        "experience_path", "min_sources", "call_cost_db", "risk_cost_db", "adaptive_limits"})
    if unknown:
        raise ValueError(f"Unknown reflection_policy settings: {unknown}")
    for key in FLAGS:
        if type(policy.get(key, False)) is not bool:
            raise ValueError(f"reflection_policy.{key} must be a boolean")
    cap = policy.get("max_task_commits", 1)
    if type(cap) is not int or cap < 1:
        raise ValueError("reflection_policy.max_task_commits must be a positive integer")
    metrics = {"temporal_risk", "temporal_p95", "content_risk", "color_risk", "motion_risk"}
    for key in ("risk_limits", "cumulative_limits"):
        limits = policy.get(key, {})
        if not isinstance(limits, dict) or set(limits) - metrics:
            raise ValueError(f"reflection_policy.{key} requires named risk limits")
        for name, value in limits.items():
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"{key}.{name} must be finite and non-negative")
    if "experience_path" in policy:
        path = policy["experience_path"]
        if not isinstance(path, str) or not path.strip():
            raise ValueError("experience_path must be a nonempty path")
        if not any(policy.get(key) for key in ("risk_gate", "early_stop")):
            raise ValueError("experience_path requires risk_gate or early_stop")
    minimum = policy.get("min_sources", 3)
    if type(minimum) is not int or minimum < 2:
        raise ValueError("min_sources must be an integer >= 2")
    if type(policy.get("adaptive_limits", False)) is not bool:
        raise ValueError("adaptive_limits must be a boolean")
    if policy.get("adaptive_limits") and not (policy.get("experience_path") and policy.get("risk_gate")):
        raise ValueError("adaptive_limits requires experience_path and risk_gate")
    for key in ("cost_per_call", "risk_penalty", "call_cost_db", "risk_cost_db"):
        value = policy.get(key, 0.)
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and non-negative")
    if policy.get("risk_cost_db") and not policy.get("risk_limits"):
        raise ValueError("risk_cost_db requires risk_limits")
    if policy.get("cumulative_limits") and not policy.get("risk_gate"):
        raise ValueError("cumulative_limits requires risk_gate")
    priors = policy.get("repair_priors", {})
    if not isinstance(priors, dict):
        raise ValueError("repair_priors must map parent tools to repair gains")
    for parent, gains in priors.items():
        if not isinstance(parent, str) or not isinstance(gains, dict):
            raise ValueError("invalid repair_priors entry")
        for tool, gain in gains.items():
            if (not isinstance(tool, str) or type(gain) not in (int, float)
                    or not isfinite(gain)):
                raise ValueError("expected a finite repair gain in severity levels")
    limits = policy.get("risk_limits")
    if policy.get("risk_gate") and not limits:
        raise ValueError("risk_gate requires explicit risk_limits")
    if policy.get("lookahead") and not policy.get("risk_gate"):
        raise ValueError("lookahead requires risk_gate")
    if policy.get("partial_recovery") and not policy.get("risk_gate"):
        raise ValueError("partial_recovery requires risk_gate")
    for key in ("patience", "min_gain_levels"):
        value = policy.get(key, 1)
        if type(value) is not int or value < 1:
            raise ValueError(f"reflection_policy.{key} must be a positive integer")
    return policy
