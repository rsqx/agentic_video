"""Estimate marginal value from this window's verified progress and tool costs."""


def stop_evidence(streaks, trials, pending, policy):
    """Evaluate the next attempt only after each pending task has usable evidence."""
    verified = [t for t in trials if t.get("status") in ("accepted", "rejected")]
    if not verified:
        if trials:
            streaks.pop(trials[0]["task"], None)
        return None
    task = verified[0]["task"]
    retained = next((t for t in verified if t.get("retained")), None)
    if not retained and any(t.get("status", "").endswith("error") for t in trials):
        streaks.pop(task, None)
        return None
    gain = 0 if retained is None else retained["risk"].get("target_gain_levels")
    if gain is None:
        streaks.pop(task, None)
        return None
    # The last trial's tool time is recorded even for a failed invocation.
    calls = sum("tool" in t.get("seconds", {}) for t in trials)
    limits = policy.get("risk_limits", {})
    # A rejected alternative must not penalize the candidate that was committed.
    observations = [retained] if retained else verified
    risk = max((trial["risk"][key] / bound for trial in observations
                for key, bound in limits.items()
                if bound > 0 and trial.get("risk", {}).get(key) is not None), default=0.)
    net = gain - calls * policy.get("cost_per_call", 0.) - risk * policy.get("risk_penalty", 0.)
    minimum = policy.get("min_gain_levels", 1)
    patience = policy.get("patience", 2)
    if net >= minimum:
        streaks.clear()
        return None
    streaks[task] += 1
    if not all(streaks[name] >= patience for name in pending):
        return None
    return {"reason": "low_marginal_gain", "last_gain_levels": gain,
            "net_gain_levels": net, "tool_attempts": calls, "risk_fraction": risk,
            "min_gain_levels": minimum, "patience": patience,
            "low_gain_rounds": dict(streaks)}
