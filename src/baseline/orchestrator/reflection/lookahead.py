"""One-step repair selection for an otherwise useful same-geometry candidate."""


def _ranks(checks, levels):
    """A missing category on any sample cannot certify a repair."""
    rows = [dict(check) for check in checks or []]
    if not rows:
        return {}
    keys = set(rows[0])
    if any(set(row) != keys for row in rows):
        return {}
    return {key: max(levels.index(row[key]) for row in rows) for key in sorted(keys)}


def diagnose_effects(before, after, levels, task, task_for):
    start, end = _ranks(before, levels), _ranks(after, levels)
    targets = [key for key in start if task_for(key) == task]
    if not targets or start.keys() != end.keys():
        return {"reason": "incomplete_diagnosis", "worsened": []}
    gain = max(start[key] for key in targets) - max(end[key] for key in targets)
    worsened = [key for key in start if key not in targets and end[key] > start[key]]
    worsened.sort(key=lambda key: end[key] - start[key], reverse=True)
    return {"reason": None if gain > 0 else "no_target_gain",
            "target_gain_levels": gain, "worsened": worsened}


def select_repair(deferred, candidates, task_for, policy, experience=None):
    """Use conditional validation gains when known, preserving rank for unseen pairs."""
    choices = []
    cost = policy.get("cost_per_call", 0.)
    for frames, parent in deferred:
        prior = policy.get("repair_priors", {}).get(parent["tool"], {})
        for category in parent["effects"]["worsened"]:
            task = task_for(category)
            if task in ("super-resolution", "video_frame_interpolation"):
                continue
            for tool in candidates(task):
                try:
                    if hasattr(tool, "availability") and tool.availability()["status"] == "unavailable":
                        continue
                except Exception as error:
                    parent.setdefault("availability_errors", {})[tool.tool_name] = str(error)
                    continue
                estimate = None
                if experience is not None:
                    estimate = experience.predict(parent.get("reflection_state"), parent["task"],
                                                  tool.tool_name, parent["tool"])
                if estimate and estimate["confident"]:
                    if estimate["net_db"] <= 0:
                        continue
                    priority = (2, estimate["net_db"])
                else:
                    gain = prior.get(tool.tool_name)
                    if gain is not None and gain <= cost:
                        continue
                    priority = (int(gain is not None), gain or 0.)
                choices.append((priority, frames, parent, task, tool, estimate))
    if not choices:
        for _, parent in deferred:
            parent["lookahead_skip"] = "no_eligible_repair"
        return None
    priority, frames, parent, task, tool, estimate = max(choices, key=lambda item: item[0])
    parent["repair_selection"] = {"tool": tool.tool_name, "prediction": estimate,
                                  "expected_gain": priority[1] if priority[0] == 1 else None,
                                  "cost_per_call": cost, "eligible": len(choices)}
    return frames, parent, task, tool
