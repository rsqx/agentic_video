"""Per-candidate constraints for engineering reflection."""
from math import isfinite


def rejection_reasons(risk, limits):
    """Unknown evidence cannot certify a candidate against a configured limit."""
    reasons = []
    if risk.get("status") not in ("measured", "partial"):
        return ["risk_unavailable"]
    for name, bound in limits.items():
        value = risk.get(name)
        if value is None or not isfinite(value):
            reasons.append("missing_" + name)
        elif value > bound:
            reasons.append(name)
    return reasons
