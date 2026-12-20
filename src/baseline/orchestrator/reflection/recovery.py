"""Select a verified intermediate state using the same scale as the round input."""


def choose_partial(ranked, levels):
    """Prefer largest verified target gain, then higher Assessor rank."""
    eligible = [(frames, trial) for _, frames, trial in ranked
                if trial.get("status") == "rejected"
                and not trial.get("risk_rejections")
                and trial.get("severity") in levels
                and trial.get("decision_source") == "identifier"]
    if not eligible:
        return None
    return min(eligible, key=lambda pair: levels.index(pair[1]["severity"]))
