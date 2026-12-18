"""Per-shot reference state for ``planning_scope: state_change``.

Inside one shot the degradation set often stays the same from window to window
while its severity drifts. Diagnosing and re-planning every window pays the
Router for an answer that has not changed; never re-planning pays for it with a
stale order after the content changes. This tracker keeps the plan of the most
recent *successfully scheduled* window and asks for a new plan only when

* the set of triggered, feasible tasks changed, or
* a task's severity moved by at least ``severity_delta`` levels relative to the
  reference window. ``severity_direction`` decides whether only a rise counts
  (``"up"``, the default: a drop does not make the reused order wrong) or both
  directions do (``"both"``: a collapsed margin can make the task unnecessary).

A clean window (no task above the trigger) clears the reference and returns an
empty plan, so no Router call is made and the next active window starts fresh.
Only a plan the Router actually produced is recorded: a pending or failed
re-plan must not become the state later windows are compared against.
"""
from dataclasses import dataclass
from itertools import combinations


def adaptive_settings(settings):
    defaults = {"enter": 0.25, "release": 0.15, "strong": 0.5, "confirmations": 2}
    if not isinstance(settings, dict) or set(settings) - defaults.keys():
        raise ValueError("invalid adaptive_trigger settings")
    result = {**defaults, **settings}
    if (any(type(result[k]) not in (int, float) for k in ("enter", "release", "strong"))
            or not 0 <= result["release"] < result["enter"] <= result["strong"] <= 1
            or type(result["confirmations"]) is not int or result["confirmations"] < 1):
        raise ValueError("invalid adaptive_trigger thresholds or confirmations")
    return result


@dataclass(frozen=True)
class Decision:
    """What this window should execute, and why."""

    action: str                  # "schedule" | "reuse" | "clean"
    plan: tuple | None
    reason: str
    reference_window: int | None = None
    level_delta: int | None = None
    # Structured evidence for the decision, so a reader can check *why* rather
    # than trust a reason string. Only the tasks involved are listed.
    evidence: dict | None = None
    window: int | None = None
    shot: int | None = None
    core_range: list | None = None

    @property
    def level_direction(self):
        if self.level_delta is None:
            return None
        return "up" if self.level_delta > 0 else "down" if self.level_delta < 0 else "flat"

    def as_record(self):
        return {"action": self.action, "reason": self.reason,
                "reference_window": self.reference_window,
                "level_delta": self.level_delta,
                "level_direction": self.level_direction,
                "plan": list(self.plan) if self.plan is not None else None,
                "evidence": self.evidence,
                "window": self.window, "shot": self.shot,
                "core_range": self.core_range}


@dataclass(frozen=True)
class ScheduleRequest:
    """Ask the executor to schedule normally, carrying evidence to the Router."""

    context: dict


class ShotStateTracker:
    """Reference plan + severities for one shot; reset at every shot/run."""

    def __init__(self, *, severity_delta=2, use_severity_rule=True,
                 severity_direction="up", adaptive_trigger=None):
        if isinstance(severity_delta, bool) or not isinstance(severity_delta, int) \
                or severity_delta < 1:
            raise ValueError(f"severity_delta must be an integer >= 1, got {severity_delta!r}")
        if not isinstance(use_severity_rule, bool):
            raise ValueError(f"use_severity_rule must be a boolean, got {use_severity_rule!r}")
        if severity_direction not in ("up", "both"):
            raise ValueError(f"severity_direction must be 'up' or 'both', "
                             f"got {severity_direction!r}")
        self.severity_delta = severity_delta
        self.use_severity_rule = use_severity_rule
        self.severity_direction = severity_direction
        self.adaptive = (adaptive_settings(adaptive_trigger) if adaptive_trigger is not None else None)
        self._pending_signal, self._pending_count = None, 0
        self.reference_plan = None
        self.reference_levels = {}
        self.reference_window = None

    # -- decisions ---------------------------------------------------------
    def observe(self, agenda, severities, levels, *, window=None, shot=None,
                core_range=None):
        """Decide for one window; ``levels`` is the run's severity vocabulary.

        ``window``/``shot``/``core_range`` are recorded, not interpreted: they
        let a report say which window made the call and which frames it owned.
        """
        coords = {"window": window, "shot": shot,
                  "core_range": list(core_range) if core_range is not None else None}
        agenda = list(agenda or [])
        severities = dict(severities or {})
        if not agenda:
            # Report what the reference *was* before clearing it: a clean
            # window is evidence that the previous plan stopped applying, and
            # a record that only says "removed: []" would hide which tasks it
            # had been carrying.
            dropped = list(self.reference_plan or ())
            reference = dict(self.reference_levels)
            previous_window = self.reference_window
            self.clear()
            return Decision("clean", (), "agenda_empty",
                            reference_window=previous_window,
                            evidence={"current": {}, "reference": reference,
                                      "added": [], "removed": dropped},
                            **coords)
        if self.reference_plan is None:
            return Decision("schedule", None, "no_reference",
                            evidence={"current": dict(severities),
                                      "added": list(agenda), "removed": []},
                            **coords)
        if set(self.reference_plan) != set(agenda):
            self._reset_pending()
            reference = set(self.reference_plan)
            return Decision("schedule", None, "task_set_changed",
                            self.reference_window,
                            evidence={"current": dict(severities),
                                      "reference": dict(self.reference_levels),
                                      "added": sorted(set(agenda) - reference),
                                      "removed": sorted(reference - set(agenda))},
                            **coords)
        delta = 0
        if self.use_severity_rule:
            try:
                deltas = {task: levels.index(severities[task])
                          - levels.index(self.reference_levels[task]) for task in agenda}
            except (KeyError, ValueError) as error:
                self._reset_pending()
                # A level outside this run's vocabulary cannot be compared;
                # replanning is the safe answer, not guessing a delta. Say
                # which side was unusable rather than dropping the evidence.
                return Decision("schedule", None, "uncomparable_severity",
                                self.reference_window,
                                evidence={"current": dict(severities),
                                          "reference": dict(self.reference_levels),
                                          "uncomparable": str(error)},
                                **coords)
            if self.severity_direction == "both":
                # Compare per task and keep the *largest change*, sign included.
                # Collapsing to max(signed) first would let another task's flat
                # or rising delta hide a drop in this one.
                changed = max(deltas, key=lambda name: abs(deltas[name]))
                delta, moved = deltas[changed], abs(deltas[changed])
            else:
                delta, moved = max(deltas.values()), max(deltas.values())
            evidence = {"deltas": deltas, "current": dict(severities),
                        "reference": dict(self.reference_levels)}
            if self.adaptive:
                return self._adaptive_decision(evidence, levels, delta, moved, coords)
            if moved >= self.severity_delta:
                reason = "severity_changed" if self.severity_direction == "both" \
                    else "severity_increased"
                return Decision("schedule", None, reason, self.reference_window, delta,
                                evidence=evidence, **coords)
        else:
            evidence = {"current": dict(severities),
                        "reference": dict(self.reference_levels)}
        return Decision("reuse", tuple(self.reference_plan), "stable",
                        self.reference_window, delta, evidence=evidence, **coords)

    def _adaptive_decision(self, evidence, levels, delta, moved, coords):
        current, reference = evidence["current"], evidence["reference"]
        eligible = {t: d for t, d in evidence["deltas"].items()
                    if d > 0 or (d < 0 and self.severity_direction == "both")}
        inversions = []
        for first, second in combinations(self.reference_plan, 2):
            if first not in eligible and second not in eligible:
                continue
            before = levels.index(reference[first]) - levels.index(reference[second])
            after = levels.index(current[first]) - levels.index(current[second])
            if before * after < 0:
                inversions.append([first, second])
        normalized = max(0, moved) / max(1, len(levels) - 1)
        score = max(normalized, float(bool(inversions)))
        signal = tuple(sorted((task, change > 0) for task, change in eligible.items()))
        cfg = self.adaptive
        continuing = self._pending_signal == signal and score > cfg["release"]
        if score >= cfg["enter"] or continuing:
            self._pending_count = self._pending_count + 1 if continuing else 1
            self._pending_signal = signal
        else:
            self._reset_pending()
        strong = score >= cfg["strong"]
        schedule = strong or self._pending_count >= cfg["confirmations"]
        evidence.update(normalized_delta=normalized, inversions=inversions,
                        change_score=score, confirmations=self._pending_count,
                        thresholds=cfg)
        reason = ("adaptive_strong" if strong else "adaptive_confirmed" if schedule
                  else "awaiting_confirmation" if self._pending_count else "stable")
        return Decision("schedule" if schedule else "reuse",
                        None if schedule else self.reference_plan, reason,
                        self.reference_window, delta, evidence=evidence, **coords)

    def _reset_pending(self):
        self._pending_signal, self._pending_count = None, 0

    # -- state -------------------------------------------------------------
    def record(self, plan, severities, window_index):
        """Adopt a plan the Router actually produced for this shot."""
        plan = list(plan or [])
        if not plan:
            self.clear()
            return
        self.reference_plan = tuple(plan)
        self._reset_pending()
        self.reference_levels = {task: severities[task] for task in plan
                                 if task in severities}
        self.reference_window = window_index

    def clear(self):
        self._reset_pending()
        self.reference_plan = None
        self.reference_levels = {}
        self.reference_window = None
