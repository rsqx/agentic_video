"""Three-agent orchestration with isolated trials and full-frame rollback."""
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import inspect
import json
import math
import time
from pathlib import Path
import numpy as np

from baseline.agents import Identifier, Router, Assessor
from baseline.agents.assessor import VIDEO_MOS_TYPES
from baseline.agents.identifier import LEVELS, resolve_levels
from baseline.orchestrator.reflection import FLAGS, resolve_policy
from baseline.orchestrator.reflection.acceptance import rejection_reasons
from baseline.orchestrator.reflection.recovery import choose_partial
from baseline.orchestrator.reflection.experience import ReflectionExperience, state as reflection_state
from baseline.orchestrator.reflection.lookahead import diagnose_effects, select_repair
from baseline.orchestrator.reflection.stopping import stop_evidence
from baseline.orchestrator.budget import ToolBudgetExhausted
from baseline.orchestrator.experience import ExperienceStore
from baseline.orchestrator.protocol_policy import PROTOCOLS, resolve_protocol
from baseline.tools import load_toolbox
from baseline.tools.gpu_memory import guarded_agent_call
from baseline.video_io import write_video, validate_frames
from baseline.media import read_media, write_frames


def _slug(name):
    """Filesystem-safe token for a task or tool name."""
    text = "".join(character if character.isalnum() else "_" for character in str(name))
    return text.strip("_") or "unnamed"


def _validate_core_range(core_range, frame_count):
    """``(start, end)`` of the frames this call owns, or ``None`` for all of them."""
    if core_range is None:
        return None
    if (not isinstance(core_range, (tuple, list)) or len(core_range) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in core_range)):
        raise ValueError(f"core_range must be a (start, end) pair of integers, got {core_range!r}")
    start, end = core_range
    if not 0 <= start < end <= frame_count:
        raise ValueError(f"core_range {core_range!r} is outside 0..{frame_count}")
    return start, end


def _validate_reused_plan(plan, agenda):
    """A plan a window wants to reuse must be legal for *this* window.

    Reuse is a statement about order, not about the task set: a plan that names
    a task this window did not trigger would execute work the diagnosis refused.
    """
    if not isinstance(plan, (list, tuple)):
        raise ValueError(f"reused plan must be a list, got {plan!r}")
    tasks = list(plan)
    if any(not isinstance(task, str) or not task for task in tasks):
        raise ValueError(f"reused plan must contain task names, got {tasks!r}")
    if len(set(tasks)) != len(tasks):
        raise ValueError(f"reused plan must not repeat a task, got {tasks!r}")
    illegal = sorted(set(tasks) - set(agenda))
    if illegal:
        raise ValueError(f"reused plan names tasks this window did not route: {illegal}")
    if not tasks:
        if agenda:
            raise ValueError(f"empty reused plan but this window routed {agenda}")
        return tasks
    missing = sorted(set(agenda) - set(tasks))
    if missing:
        # Reuse is an ordering statement, not a subset: dropping a routed task
        # would silently skip work the diagnosis asked for.
        raise ValueError(f"reused plan omits routed tasks: {missing}")
    return tasks


def _validate_shared_plan(plan):
    """Validate a plan produced for the whole shot before reusing it per window."""
    if (not isinstance(plan, (list, tuple))
            or any(not isinstance(task, str) or not task for task in plan)
            or len(set(plan)) != len(plan)):
        raise ValueError(f"initial_plan must be a sequence of unique task names, got {plan!r}")
    return list(plan)


def _decision_fields(level, *, verified):
    """Name the acceptance verdict by whose judgement produced it.

    ``trial["severity"]`` has historically carried three different meanings
    depending on the execution branch: the Identifier's focused recheck in the
    MOS branch, the Assessor's quality band in the legacy IQA branch, and the
    Assessor's band again in linear mode. A reader who saw one number labelled
    "severity" could not tell an Ai decision from an Aa score, which is how the
    same trial came to look like it was judged ``very low`` and ``high`` at
    once.

    The resolution here is additive: ``severity`` keeps its historical value and
    meaning so existing reports, audits and stored summaries stay readable, and
    two explicit fields say where that value came from. New code should read
    ``decision_source`` before treating the level as a degradation diagnosis.

    ``verified`` means the Identifier re-evaluated the target degradation on the
    tool's output. ``decision_source`` is therefore ``"identifier"`` when the
    verdict is an Ai decision, and ``"assessor_quality_band"`` when it is only
    the Aa quality bucket. ``identifier_severity`` stays ``None`` in the latter
    case rather than repeating the Assessor value, so no consumer can mistake
    the band for an Identifier result.
    """
    return {
        "severity": level,
        "decision_source": "identifier" if verified else "assessor_quality_band",
        "identifier_severity": level if verified else None,
    }


def _trigger_threshold(identifier_cfg, router_cfg=None):
    """The lowest severity level that routes a task to the toolbox.

    Two thresholds look similar and are not:

    * the *trigger* threshold, which decides whether a detected degradation
      reaches the agenda at all, and
    * the *acceptance* threshold, which decides whether a tool's output is good
      enough to keep the task.

    This function is only about the first. ``"medium"`` reproduces the
    historical policy. ``"low"`` routes any detected degradation; the lowest
    level is never a trigger under either policy because it means the
    degradation is absent.

    The value is given as the level name so a config change is readable. It is
    resolved against the configured level list here, once, so a typo fails at
    construction instead of silently routing nothing.
    """
    levels = resolve_levels(identifier_cfg)
    # The policy belongs to the orchestrator; the vocabulary belongs to the
    # checkpoint. A config may set either, and the orchestrator's setting wins
    # because it is the one the routing rule reads.
    router_cfg = router_cfg or {}
    name = router_cfg.get("trigger_level", identifier_cfg.get("trigger_level"))
    # Default is the historical ``>= medium``, expressed as an index so a custom
    # ordered vocabulary (which has no level literally called "medium") keeps
    # the same meaning instead of failing to construct.
    name = name or levels[min(2, len(levels) - 1)]
    if name not in levels:
        raise ValueError(f"trigger_level {name!r} is not one of {levels}")
    if levels.index(name) < 1:
        raise ValueError(f"trigger_level {name!r} is the absent level; "
                         "only levels above it mean a degradation was detected")
    return levels, levels.index(name)


def _comparison_protocol(level_list, *, source):
    """Identify the scale a set of severity levels was measured on.

    Two levels are comparable only when the same measuring instrument produced
    both: the same agent, the same level list, the same criterion. A higher
    Assessor score and a better PSNR are different questions, so a candidate
    measured one way may not be preferred over a baseline measured another way.
    """
    return {"source": source, "levels": list(level_list)}


def _recovery_decision(candidate, baseline, router_cfg):
    """Decide whether a rejected candidate may replace the snapshot.

    A rejected candidate is evidence that a tool ran, not evidence that it
    helped. Keeping "the best of this round" unconditionally is how a run can
    end up worse than its own input while reporting a recovery.

    The candidate may replace the snapshot only when all three hold:

    1. it was measured by the same instrument as the baseline (same
       ``comparison_protocol``), otherwise the numbers are not comparable;
    2. it is strictly better on that instrument by more than ``epsilon``;
    3. a policy that permits recovery at all is enabled.

    Otherwise the reliable state -- the snapshot as it entered the round, or an
    earlier accepted state -- is kept. Returning ``None`` here means "keep the
    baseline", never "no decision was made".

    Note what this can and cannot establish. Under the Identifier protocol a
    lower target-degradation level is evidence about *that degradation*; under
    the Assessor's quality band it is a no-reference preference. Neither is a
    claim that PSNR improved. The record says which instrument was used so a
    reader does not have to guess.
    """
    if candidate is None or baseline is None:
        return None
    if not router_cfg.get("rollback_recovers_best", True):
        return None
    if candidate.get("comparison_protocol") != baseline.get("comparison_protocol"):
        return None
    levels = candidate["comparison_protocol"]["levels"]
    try:
        gain = levels.index(baseline["severity"]) - levels.index(candidate["severity"])
    except (KeyError, ValueError):
        return None
    epsilon = router_cfg.get("recovery_min_gain", 1)
    # ``gain < epsilon`` with epsilon 0 accepts a strict improvement only: a
    # candidate that ties the input on the same instrument has no evidence it
    # helped, and replacing the input with it would report a recovery from a
    # measurement that cannot distinguish the two. The historical default of 1
    # additionally demands a whole-level step, which was measured to discard
    # real gains (see configs/moa_vr.yaml).
    if gain < epsilon or (epsilon <= 0 and gain <= 0):
        return None
    return dict(candidate, gain_levels=gain)


def _severity_index(record, levels):
    """Rank a level within ``levels``; ``None`` when the record has no usable level."""
    if not record or record.get("severity") not in levels:
        return None
    return levels.index(record["severity"])


def _recovery_record(best, *, score=None, protocol=None, frames=None, fps=None):
    """Describe the state a failed round fell back to, or why none was kept.

    Every rejected round ends with a transition, and a reader needs to tell
    "this round restored the original snapshot" from "this round kept a tool
    output that measurably beat it". Both are legitimate, but only the second
    means the video leaving this round came from a tool that failed acceptance.

    The score and the protocol it was measured under are recorded together. A
    severity alone is not evidence of improvement; a severity plus the
    instrument that produced it is.
    """
    if best is None:
        return {"recovered": None}
    record = {
        "tool": best.get("tool"),
        "round": best.get("round"),
        "task": best.get("task"),
        "severity": best.get("severity"),
        "assessor_band": best.get("assessor_band"),
        "decision_source": best.get("decision_source"),
    }
    if score is not None:
        record["score"] = score
    if protocol is not None:
        record["comparison_protocol"] = protocol
    if frames is not None:
        record["frame_count"] = frames
    if fps is not None:
        record["fps"] = fps
    return {"recovered": record}


@dataclass
class RestorationResult:
    """Restored frames, output FPS, and the execution report before export."""

    frames: list[np.ndarray] | tuple[np.ndarray, ...]
    fps: float
    summary: dict


class ThreeAgentLoop:
    def __init__(self, config, *, identifier=None, router=None, assessor=None, toolbox=None):
        self.cfg = deepcopy(config)
        agents = self.cfg["agents"]
        self.identifier = identifier if identifier is not None else Identifier(agents["identifier"])
        llm_cfg = {**self.cfg["llm"], "data": self.cfg.get("llm_cfg", {})}
        self.router = router if router is not None else Router(agents["router"], llm_cfg)
        self.assessor = assessor if assessor is not None else Assessor(agents["assessor"])
        self.experience = (
            ExperienceStore(agents["router"].get("schedule_experience_path"),
                            use_image_history=agents["router"].get("use_image_history", False))
            if agents["router"].get("with_retrieval", True) else None)
        self.toolbox = toolbox if toolbox is not None else load_toolbox(self.cfg["toolbox"])
        # Resolve the routing policy once, at construction. A mistyped level
        # would otherwise be discovered only when a clip happened to route
        # nothing, which looks exactly like a clean clip.
        _trigger_threshold(agents["identifier"], agents["router"])
        self._acceptance_mode()
        self.protocol_record = self._resolve_protocol()
        self.protocol = self.protocol_record["protocol"]
        settings = self.cfg.get("orchestrator") or {}
        self.reflection_policy = resolve_policy(settings)
        if any(self.reflection_policy.get(k) for k in FLAGS):
            if self.protocol != "engineering" or agents["router"].get("execution_mode") == "linear":
                raise ValueError("reflection_policy requires engineering reflection")
            self.protocol_record["reflection_policy"] = dict(self.reflection_policy)
        self.gate = self.reflection_policy.get("risk_gate", False)
        self.partial = self.reflection_policy.get("partial_recovery", False)
        self.lookahead = self.reflection_policy.get("lookahead", False)
        self.early_stop = self.reflection_policy.get("early_stop", False)
        self.audit = self.gate or self.early_stop or self.reflection_policy.get("audit_risk", False)
        if self.gate or self.early_stop:
            if agents["assessor"].get("type") not in VIDEO_MOS_TYPES or self._acceptance_mode() != "identifier":
                raise ValueError("reflection decisions require MOS ranking and Identifier verification")
            if not agents["router"].get("with_rollback", True):
                raise ValueError("reflection decisions require rollback")
        if self.partial and not agents["router"].get("rollback_recovers_best", True):
            raise ValueError("partial_recovery requires rollback_recovers_best")
        self.reflection_experience = ReflectionExperience(self.reflection_policy)
        if self.reflection_experience.digest:
            self.protocol_record["reflection_experience_sha256"] = self.reflection_experience.digest
        self.last_summary = None
        # Tasks the Identifier detected above the trigger but that this input
        # cannot have (see `_infeasible_reason`). Recorded rather than silently
        # dropped, so a run can be told apart from one where the Identifier
        # never reported the category.
        self.last_infeasible = []
        self.timings = {}
        self._tool_calls = 0
        # Set by ``restore_frames`` when a window owns a sub-range of its input.
        self._core_bounds = None
        # Set when a round had to stop because the shot's tool-call allowance ran out.
        self._budget_exhausted = False
        # Attempted agent calls per run, for cost reporting. A call that raises
        # is still a call: the counter is incremented before the invocation.
        self.call_counts = Counter()

    @contextmanager
    def _timed(self, stage, trial=None):
        started = time.perf_counter()
        try:
            yield
        finally:
            seconds = time.perf_counter() - started
            self.timings[stage] = self.timings.get(stage, 0.) + seconds
            if trial is not None:
                trial.setdefault("seconds", {})[stage] = seconds

    def _order_policy_record(self, agenda, plan):
        """What the order policy was and what order actually ran.

        ``planned_order`` is the post-policy plan; ``executed_order`` is what the
        loop actually accepted, which can differ when reflection stops early.
        Recording both is what lets a reviewer verify that a comparison changed
        the order and nothing else.
        """
        record = getattr(self.router, "last_policy", None) or {"policy": "router"}
        return {"policy": record.get("policy"),
                "seed": record.get("seed"),
                "changes_order_only": record.get("changes_order_only", True),
                "agenda": list(agenda),
                "planned_order": list(plan),
                "policy_record": record}

    def close(self):
        """Release resources owned by the loop."""
        self.assessor.close()

    def run(self, video_path, output_dir):
        """Decode a video, restore it, and write the standard inference artifacts."""
        started = time.perf_counter()
        self.timings = {}
        video_path = Path(video_path)
        with self._timed("read_media"):
            frames, fps = read_media(video_path)
        read_seconds = self.timings["read_media"]
        work = Path(output_dir) / video_path.stem
        work.mkdir(parents=True, exist_ok=True)
        result = self.restore_frames(frames, fps, work=work)
        self.timings = {"read_media": read_seconds, **result.summary["timing"]["stages"]}

        out_path = work / "result.mp4"
        write_video(out_path, result.frames, result.fps)
        lossless = None
        if self.cfg.get("inference", {}).get("save_lossless", False):
            lossless = work / "result_frames"
            write_frames(lossless, result.frames, result.fps)
        summary = {
            "input": str(video_path), "output": str(out_path),
            "lossless_output": str(lossless) if lossless else None,
            **result.summary,
        }
        summary["timing"] = {
            **summary["timing"],
            "total_seconds": time.perf_counter() - started,
            "stages": dict(self.timings),
        }
        with (work / "summary.json").open("w") as stream:
            json.dump(summary, stream, indent=2)
        self.last_summary = summary
        return out_path

    def _count(self, name):
        self.call_counts[name] += 1

    def _core(self, frames):
        """The frames this call owns; anything else in the input is halo.

        Tools still receive the whole input, because a windowed run exists to
        give them temporal context. Evidence does not: diagnosis, candidate
        scoring, verification and the rollback comparison must not let a
        neighbour window's degradation decide this window's plan or acceptance.
        """
        if self._core_bounds is None:
            return frames
        start, end = self._core_bounds
        return frames[start:end]

    def plan_shot(self, frames, fps):
        """Diagnose and plan once for a whole shot, without running any tool.

        The windowed orchestrator calls this for ``planning_scope: global`` and
        passes the result to every window through ``initial_plan``. No tool is
        executed here, so the plan is a statement about the shot, not about any
        round.
        """
        validate_frames(frames)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Input FPS must be positive and finite")
        self.timings = {}
        self.call_counts = Counter()
        _router_before = (self.router.cost_snapshot()
                          if isinstance(self.router, Router) else None)
        stride = self.cfg["agents"]["identifier"].get("sample_stride", 8)
        with self._timed("identifier_initial"):
            self._count("identifier")
            evals = guarded_agent_call(self, self.identifier.evaluate,
                                       frames, sample_stride=stride, fps=fps)
        agenda = self._eval_to_agenda(self._aggregate_eval(evals), fps)
        if isinstance(self.router, Router):
            self.router.video_context = {"source_fps": fps, "current_fps": fps,
                                         "frame_count": len(frames),
                                         "endpoint_span_seconds": (len(frames)-1)/fps}
        with self._timed("router"):
            self._count("router")
            plan = Router.validate_plan(
                self.router.schedule(agenda, experience=self.experience), agenda)
        after = self.router.cost_snapshot() if isinstance(self.router, Router) else None
        return {"agenda": list(agenda), "plan": list(plan), "evaluations": evals,
                "call_counts": dict(self.call_counts),
                "router_cost": ({name: after[name] - _router_before.get(name, 0)
                                 for name in after}
                                if after is not None and _router_before is not None else None),
                "infeasible": list(self.last_infeasible),
                "order_policy": self._order_policy_record(agenda, plan),
                "timing": {"stages": dict(self.timings)}}

    def restore_frames(self, frames, fps, *, work=None, initial_plan=None,
                       core_range=None, budget=None, plan_decider=None,
                       reference_frames=None) -> RestorationResult:
        """Run the closed loop on decoded BGR frames and return the result.

        Supply a separate work directory per invocation to collect the existing
        intermediate snapshots when save_intermediates is enabled.

        ``core_range`` marks the frames this call owns inside ``frames``; the
        rest is halo. ``initial_plan`` is a plan already produced for the whole
        shot (see :meth:`plan_shot`), which skips this call's diagnosis and
        planning so every window starts with the same plan. An empty shared
        plan leaves the frames unchanged. ``budget`` is the shot-wide allowance,
        deducted before each actual tool invocation; running out is reported as
        ``budget_exhausted``, not as a tool failure.

        ``reference_frames`` is the clean content of the same window, when the
        caller has one. It is handed to an Identifier that diagnoses *relative*
        degradation (see ``scripts/run/severity_proxy.py``) and ignored by the
        Qwen Identifier, which reads absolute evidence. A diagnostic agent with
        no such attribute simply does not receive it.
        """
        started = time.perf_counter()
        validate_frames(frames)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Input FPS must be positive and finite")
        previous = self._core_bounds
        self._core_bounds = _validate_core_range(core_range, len(frames))
        if reference_frames is not None:
            # The diagnosis below sees ``self._core(frames)``, so the reference
            # must be cut down to the same range. Handing over the halo-
            # inclusive window would score a core's luminance and noise against
            # a baseline measured over frames the window does not own -- and on
            # a window straddling the dataset's switch that baseline is a
            # mixture of two severities.
            start, end = self._core_bounds or (0, len(reference_frames))
            if len(reference_frames) != len(frames):
                raise ValueError(
                    f"reference has {len(reference_frames)} frames against "
                    f"{len(frames)} input frames; a clean reference must share "
                    "the clip's geometry")
            reference_frames = reference_frames[start:end]
        previous_reference = getattr(self.identifier, "reference", None)
        gave_reference = hasattr(self.identifier, "reference")
        if gave_reference:
            self.identifier.reference = reference_frames
        try:
            return self._restore_inner(frames, fps, work=work, initial_plan=initial_plan,
                                       started=started, budget=budget,
                                       plan_decider=plan_decider)
        finally:
            self._core_bounds = previous
            if gave_reference:
                self.identifier.reference = previous_reference

    def _restore_inner(self, frames, fps, *, work, initial_plan, started, budget=None,
                       plan_decider=None):
        if work is not None and self.cfg.get("inference", {}).get("save_intermediates", False):
            Path(work).mkdir(parents=True, exist_ok=True)
        self.timings = {}
        self._tool_calls = 0
        self._budget_exhausted = False
        self.call_counts = Counter()
        # Router counters before this window. The Router instance outlives the
        # window (it also served every earlier window, repair and case), so the
        # cost attributed here must be a delta, not its running total.
        _router_before = (self.router.cost_snapshot()
                          if isinstance(self.router, Router) else None)
        transitions = []
        stride = self.cfg["agents"]["identifier"].get("sample_stride", 8)
        core = self._core(frames)
        if isinstance(self.router, Router):
            self.router.video_context = {"source_fps": fps, "current_fps": fps,
                                         "frame_count": len(core),
                                         "endpoint_span_seconds": (len(core)-1)/fps}
        task_severities = {}
        if initial_plan is None:
            with self._timed("identifier_initial"):
                self._count("identifier")
                evals = guarded_agent_call(self, self.identifier.evaluate,
                                           core, sample_stride=stride, fps=fps)
            video_eval = self._aggregate_eval(evals)
            agenda = self._eval_to_agenda(video_eval, fps)
            levels = resolve_levels(self.cfg["agents"]["identifier"])
            task_severities = self._task_severities(video_eval, levels, agenda)
            reused, plan_context = None, None
            if plan_decider is not None:
                # Asked after the diagnosis, so the decision sees this window's
                # own evidence and never has to re-run the Identifier.
                reused = plan_decider({"agenda": list(agenda),
                                       "severities": dict(task_severities),
                                       "levels": list(levels),
                                       "core_range": self._core_bounds})
                # A decision object means "schedule, and tell the Router why";
                # None and a list keep their original meanings.
                from baseline.orchestrator.local_restoration.state_change import (
                    ScheduleRequest)
                if isinstance(reused, ScheduleRequest):
                    plan_context, reused = reused.context, None
            if reused is None:
                with self._timed("router"):
                    self._count("router")
                    self._count("router_schedule")
                    if plan_context is not None and isinstance(self.router, Router):
                        self.router.plan_context = plan_context
                    try:
                        plan = Router.validate_plan(
                            self.router.schedule(agenda, experience=self.experience), agenda)
                    finally:
                        if isinstance(self.router, Router):
                            self.router.plan_context = None
                order_policy = self._order_policy_record(agenda, plan)
                plan_source = "local"
            else:
                plan = _validate_reused_plan(reused, agenda)
                order_policy = {"policy": "state_change", "seed": None,
                                "changes_order_only": True, "agenda": list(agenda),
                                "planned_order": list(plan),
                                "policy_record": {"policy": "state_change"}}
                plan_source = "state_change"
        else:
            # The plan was made for the shot; per-window diagnosis is exactly
            # what the ``global`` scope removes, so it is not run and not
            # reported as if it had been.
            evals, agenda = [], []
            plan = _validate_shared_plan(initial_plan)
            self.last_infeasible = []
            order_policy = {"policy": "shared", "seed": None, "changes_order_only": True,
                            "agenda": [], "planned_order": list(plan),
                            "policy_record": {"policy": "shared"}}
            plan_source = "shared"
        planned = list(plan)
        current = frames
        completed, trials = [], []
        router_cfg = self.cfg["agents"]["router"]
        linear = router_cfg.get("execution_mode") == "linear"
        if linear:
            if any(router_cfg.get(key, False) for key in ("with_rollback", "with_reschedule", "with_retrieval")):
                raise ValueError("Linear P0 requires rollback/reschedule/retrieval disabled")
            current, completed, plan, trials = self._execute_linear(
                current, plan, stride, fps=fps, budget=budget)
        else:
            max_rounds = router_cfg.get("max_reflection_rounds", 5)
            if not isinstance(max_rounds, int) or max_rounds < 1:
                raise ValueError("max_reflection_rounds must be a positive integer")
            failed_cache = set()
            version = 0
            committed_per_task = Counter()
            blocked = []
            reflection_cfg = self.reflection_policy
            audit = self.audit
            streaks = Counter()
            round_trials = []
            retained_checks = evals
            history = []
            levels = resolve_levels(self.cfg["agents"]["identifier"])
            post_commit = reflection_cfg.get("post_commit", False)
            for round_idx in range(1, max_rounds + 1):
                if not plan:
                    break
                if round_trials and audit:
                    for prior in round_trials:
                        if prior.get("retained"):
                            if "lookahead" in prior:
                                history.append(prior["lookahead"]["parent_tool"])
                            history.append(prior["tool"])
                context = reflection_state(retained_checks, levels, history) if audit else None
                if self.early_stop and (budget is None or budget.available()):
                    forecast = self.reflection_experience.forecast(
                        context, plan, self._candidates,
                        failed_cache=failed_cache, version=version,
                        remaining=budget.report()["remaining"] if budget is not None else None,
                        task_for=self._deg_to_subtask if self.lookahead else None)
                    stop = None
                    if forecast["decision"] == "stop":
                        stop = {"reason": "predicted_low_gain", **forecast}
                    elif forecast["decision"] == "continue":
                        streaks.clear()
                    elif round_trials:
                        stop = stop_evidence(streaks, round_trials, plan, reflection_cfg)
                    if stop:
                        transitions.append({"round": round_idx - 1, "action": "early_stop",
                                            "frame_version": version, "pending": plan + blocked,
                                            "budget": budget.report() if budget is not None else None,
                                            **stop})
                        break
                first_trial = len(trials)
                previous_version = version
                task = plan[0]
                snapshot = [frame.copy() for frame in current]
                snapshot_record = self._save_round_snapshot(
                    work, round_idx, snapshot,
                    fps=self._output_fps(fps, len(frames), len(snapshot)), version=version)
                candidates = self._candidates(task)
                levels = resolve_levels(self.cfg["agents"]["identifier"])
                accepted = False
                last_candidate = None
                last_candidate_info = None
                if not candidates:
                    trials.append({"round": round_idx, "task": task, "status": "no_candidates"})
                if self.gate and not retained_checks and candidates and (budget is None or budget.available()):
                    with self._timed("identifier_lookahead_baseline"):
                        self._count("identifier")
                        retained_checks = guarded_agent_call(
                            self, self.identifier.evaluate, self._core(snapshot),
                            sample_stride=stride,
                            fps=self._output_fps(fps, len(frames), len(snapshot)))
                    context = reflection_state(retained_checks, levels, history)
                if self.cfg["agents"]["assessor"].get("type") in VIDEO_MOS_TYPES:
                    last_candidate, accepted, quality_trials = self._execute_quality_candidates(
                        snapshot, candidates, task, stride, round_idx, failed_cache, version,
                        fps=self._output_fps(fps, len(frames), len(snapshot)), work=work,
                        budget=budget, before_checks=retained_checks, original=frames, context=context)
                    trials.extend(quality_trials)
                    if accepted:
                        current = last_candidate
                        completed.append(task)
                        plan = plan[1:]
                        version += 1
                    elif last_candidate is not None:
                        fallback = next(t for t in quality_trials
                                        if t.get("recovery_candidate") or
                                        (not self.partial and t.get("rank") == 1))
                        last_candidate_info = {
                            "frames": last_candidate, "round": round_idx, "task": task,
                            "tool": fallback["tool"], "severity": fallback.get("severity"),
                            "assessor_band": (fallback.get("assessment") or {}).get("severity"),
                            "decision_source": fallback.get("decision_source"),
                        }
                else:
                    # Legacy IQA/linear gate: the Assessor's own band decides.
                    # Candidates are applied to the same snapshot, so their
                    # bands are comparable with each other and with the band the
                    # snapshot itself receives; see `_recovery_decision`.
                    accepted_level = levels[0]
                    for tool in candidates:
                        name = tool.tool_name
                        cache_key = (version, task, name)
                        trial = {"round": round_idx, "task": task, "tool": name}
                        if cache_key in failed_cache:
                            trials.append({**trial, "status": "cached_failure"})
                            continue
                        if budget is not None and not budget.available():
                            trials.append({**trial, "status": "budget_exhausted"})
                            self._budget_exhausted = True
                            break
                        if budget is not None:
                            budget.spend()
                        try:
                            # Tools may mutate inputs; every trial gets its own complete copy.
                            with self._timed("tool", trial):
                                output = self._run_tool(tool, snapshot, self._output_fps(fps, len(frames), len(snapshot)))
                            self._record_worker_cleanup(trial, tool)
                            self._validate_tool_output(tool, output, len(snapshot), fps=self._output_fps(fps, len(frames), len(snapshot)))
                            trial["output_fps"] = self._output_fps(fps, len(frames), len(output))
                            if audit:
                                self._save_candidate_frames(work, round_idx, task, name, output, trial)
                                self._audit_candidate(snapshot, output, trial)
                            with self._timed("assessor", trial):
                                self._count("assessor")
                                severity = guarded_agent_call(
                                    self, self.assessor.evaluate, self._core(output),
                                    sample_stride=stride, focus=task)
                            if task == "video_frame_interpolation":
                                with self._timed("identifier_verification", trial):
                                    self._count("identifier")
                                    checks = guarded_agent_call(
                                        self, self.identifier.evaluate, self._core(output),
                                        sample_stride=stride, fps=trial["output_fps"])
                                severity = self._verification_severity(checks, task)
                                trial["verification"] = "identifier"
                            if severity not in levels:
                                raise ValueError("Assessor returned an invalid severity")
                            # This branch gates on the Assessor's quality band unless the
                            # VFI recheck above replaced it. Record which, so a reader is
                            # never left guessing whose verdict `trial.severity` is.
                            trial.update(_decision_fields(
                                severity, verified=trial.get("verification") == "identifier"),
                                status="accepted" if severity == accepted_level else "rejected")
                            if severity == accepted_level:
                                current = output
                                accepted = True
                            elif (last_candidate_info is None
                                  or levels.index(severity) < levels.index(
                                      last_candidate_info["severity"])):
                                # Only records the least-bad candidate; whether it
                                # may replace the snapshot is decided against the
                                # snapshot below, not here.
                                last_candidate = output
                                last_candidate_info = {
                                    "frames": output, "round": round_idx, "task": task,
                                    "tool": name, "severity": severity,
                                    "assessor_band": getattr(self.assessor, "last_assessment", None),
                                    "decision_source": "identifier" if trial.get("verification")
                                    == "identifier" else "assessor_quality_band"}
                        except Exception as error:
                            self._record_worker_cleanup(trial, tool)
                            trial.update(status="error", error_type=type(error).__name__, error=str(error))
                        trials.append(trial)
                        if accepted:
                            completed.append(task)
                            plan = plan[1:]
                            version += 1
                            break
                        failed_cache.add(cache_key)
                # Every trial of this round was measured against the state that
                # this round started from, which is the pipeline's own input only
                # in round 1. The record lets the offline oracle attribute a
                # marginal effect to this round instead of to the whole run.
                round_trials = trials[first_trial:]
                for trial in round_trials:
                    trial.setdefault("round_before", snapshot_record)
                    if audit:
                        trial["version_before"] = previous_version
                        trial["retained"] = False
                        if "risk" in trial:
                            self._audit_severity(trial, retained_checks, levels, task)
                if self._budget_exhausted and not accepted and not (self.partial and last_candidate_info):
                    # No tool ran because the allowance was spent. Recording a
                    # rollback/recovery here would claim a comparison the run
                    # never made; the task simply stays pending.
                    transitions.append({"round": round_idx, "task": task,
                                        "action": "budget_exhausted"})
                    break
                if accepted:
                    if audit:
                        retained_checks = self._mark_retained(
                            round_trials, "accepted", version)
                    transitions.append({"round": round_idx, "task": task, "action": "accepted",
                                        "frame_count_before": len(snapshot),
                                        "fps_before": self._output_fps(fps, len(frames), len(snapshot)),
                                        "frame_count_after": len(current),
                                        "fps_after": self._output_fps(fps, len(frames), len(current))})
                    if post_commit or any(t.get("retained") and "lookahead" in t
                                          for t in round_trials):
                        plan, blocked, retained_checks = self._refresh_committed(
                            current, fps, len(frames), stride, task, plan, committed_per_task,
                            transitions, round_idx, version, completed, partial=False)
                    continue
                frames_before, fps_before = (len(snapshot),
                                             self._output_fps(fps, len(frames), len(snapshot)))
                # The candidate keeps the instrument that judged it; the baseline
                # is measured by the same instrument here, on the unchanged
                # snapshot, so the two numbers are comparable by construction.
                candidate = last_candidate_info
                if candidate is not None:
                    candidate["comparison_protocol"] = _comparison_protocol(
                        levels, source=candidate.get("decision_source") or "identifier")
                baseline_record = None
                if candidate is not None:
                    baseline_record = self._score_snapshot(
                        snapshot, task, stride,
                        fps_before, version, candidate.get("decision_source"))
                if baseline_record is not None:
                    baseline_record["comparison_protocol"] = (
                        _comparison_protocol(levels, source=baseline_record["decision_source"]))
                recover = _recovery_decision(candidate, baseline_record, router_cfg)
                if router_cfg.get("with_rollback", True):
                    if recover is not None:
                        current = recover["frames"]
                        version += 1
                        action = "recover_best"
                    else:
                        # Also the path taken when recovery was considered and
                        # refused: the reliable state is the snapshot.
                        current = snapshot
                        action = "rollback"
                elif last_candidate is not None:
                    current = last_candidate
                    version += 1
                    action = "keep_rejected"
                else:
                    action = "unchanged"
                # Only a recovery carries a candidate. Reporting `recovered` on a
                # plain rollback would suggest the output came from a tool.
                recovered = recover if action == "recover_best" else None
                transitions.append({"round": round_idx, "task": task, "action": action,
                                    "frame_count_before": frames_before, "fps_before": fps_before,
                                    "frame_count_after": len(current),
                                    "fps_after": self._output_fps(fps, len(frames), len(current)),
                                    "baseline": _recovery_record(
                                        baseline_record,
                                        score=_severity_index(baseline_record, levels),
                                        protocol=(baseline_record or {}).get("comparison_protocol"),
                                        frames=frames_before, fps=fps_before)["recovered"],
                                    **_recovery_record(
                                        recovered,
                                        score=_severity_index(recover, levels),
                                        protocol=(recover or {}).get("comparison_protocol"),
                                        frames=len(current) if recover else None,
                                        fps=(self._output_fps(fps, len(frames), len(current))
                                             if recover else None))})
                if audit and version != previous_version:
                    retained_checks = self._mark_retained(
                        round_trials, action, version, candidate["tool"])
                if recovered is not None and (post_commit or self.partial):
                    plan, blocked, retained_checks = self._refresh_committed(
                        current, fps, len(frames), stride, task, plan, committed_per_task,
                        transitions, round_idx, version, completed, partial=True)
                    continue
                if not router_cfg.get("with_reschedule", True):
                    break
                if isinstance(self.router, Router):
                    current_fps = self._output_fps(fps, len(frames), len(current))
                    frame_count = len(self._core(current))
                    self.router.video_context.update(current_fps=current_fps,
                                                     frame_count=frame_count)
                    if self._core_bounds is not None:
                        self.router.video_context["endpoint_span_seconds"] = (frame_count-1)/current_fps
                with self._timed("router"):
                    self._count("router")
                    self._count("router_reschedule")
                    old_feedback = getattr(self.router, "failure_feedback", False)
                    if isinstance(self.router, Router):
                        self.router.failure_feedback = reflection_cfg.get("failure_feedback", False)
                    try:
                        replanned = self.router.reschedule(
                            failed_subtask=task, prior_plan=list(plan),
                            experience=self.experience, failed_trials=trials)
                    finally:
                        if isinstance(self.router, Router):
                            self.router.failure_feedback = old_feedback
                replanned = Router.validate_plan(replanned, plan)
                if replanned == plan and router_cfg.get("with_rollback", True):
                    break  # All candidates already failed on this exact state.
                transitions.append({"round": round_idx, "task": task, "action": "rescheduled",
                                    "prior_plan": list(plan), "new_plan": list(replanned),
                                    "frame_count_before": frames_before, "fps_before": fps_before,
                                    "frame_count_after": len(current),
                                    "fps_after": self._output_fps(fps, len(frames), len(current))})
                plan = replanned
            # Capped tasks are still unresolved, even when the runnable plan is empty.
            plan.extend(blocked)
        input_fps = fps
        fps = self._output_fps(fps, len(frames), len(current))
        summary = {
            "execution_mode": "linear" if linear else "reflection",
            "quality_validated": False,
            "mode": "stub_agents" if any(self.cfg["agents"][a].get("type") == "stub"
                                          for a in ("identifier", "assessor")) else "model_agents",
            "status": "complete" if not plan else "incomplete",
            "initial_plan": planned, "plan_source": plan_source,
            "task_severities": task_severities,
            "core_range": list(self._core_bounds) if self._core_bounds else None,
            "completed_tasks": completed,
            # Detected above the trigger, refused as impossible for this input.
            # Empty is the normal case; a non-empty list is a diagnosis the
            # trigger accepted and the time axis ruled out.
            "infeasible_tasks": list(self.last_infeasible),
            "task_order": {**order_policy, "executed_order": list(completed)},
            "experience": ({"domain": self.experience.domain,
                            **self.experience.provenance}
                           if self.experience is not None else
                           {"domain": None, "kind": "disabled"}),
            "pending_tasks": plan, "trials": trials, "evaluations": evals,
            "frame_count": len(current), "fps": fps,
            "input_fps": input_fps, "input_frame_count": len(frames),
            "endpoint_span_seconds": (len(current)-1)/fps,
            "identifier_schema": self.cfg["agents"]["identifier"].get("schema", "legacy_image8"),
            "closed_loop_protocol": self.protocol,
            "protocol_resolution": dict(self.protocol_record),
            "state_transitions": transitions,
            "budget": budget.report() if budget is not None else None,
            "budget_exhausted": self._budget_exhausted,
            "call_counts": dict(self.call_counts),
            # Layered Router cost *for this window*: the delta between the
            # client counters now and when the window started. A caller that
            # wants a whole-shot number sums these; reading the Router's own
            # total once would credit this window with every earlier call.
            "router_cost": ({name: after[name] - _router_before.get(name, 0)
                             for name in after}
                            if (after := (self.router.cost_snapshot()
                                          if isinstance(self.router, Router) else None))
                            is not None and _router_before is not None else None),
            "timing": {"total_seconds": time.perf_counter()-started, "stages": dict(self.timings),
                       "includes_lazy_model_load": True, "clock": "wall_perf_counter"},
        }
        if self.gate or self.early_stop:
            summary["reflection_decisions"] = {
                "risk_rejections": sum(bool(t.get("risk_rejections")) for t in trials),
                "lookahead_calls": sum("lookahead" in t for t in trials),
                "early_stops": sum(t["action"] == "early_stop" for t in transitions),
                "recoveries": sum(t["action"] == "recover_best" for t in transitions)}
        if self._core_bounds is not None or self.lookahead:
            summary["tool_calls"] = self._tool_calls
        return RestorationResult(frames=current, fps=fps, summary=summary)

    def _acceptance_mode(self):
        """Which agent's verdict decides acceptance.

        ``identifier`` is the formal path: the Identifier re-checks the target
        degradation on the tool's output and the Assessor only ranks candidates.
        ``assessor`` is the legacy compatibility mode, kept because existing
        reports were produced under it and a comparison must be able to
        reproduce them. It is never the default.
        """
        cfg = self.cfg["agents"]["router"]
        mode = cfg.get("acceptance", self.cfg["agents"]["assessor"].get("acceptance", "identifier"))
        if mode not in ("identifier", "assessor"):
            raise ValueError(f"acceptance must be 'identifier' or 'assessor', got {mode!r}")
        return mode

    def _resolve_protocol(self):
        """Whether this run reports the paper's algorithm or the local extensions.

        ``paper_strict`` runs only what Algorithm 1 specifies: the Assessor
        ranks, the Identifier verifies the single selected candidate, and a
        failed round rolls back to the snapshot. ``engineering`` keeps the local
        extensions -- verify in rank order until one passes, and recover a
        rejected candidate that is strictly better on the same instrument.

        The distinction exists because the two produce different numbers and
        must not share a report: a gain obtained by an extension is not evidence
        about the paper's method. Validation lives in ``protocol_policy`` so the
        run report resolves the same values instead of normalising on its own,
        and an impossible combination fails at construction.
        """
        router_cfg = self.cfg["agents"]["router"]
        resolved = resolve_protocol(router_cfg, acceptance=self._acceptance_mode(),
                                    assessor_cfg=self.cfg["agents"]["assessor"])
        # Write the resolved values back: ``run()`` reads these keys, and the
        # report must not disagree with the switches that actually ran.
        router_cfg["execution_mode"] = resolved["execution_mode"]
        router_cfg["with_rollback"] = resolved["with_rollback"]
        router_cfg["with_reschedule"] = resolved["with_reschedule"]
        router_cfg["rollback_recovers_best"] = resolved["rollback_recovers_best"]
        return resolved

    def _audit_candidate(self, snapshot, output, trial, *, original=None):
        from .reflection.risk import measure

        with self._timed("risk_audit", trial):
            try:
                trial["risk"] = measure(self._core(snapshot), self._core(output))
            except Exception as exc:
                trial["risk"] = {"status": "measurement_error", "reason": str(exc)}
            if self.gate:
                limits = self.reflection_policy["risk_limits"]
                if self.reflection_policy.get("adaptive_limits"):
                    limits = self.reflection_experience.limits(trial.get("reflection_state"), trial, limits)
                    trial["effective_limits"] = limits
                trial["risk_rejections"] = rejection_reasons(trial["risk"], limits)
            limits = self.reflection_policy.get("cumulative_limits")
            if limits:
                try:
                    trial["cumulative_risk"] = measure(self._core(original), self._core(output))
                except Exception as exc:
                    trial["cumulative_risk"] = {"status": "measurement_error", "reason": str(exc)}
                trial["risk_rejections"].extend(
                    "cumulative_" + key for key in rejection_reasons(trial["cumulative_risk"], limits))

    def _audit_severity(self, trial, before, levels, task):
        from .reflection.risk import severity_changes

        try:
            trial["risk"].update(severity_changes(
                before, trial.get("verification_evaluations", []), levels,
                task, self._deg_to_subtask))
        except (ValueError, KeyError, TypeError) as exc:
            trial["risk"]["diagnosis_error"] = str(exc)

    @staticmethod
    def _mark_retained(trials, action, version, tool=None):
        has_selection = any(t.get("recovery_candidate") for t in trials)
        for trial in trials:
            accepted = action == "accepted" and trial.get("status") == "accepted"
            recovered = (tool is not None and trial.get("tool") == tool
                         and "risk" in trial and not trial.get("risk_rejections")
                         and (not has_selection or trial.get("recovery_candidate")))
            if accepted or recovered:
                trial.update(retained=True, retained_action=action, version_after=version)
                return trial.get("verification_evaluations", [])
        return []

    def _refresh_committed(self, frames, fps, input_count, stride, task, plan, counts,
                           transitions, round_idx, version, completed, *, partial):
        """Only replan from a committed version. A partial gain leaves its task open."""
        counts[task] += 1
        core = self._core(frames)
        current_fps = self._output_fps(fps, input_count, len(frames))
        with self._timed("identifier_post_commit"):
            self._count("identifier")
            checks = guarded_agent_call(self, self.identifier.evaluate, core,
                                        sample_stride=stride, fps=current_fps)
        diagnosis = self._aggregate_eval(checks)
        residual = self._eval_to_agenda(diagnosis, current_fps)
        if partial and task not in residual:
            residual.append(task)
        cap = self.reflection_policy.get("max_task_commits", 1)
        blocked = [name for name in residual if counts[name] >= cap]
        runnable = [name for name in residual if name not in blocked]
        if runnable and isinstance(self.router, Router):
            self.router.video_context.update(current_fps=current_fps, frame_count=len(core),
                                             endpoint_span_seconds=(len(core) - 1) / current_fps)
            with self._timed("router"):
                self._count("router")
                self._count("router_schedule")
                updated = Router.validate_plan(
                    self.router.schedule(runnable, experience=self.experience), runnable)
        else:
            updated = [name for name in plan if name in runnable]
            updated.extend(name for name in runnable if name not in updated)
        transitions.append({"round": round_idx, "action": "post_commit_replan",
                            "frame_version": version, "partial": partial, "completed": list(completed),
                            "previous_pending": list(plan), "pending": updated + blocked,
                            "blocked_by_commit_cap": blocked,
                            "removed": [x for x in plan if x not in residual],
                            "added": [x for x in residual if x not in plan],
                            "identifier_evidence": diagnosis})
        return updated, blocked, checks

    def _save_round_snapshot(self, work, round_idx, snapshot, *, fps, version):
        """Persist the round's input so a marginal GT effect has a base.

        ``round_N_before.npz`` used to be written with no record of what it was.
        The offline oracle assumed a trial's before-state was the pipeline's
        *original* input, which is only true in round 1: once a round changes the
        frame count or FPS, an intermediate state is a different video, and a
        delta against the original input charges this tool for earlier rounds.
        The record pins path, digest, geometry and state version.
        """
        if work is None or not self.cfg.get("inference", {}).get("save_intermediates", False):
            return None
        try:
            work = Path(work)
            path = work / f"round_{round_idx}_before.npz"
            np.savez_compressed(path, frames=np.stack(snapshot).astype(np.uint8))
            return {"path": path.name, "role": "round_input",
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "frame_count": len(snapshot), "shape": list(snapshot[0].shape),
                    "fps": float(fps), "state_version": version, "dtype": "uint8"}
        except Exception as error:
            return {"error": f"{type(error).__name__}: {error}"}

    def _save_candidate_frames(self, work, round_idx, task, tool_name, output, trial):
        """Persist a tool's own output so the offline oracle can score it.

        ``save_intermediates`` used to write only ``round_N_before.npz`` -- the
        round's *input*. A candidate's frames were therefore never recoverable,
        and per-trial GT stayed unavailable no matter which flag was set. The
        record carries a sha256 of the file: a per-trial number read from a file
        edited after the run would be a fabricated measurement, not a stale one.
        """
        if work is None or not self.cfg.get("inference", {}).get("save_intermediates", False):
            return None
        try:
            work = Path(work)
            directory = work / "candidates"
            directory.mkdir(parents=True, exist_ok=True)
            if "lookahead" in trial:
                directory = directory / "lookahead"
                directory.mkdir(exist_ok=True)
            path = directory / f"round_{round_idx}_{_slug(task)}_{_slug(tool_name)}.npz"
            np.savez_compressed(path, frames=np.stack(output).astype(np.uint8))
            record = {"path": str(path.relative_to(work)),
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "frame_count": len(output), "dtype": "uint8"}
            trial["candidate_frames"] = record
            return record
        except Exception as error:
            # A disk failure must not turn a scored trial into an error. It is
            # recorded so the oracle reports "unavailable" with a reason.
            trial["candidate_frames"] = {"error": f"{type(error).__name__}: {error}"}
            return None

    def _execute_quality_candidates(self, snapshot, candidates, task, stride, round_idx,
                                    failed_cache, version, fps=None, work=None, budget=None,
                                    before_checks=None, original=None, context=None):
        """Paper Algorithm 1: rank with Assessor, then verify with Identifier.

        Every scored candidate is verified in rank order until one is accepted.
        Verifying only the top-scoring candidate threw away the others whenever
        the Assessor's favourite failed: the second choice may have been the one
        that actually removed the degradation, and the Assessor is a
        no-reference quality proxy that never sees the target degradation.

        A verification that raises is *not* an acceptance. The candidate is left
        unaccepted and the next one is tried, so a serving failure degrades to
        "keep looking" rather than to "accept something unverified".

        ``protocol="paper_strict"`` narrows the walk to the single selected
        candidate, which is what Algorithm 1 specifies. Rank-order verification
        is a local extension and is reported under ``engineering`` only.
        """
        mode = self._acceptance_mode()
        # Under paper_strict the Aa->Ai selection is one shot on this state. A
        # cached failure from an earlier round must not remove the top-ranked
        # candidate and silently promote the next one -- that is a different
        # selection rule wearing the same label.
        cache = failed_cache if self.protocol != "paper_strict" else set()
        trials, scored = [], []
        for tool in candidates:
            key = (version, task, tool.tool_name)
            trial = {"round": round_idx, "task": task, "tool": tool.tool_name}
            if key in cache:
                trials.append({**trial, "status": "cached_failure"})
                continue
            if budget is not None and not budget.available():
                # No call is made, so nothing is spent and nothing is cached:
                # an accounting stop must not look like a tool failure later.
                trials.append({**trial, "status": "budget_exhausted"})
                self._budget_exhausted = True
                break
            if budget is not None:
                budget.spend()
            try:
                with self._timed("tool", trial):
                    output = self._run_tool(tool, snapshot, fps)
                self._record_worker_cleanup(trial, tool)
                self._validate_tool_output(tool, output, len(snapshot), fps=fps)
                if fps is not None:
                    trial["input_fps"] = fps
                    trial["output_fps"] = self._output_fps(fps, len(snapshot), len(output))
                # Persist before Aa sees it: a candidate must survive a scoring
                # failure, or the oracle reports "not recorded" for a tool that
                # did produce output.
                self._save_candidate_frames(work, round_idx, task, tool.tool_name,
                                            output, trial)
                if self.audit:
                    trial["reflection_state"] = context
                    self._audit_candidate(snapshot, output, trial, original=original)
                with self._timed("assessor", trial):
                    self._count("assessor")
                    assessment = guarded_agent_call(self, self.assessor.assess,
                                                    self._core(output), focus=task)
                score = assessment["raw_score"]
                if isinstance(score, bool) or not isinstance(score, (int, float)) or not np.isfinite(score):
                    raise ValueError("Invalid assessor MOS")
                trial.update(assessment=assessment, status="scored")
                scored.append((score, output, trial))
            except Exception as error:
                # A failing worker still tore down its own process group; keeping
                # that record is how an OOM is later told apart from a leak.
                self._record_worker_cleanup(trial, tool)
                trial.update(status="error", error_type=type(error).__name__, error=str(error))
                cache.add(key)
            trials.append(trial)
        if not scored:
            return None, False, trials
        levels = resolve_levels(self.cfg["agents"]["identifier"])
        accepted_level = levels[0]
        # Rank once, then walk the ranking. Ties are broken by candidate order,
        # which is the registry order, so the outcome does not depend on dict
        # iteration inside the scorer.
        ranked = sorted(scored, key=lambda row: row[0], reverse=True)
        if self.protocol == "paper_strict":
            # Algorithm 1 verifies only the selected candidate. The rest stay in
            # the trial list as scored evidence, without a rank.
            ranked = ranked[:1]
        best, accepted = None, False
        deferred = []
        for rank, (_, output, trial) in enumerate(ranked, 1):
            trial["rank"] = rank
            if mode == "assessor":
                # Legacy: the Aa band alone gates acceptance. Explicitly marked
                # so it can never be read as an Identifier verdict.
                severity = (trial.get("assessment") or {}).get("severity")
                if severity not in levels:
                    trial.update(status="assessment_error",
                                 error="Assessor band missing from a scored trial")
                    continue
                accepted = severity == accepted_level
                if accepted:
                    trial["selected"] = True
                    best = output
                trial.update(_decision_fields(severity, verified=False),
                             status="accepted" if accepted else "rejected")
                if accepted:
                    break
                continue
            trial["selected"] = True
            try:
                timing = {"fps": trial["output_fps"]} if fps is not None else {}
                with self._timed("identifier_verification", trial):
                    self._count("identifier")
                    checks = guarded_agent_call(
                        self, self.identifier.evaluate, self._core(output),
                        sample_stride=stride, **timing)
                severity = self._verification_severity(checks, task)
                if self.gate and not trial["risk_rejections"]:
                    changes = diagnose_effects(before_checks, checks, levels, task,
                                               self._deg_to_subtask)
                    trial["effects"] = changes
                    if changes["reason"]:
                        trial["risk_rejections"].append(changes["reason"])
                    elif changes["worsened"]:
                        # Never commit this intermediate via either acceptance or recovery.
                        trial["risk_rejections"].append("side_effect")
                        if self.lookahead:
                            deferred.append((output, trial))
                accepted = severity == accepted_level and not trial.get("risk_rejections")
                trial.update(verification="identifier",
                             verification_evaluations=checks,
                             **_decision_fields(severity, verified=True),
                             status="accepted" if accepted else "rejected")
            except Exception as error:
                # Fail closed: an unverified candidate is not an accepted one.
                accepted = False
                trial.update(status="verification_error",
                             error_type=type(error).__name__, error=str(error))
            if accepted:
                best = output
                break
            # This candidate lost the selection; it stays in the trial list as
            # evidence, but does not keep the `selected` flag.
            trial["selected"] = False
        if accepted:
            best_trial = next(row[2] for row in scored if row[1] is best)
            best_trial["selected"] = True
        else:
            # Nothing passed. Cache the candidates that were actually verified as
            # failures, so the same tools are not re-run against an unchanged
            # state. Under paper_strict the unverified candidates were never
            # tried and must stay available to a later round.
            attempted = [row for row in scored
                         if row[2].get("status") in ("rejected", "verification_error",
                                                     "assessment_error")]
            cache.update((version, task, row[2]["tool"]) for row in attempted)
            if deferred:
                branch = select_repair(deferred, self._candidates, self._deg_to_subtask,
                                       self.reflection_policy, self.reflection_experience)
                if branch is not None:
                    intermediate, parent, repair_task, repair_tool = branch
                    if budget is not None and not budget.available():
                        parent["lookahead_skip"] = "budget_exhausted"
                        self._budget_exhausted = True
                    else:
                        output, attempt = self._try_lookahead(
                            snapshot, before_checks, intermediate, parent, repair_task,
                            repair_tool, stride, levels, fps, work, budget, original)
                        trials.append(attempt)
                        if attempt["status"] == "accepted":
                            return output, True, trials
                        if attempt["status"] == "rejected" and not attempt.get("risk_rejections"):
                            ranked.append((attempt["assessment"]["raw_score"], output, attempt))
            if self.partial:
                fallback = choose_partial(ranked, levels)
            else:
                _, frames, trial = ranked[0]
                fallback = None if trial.get("risk_rejections") else (frames, trial)
            if fallback is not None:
                best, fallback_trial = fallback
                if self.partial:
                    fallback_trial["recovery_candidate"] = True
        return best, accepted, trials

    def _try_lookahead(self, snapshot, before_checks, intermediate, parent, repair_task,
                       tool, stride, levels, fps, work, budget, original):
        """A single speculative call. All evidence is relative to the uncommitted round."""
        task = parent["task"]
        trial = {"round": parent["round"], "task": task, "tool": tool.tool_name,
                 "reflection_state": parent.get("reflection_state"),
                 "lookahead": {"parent_tool": parent["tool"], "parent_rank": parent["rank"],
                               "repair_task": repair_task},
                 "input_fps": fps, "output_fps": fps, "selected": False}
        if budget is not None:
            budget.spend()
        try:
            with self._timed("tool", trial):
                output = self._run_tool(tool, intermediate, fps)
            self._record_worker_cleanup(trial, tool)
            self._validate_tool_output(tool, output, len(intermediate), fps=fps)
            if len(output) != len(snapshot) or output[0].shape != snapshot[0].shape:
                raise ValueError("lookahead requires unchanged frame count and resolution")
            self._save_candidate_frames(work, parent["round"], task, tool.tool_name, output, trial)
            self._audit_candidate(snapshot, output, trial, original=original)
            reasons = trial["risk_rejections"]
            with self._timed("assessor", trial):
                self._count("assessor")
                assessment = guarded_agent_call(self, self.assessor.assess,
                                                self._core(output), focus=task)
            score = assessment["raw_score"]
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
                raise ValueError("Invalid assessor MOS")
            trial["assessment"] = assessment
            with self._timed("identifier_verification", trial):
                self._count("identifier")
                checks = guarded_agent_call(self, self.identifier.evaluate,
                                            self._core(output), sample_stride=stride, fps=fps)
            severity = self._verification_severity(checks, task)
            changes = diagnose_effects(before_checks, checks, levels, task, self._deg_to_subtask)
            if changes["reason"]:
                reasons.append(changes["reason"])
            if changes["worsened"]:
                reasons.append("side_effect")
            if levels.index(severity) > levels.index(parent["severity"]):
                reasons.append("lost_target_gain")
            accepted = severity == levels[0] and not reasons
            trial.update(verification="identifier", verification_evaluations=checks,
                         effects=changes, risk_rejections=reasons, selected=accepted,
                         status="accepted" if accepted else "rejected",
                         **_decision_fields(severity, verified=True))
            return output, trial
        except Exception as exc:
            self._record_worker_cleanup(trial, tool)
            trial.update(status="error", error_type=type(exc).__name__, error=str(exc))
            return None, trial

    def _execute_linear(self, frames, plan, stride, fps=None, budget=None):
        current, completed, failed, trials = frames, [], [], []
        for index, task in enumerate(plan, 1):
            candidates = self._candidates(task)
            executed = False
            if not candidates:
                trials.append({"round": index, "task": task, "status": "no_candidates"})
            for tool in candidates:
                trial = {"round": index, "task": task, "tool": tool.tool_name}
                if hasattr(tool, "availability"):
                    report = tool.availability()
                    trial["availability"] = report
                    if report["status"] == "unavailable":
                        trials.append({**trial, "status": "unavailable"})
                        continue
                if budget is not None and not budget.available():
                    trials.append({**trial, "status": "budget_exhausted"})
                    self._budget_exhausted = True
                    break
                if budget is not None:
                    budget.spend()
                try:
                    with self._timed("tool", trial):
                        output = self._run_tool(tool, current, fps)
                    self._record_worker_cleanup(trial, tool)
                    self._validate_tool_output(tool, output, len(current), fps=fps)
                    if fps is not None:
                        trial["input_fps"] = fps
                        fps = self._output_fps(fps, len(current), len(output))
                        trial["output_fps"] = fps
                except Exception as error:
                    self._record_worker_cleanup(trial, tool)
                    trials.append({**trial, "status": "error", "error_type": type(error).__name__, "error": str(error)})
                    continue
                current = output
                executed = True
                completed.append(task)
                trial["status"] = "executed"
                try:
                    with self._timed("assessor", trial):
                        self._count("assessor")
                        severity = guarded_agent_call(
                            self, self.assessor.evaluate, self._core(current),
                            sample_stride=stride, focus=task)
                    if severity not in self.cfg["agents"]["identifier"].get("severity_levels", LEVELS):
                        raise ValueError("Invalid assessor severity")
                    # Linear P0 runs without an Identifier, so the Assessor is the
                    # only voice here. Saying so explicitly keeps it out of any
                    # comparison that treats this field as an Identifier verdict.
                    trial.update(_decision_fields(severity, verified=False))
                    trial["assessment"] = getattr(self.assessor, "last_assessment", None)
                except Exception as error:
                    trial.update(status="assessment_error", error_type=type(error).__name__)
                    failed.append(task)
                trials.append(trial)
                break
            if not executed:
                failed.append(task)
        return current, completed, failed, trials

    def _score_snapshot(self, snapshot, task, stride, fps, version, source):
        """Measure the round's input on the instrument that judged the candidate.

        ``source`` is the candidate's own ``decision_source``. Measuring the
        baseline with a *different* agent would produce two numbers that look
        comparable and are not, which is exactly the failure mode
        :func:`_recovery_decision` exists to prevent. So the instrument is not
        chosen here -- it is inherited from the candidate.

        Only called after a round produced no acceptance, so it costs one extra
        evaluation on a failed round and none otherwise. A failure returns
        ``None``; comparing a candidate against an *unknown* baseline would let
        the candidate through on the strength of a failure, so the caller treats
        ``None`` as "keep the snapshot".
        """
        if not self.cfg["agents"]["router"].get("rollback_recovers_best", True):
            return None
        try:
            with self._timed("recovery_baseline"):
                if source == "assessor_quality_band":
                    if self.cfg["agents"]["assessor"].get("type") in VIDEO_MOS_TYPES:
                        self._count("assessor")
                        assessment = guarded_agent_call(
                            self, self.assessor.assess, self._core(snapshot), focus=task)
                        return {"severity": assessment.get("severity"),
                                "assessor_band": assessment.get("severity"),
                                "assessor_raw": assessment.get("raw_score"),
                                "decision_source": "assessor_quality_band",
                                "round": None, "task": task, "tool": None}
                    # Legacy path: the candidate's level was the return value of
                    # ``evaluate``, so the baseline must come from the same call
                    # and not from whatever ``last_assessment`` happens to hold.
                    self._count("assessor")
                    severity = guarded_agent_call(
                        self, self.assessor.evaluate, self._core(snapshot),
                        sample_stride=stride, focus=task)
                    return {"severity": severity, "assessor_band": severity,
                            "decision_source": "assessor_quality_band",
                            "round": None, "task": task, "tool": None}
                self._count("identifier")
                checks = guarded_agent_call(
                    self, self.identifier.evaluate, self._core(snapshot),
                    sample_stride=stride, fps=fps)
                return {"severity": self._verification_severity(checks, task),
                        "decision_source": "identifier",
                        "round": None, "task": task, "tool": None}
        except Exception:
            # Deliberately swallowed: a baseline that cannot be measured must not
            # turn an already-failed round into an error.
            return None

    def _task_severities(self, video_eval, levels, agenda):
        """Highest severity per routed task, in agenda order.

        Two degradations can map to one task (``blur`` and ``motion blur`` both
        become motion deblurring); the task is as severe as its worst vote.
        Only routed tasks appear, so a decision can never compare a level for
        work this window did not trigger.
        """
        ranks = {}
        for degradation, severity in video_eval:
            task = self._deg_to_subtask(degradation)
            rank = levels.index(severity)
            if task not in ranks or rank > ranks[task]:
                ranks[task] = rank
        return {task: levels[ranks[task]] for task in agenda if task in ranks}

    def _eval_to_agenda(self, video_eval, fps=None):
        """Detected degradations that pass the trigger, minus impossible ones.

        Two independent filters, and they must not be confused:

        * the *trigger* threshold, which is policy -- how severe a diagnosis has
          to be before it is worth routing;
        * the *feasibility* check, which is physics -- whether the task can
          exist for this input at all.

        Frame interpolation on a clip already at the reference frame rate is the
        case that forced the distinction: with ``trigger_level: low`` a
        ``low frame rate`` vote of one level is enough to route, and the
        interpolator then multiplies the frame count (16 -> 121 at the
        configured ``n_interp``), which fails the strict alignment check against
        GT. That is not a threshold decision, so it must not be reported as one
        and must not be fixed by raising the threshold back up.

        ``fps`` is the *source* FPS. ``None`` disables the feasibility check
        because the answer depends on it; callers that do not know the source
        rate get the threshold-only behaviour.
        """
        levels, threshold = _trigger_threshold(self.cfg["agents"]["identifier"],
                                               self.cfg["agents"]["router"])
        detected = [self._deg_to_subtask(deg) for deg, severity in video_eval
                    if levels.index(severity) >= threshold]
        feasible, infeasible = [], []
        for task in dict.fromkeys(detected):
            reason = self._infeasible_reason(task, fps)
            if self.cfg.get("inference", {}).get("preserve_geometry") and task in (
                    "super-resolution", "frame interpolation", "frame_interpolation",
                    "video_frame_interpolation", "video_super_resolution", "super_resolution"):
                reason = "same_geometry_protocol"
            (infeasible.append({"task": task, "reason": reason}) if reason
             else feasible.append(task))
        self.last_infeasible = infeasible
        return feasible

    def _infeasible_reason(self, task, fps):
        """Why ``task`` cannot be applied to this input, or ``None``.

        Only rules that hold without looking at the picture belong here. "The
        tool would probably not help" is a quality judgement and stays out; the
        frame-interpolation rule is a statement about the time axis, which the
        source FPS settles before any tool runs.
        """
        if task != "video_frame_interpolation" or fps is None:
            return None
        reference = self.cfg["agents"]["identifier"].get("reference_fps", 24.0)
        if not isinstance(fps, (int, float)) or isinstance(fps, bool) or not math.isfinite(fps):
            return None
        if fps >= reference:
            return (f"source FPS {fps:g} is already at or above the {reference:g} FPS "
                    "reference; there is no low-frame-rate degradation to interpolate, "
                    "and interpolation would change the frame count")
        return None

    def _candidates(self, task):
        video_tasks = {"denoising": "video_denoising", "motion deblurring": "video_deblurring",
                       "super-resolution": "video_super_resolution", "dehazing": "video_dehazing",
                       "deraining": "video_deraining", "brightening": "low_light_enhancement"}
        if self.cfg["agents"]["identifier"].get("schema") == "video8":
            target = video_tasks.get(task, task)
            if target in self.toolbox:
                return self.toolbox[target]
        return self.toolbox.get(task, [])

    @staticmethod
    def _validate_tool_output(tool, frames, input_count, fps=None):
        counter = getattr(tool, "expected_frame_count", None)
        kwargs = {"fps": fps} if callable(counter) and "fps" in inspect.signature(counter).parameters else {}
        expected = counter(input_count, **kwargs) if callable(counter) else input_count
        validate_frames(frames, expected_count=expected)

    def _run_tool(self, tool, frames, fps):
        # Legacy/injected image tools only accept frames; local video tools accept FPS.
        kwargs = {"fps": fps} if fps is not None and "fps" in inspect.signature(tool.run).parameters else {}
        inputs = [frame.copy() for frame in frames]
        if self._core_bounds is not None or self.lookahead:
            self._tool_calls += 1
        output = tool.run(inputs, **kwargs)
        if self.cfg.get("inference", {}).get("preserve_geometry") or (
                self._core_bounds is not None and self.cfg.get("orchestrator", {}).get("type") == "local_restoration"):
            try:
                validate_frames(output, expected_count=len(frames))
                if output[0].shape != frames[0].shape:
                    raise ValueError("resolution changed")
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{tool.tool_name}: expected {len(frames)} frames "
                                 f"{frames[0].shape} uint8, invalid tool geometry: {exc}") from exc
        return output

    @staticmethod
    def _record_worker_cleanup(trial, tool):
        """Attach the tool worker's teardown evidence to the trial.

        Tools that run in-process (or are injected fakes) have no cleanup record;
        leaving the key absent is more honest than recording a fake confirmation.
        """
        cleanup = getattr(tool, "last_cleanup", None)
        if isinstance(cleanup, dict):
            trial["worker_cleanup"] = cleanup

    def _verification_severity(self, checks, task):
        levels = self.cfg["agents"]["identifier"].get("severity_levels", LEVELS)
        focused = [[level for degradation, level in check if self._deg_to_subtask(degradation) == task]
                   for check in checks]
        if not focused or any(not values or any(value not in levels for value in values) for values in focused):
            raise ValueError("Identifier must recheck the target degradation on every sampled frame")
        return max((value for values in focused for value in values), key=levels.index)

    @staticmethod
    def _output_fps(input_fps, input_count, output_count):
        if input_count == output_count:
            return input_fps
        if input_count < 2 or output_count < 2:
            raise ValueError("Cannot preserve endpoint timing with fewer than two frames")
        return input_fps * (output_count - 1) / (input_count - 1)

    @staticmethod
    def _deg_to_subtask(deg):
        return {
            "noise": "denoising", "motion blur": "motion deblurring",
            "defocus blur": "defocus deblurring", "haze": "dehazing",
            "rain": "deraining", "dark": "brightening",
            "jpeg compression artifact": "jpeg compression artifact removal",
            "low resolution": "super-resolution",
            "blur": "motion deblurring", "compression": "video_decompression",
            "low frame rate": "video_frame_interpolation",
        }[deg]

    def _aggregate_eval(self, per_frame):
        """Vote degradations across sampled frames; keep every detected one.

        The aggregator answers "which degradations did the Identifier report as
        present", and nothing else. Whether a present degradation is severe
        enough to route is the *trigger* threshold's decision, applied later in
        :meth:`_eval_to_agenda`. Dropping ``low`` votes here as well is why
        lowering the trigger threshold alone would not have routed anything: the
        vote never reached the agenda to be judged.

        Only the lowest level is excluded, because it means the degradation is
        absent and an absent category must not appear on the agenda.
        """
        levels = resolve_levels(self.cfg["agents"]["identifier"])
        ranks = {level: i for i, level in enumerate(levels)}
        absent = 0
        votes, worst = Counter(), {}
        for evaluation in per_frame:
            seen = set()
            for degradation, severity in evaluation:
                self._deg_to_subtask(degradation)
                if severity not in ranks:
                    raise ValueError(f"Unknown severity: {severity}")
                if ranks[severity] <= absent:
                    continue
                if degradation not in seen:
                    votes[degradation] += 1
                    seen.add(degradation)
                if degradation not in worst or ranks[severity] > ranks[worst[degradation]]:
                    worst[degradation] = severity
        return [(deg, worst[deg]) for deg, count in votes.items() if count >= 0.3 * len(per_frame)]
