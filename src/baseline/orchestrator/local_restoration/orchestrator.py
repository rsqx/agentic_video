"""Run the restoration loop on windows of one shot and stitch their cores."""
from bisect import bisect_left
from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
import time

from baseline.media import read_media, write_frames
from baseline.video_io import validate_frames, write_video

from baseline.orchestrator.budget import ToolBudget
from baseline.orchestrator.local_restoration.seams import SeamProbe
from baseline.orchestrator.local_restoration.state_change import ShotStateTracker

from .windows import plan_shots, plan_windows, validate_settings

# The Router's layered cost counters, in the order a report should read them.
# Named here so an offline run can report zeros for exactly these keys instead
# of an empty dict that reads as "not recorded".
ROUTER_COST_KEYS = ("schedule_calls", "reschedule_calls", "backend_calls",
                    "http_attempts", "model_turns", "usage_responses",
                    "prompt_tokens", "completion_tokens")


class LocalRestorationOrchestrator:
    """The same loop, run on shot-local windows, stitched into one clip."""

    # The baseline loop runs the whole clip as one unit and takes no shot map.
    supports_shot_boundaries = True

    def __init__(self, config, **components):
        self.cfg = deepcopy(config)
        self.settings = validate_settings(config.get("orchestrator", {}))
        # Imported here, not at module import: the baseline path must not pay for
        # this package, and the package must not own the loop's definition.
        from baseline.orchestrator.loop import ThreeAgentLoop
        self.loop = ThreeAgentLoop(config, **components)
        pair_path = self.settings["state_change"].get("paired_experience_path")
        self.paired_experience = None
        if pair_path is not None:
            from baseline.orchestrator.experience import PairedOrderExperience
            self.paired_experience = PairedOrderExperience(pair_path)
        self.last_summary = None
        self.windows = []
        self.severity_reach = None
        if self.settings["planning_scope"] == "state_change":
            from baseline.agents.identifier import resolve_levels
            from baseline.orchestrator.loop import _trigger_threshold
            from .windows import severity_reachability
            levels = resolve_levels(self.cfg["agents"]["identifier"])
            _levels, threshold = _trigger_threshold(self.cfg["agents"]["identifier"],
                                                    self.cfg["agents"]["router"])
            rule = self.settings["state_change"]
            self.severity_reach = severity_reachability(
                levels, trigger_level=levels[threshold],
                severity_delta=rule["severity_delta"],
                severity_direction=rule["severity_direction"])

    def close(self):
        self.loop.close()

    def _assessor_quality(self, frames):
        self.loop._count("assessor")
        assessment = self.loop.assessor.assess([frame.copy() for frame in frames], focus="")
        quality = assessment.get("quality_0_100") if isinstance(assessment, dict) else None
        if (isinstance(quality, bool) or not isinstance(quality, (int, float))
                or not math.isfinite(quality)):
            raise ValueError("coordination requires a finite Assessor quality_0_100")
        return float(quality)

    @staticmethod
    def _repair_plan(left, right):
        return list(dict.fromkeys([*left["initial_plan"], *right["initial_plan"]]))

    def _coordinate(self, frames, stitched, windows, shots, budget, fps, work,
                    trials, transitions, calls, pending_repairs,
                    router_cost=None):
        if router_cost is None:
            router_cost = {}
        settings = self.settings["coordination"]
        records = []
        if not settings["enabled"]:
            return records

        boundaries = defaultdict(list)
        for left, right in zip(windows, windows[1:]):
            if left["shot"] == right["shot"] and left["core_end"] == right["core_start"]:
                boundaries[left["shot"]].append(left["core_end"])

        probe = SeamProbe(frames, threshold=settings["seam_threshold"],
                          motion_compensation=settings.get("motion_compensation", False),
                          min_alignment_fraction=settings.get("min_alignment_fraction", 0.6))
        band_frames = settings.get("repair_band_frames", 0)
        call_penalty = settings.get("repair_tool_call_penalty", 0.005)
        for left, right in zip(windows, windows[1:]):
            if left["shot"] != right["shot"] or left["core_end"] != right["core_start"]:
                continue
            boundary = left["core_end"]
            shot_start, shot_end = shots[left["shot"]]
            evidence = probe(stitched, boundary, shot_start, shot_end)
            record = {"left_window": left["index"], "right_window": right["index"],
                      "shot": left["shot"], "boundary": boundary, **evidence,
                      "attempts": []}
            records.append(record)
            if not evidence["introduced"]:
                record["status"] = evidence["status"] if evidence["status"] != "checked" else "no_risk"
                continue

            plan = self._repair_plan(left, right)
            if not plan:
                record["status"] = "no_restoration_plan"
                continue

            union_core_start = left["core_start"]
            union_core_end = right["core_end"]
            shot_boundaries = boundaries[left["shot"]]
            candidates = [("full", union_core_start, union_core_end, plan)]
            if band_frames:
                band_start = max(union_core_start, boundary - band_frames)
                band_end = min(union_core_end, boundary + band_frames)
                if (band_start, band_end) != (union_core_start, union_core_end):
                    candidates.insert(0, ("band", band_start, band_end, plan))
            if plan[::-1] != plan:
                candidates.append(("full_reverse", union_core_start, union_core_end, plan[::-1]))
            record["status"] = "rejected"
            best = None
            for attempt, (kind, patch_start, patch_end, repair_plan) in enumerate(
                    candidates[:settings["max_repairs_per_boundary"]], 1):
                attempt_record = {"attempt": attempt, "plan": repair_plan,
                                  "kind": kind, "replacement_range": [patch_start, patch_end],
                                  "tool_calls": 0, "budget_used": 0}
                record["attempts"].append(attempt_record)
                if not budget.available():
                    record["status"] = "budget_exhausted"
                    attempt_record["status"] = "budget_exhausted"
                    break

                input_start = max(shot_start, patch_start - left["halo_frames"])
                input_end = min(shot_end, patch_end + right["halo_frames"])
                core_range = (patch_start - input_start, patch_end - input_start)
                repair_input = [frame.copy() for frame in frames[input_start:input_end]]
                repair_work = None
                prefix = None
                if work is not None:
                    prefix = (Path("coordination") / f"boundary_{boundary:06d}"
                              / f"attempt_{attempt:02d}")
                    repair_work = Path(work) / prefix
                used_before = budget.used
                previous_calls = self.loop.call_counts
                counts_before = previous_calls.copy()
                try:
                    result = self.loop.restore_frames(
                        repair_input, fps, work=repair_work,
                        initial_plan=repair_plan, core_range=core_range, budget=budget)
                except Exception as error:
                    used = budget.used - used_before
                    attempt_record.update(tool_calls=used, budget_used=used)
                    attempt_record["status"] = "repair_error"
                    attempt_record["error"] = f"{type(error).__name__}: {error}"
                    observed = self.loop.call_counts
                    calls.update(observed - counts_before if observed is previous_calls else observed)
                    continue
                calls.update(result.summary.get("call_counts") or {})
                for name, value in (result.summary.get("router_cost") or {}).items():
                    router_cost[name] = router_cost.get(name, 0) + value
                used = budget.used - used_before
                attempt_record.update(tool_calls=used, budget_used=used,
                                      pipeline_status=result.summary.get("status"))
                trial_start, transition_start = len(trials), len(transitions)
                for trial in result.summary.get("trials", []):
                    tagged = {**trial, "window": left["index"],
                              "window_pair": [left["index"], right["index"]],
                              "coordination_boundary": boundary,
                              "coordination_attempt": attempt,
                              "coordination_committed": False,
                              "frame_range": [input_start, input_end],
                              "core_range": [patch_start, patch_end]}
                    if prefix is not None:
                        for artifact_key in ("round_before", "candidate_frames"):
                            artifact = tagged.get(artifact_key)
                            if artifact and artifact.get("path"):
                                tagged[artifact_key] = {
                                    **artifact, "path": str(prefix / artifact["path"])}
                    trials.append(tagged)
                transitions.extend({
                    **transition, "coordination_boundary": boundary,
                    "coordination_attempt": attempt,
                    "coordination_committed": False,
                    "frame_range": [input_start, input_end],
                    "core_range": [patch_start, patch_end],
                } for transition in result.summary.get("state_transitions", []))

                if (result.summary.get("status") != "complete"
                        or result.summary.get("pending_tasks")):
                    attempt_record["status"] = (
                        "budget_exhausted" if result.summary.get("budget_exhausted")
                        else "repair_incomplete")
                    if result.summary.get("budget_exhausted"):
                        record["status"] = "budget_exhausted"
                        break
                    continue

                try:
                    validate_frames(result.frames, expected_count=input_end - input_start)
                    if (result.frames[0].shape != frames[0].shape
                            or not math.isclose(result.fps, fps, rel_tol=0, abs_tol=1e-9)):
                        raise ValueError("repair changed resolution or FPS")
                except (TypeError, ValueError) as error:
                    attempt_record.update(status="invalid_geometry", error=str(error))
                    continue

                replacement = result.frames[core_range[0]:core_range[1]]
                candidate_stitch = list(stitched)
                candidate_stitch[patch_start:patch_end] = replacement
                current_left = stitched[left["core_start"]:left["core_end"]]
                current_right = stitched[right["core_start"]:right["core_end"]]
                candidate_left = candidate_stitch[left["core_start"]:left["core_end"]]
                candidate_right = candidate_stitch[right["core_start"]:right["core_end"]]
                quality_call_counts = dict(self.loop.call_counts)
                try:
                    before_quality = (self._assessor_quality(current_left),
                                      self._assessor_quality(current_right))
                    after_quality = (self._assessor_quality(candidate_left),
                                     self._assessor_quality(candidate_right))
                    quality_ok = all(
                        after >= before - settings["quality_tolerance"]
                        for before, after in zip(before_quality, after_quality))
                    attempt_record["core_quality_before"] = list(before_quality)
                    attempt_record["core_quality_after"] = list(after_quality)
                    attempt_record["quality_guard"] = "passed" if quality_ok else "regressed"
                except Exception as error:
                    quality_ok = False
                    attempt_record["quality_guard"] = "error"
                    attempt_record["quality_error"] = f"{type(error).__name__}: {error}"
                calls.update({name: count - quality_call_counts.get(name, 0)
                              for name, count in self.loop.call_counts.items()
                              if count > quality_call_counts.get(name, 0)})

                after_evidence = probe(candidate_stitch, boundary, shot_start, shot_end)
                attempt_record["seam_score_after"] = after_evidence["output_score"]
                if settings.get("motion_compensation"):
                    attempt_record["seam_evidence_after"] = after_evidence
                score_before = evidence["output_score"]
                score_after = after_evidence["output_score"]
                seam_ok = (score_after is not None and score_before is not None
                           and score_before > score_after
                           and score_before - score_after >= settings["min_seam_improvement"])
                # A four-frame probe reads [b-2, b+2). Also check both edges
                # created by a partial replacement inside an existing core.
                lo = bisect_left(shot_boundaries, patch_start - 1)
                hi = bisect_left(shot_boundaries, patch_end + 2)
                neighbors = set(shot_boundaries[lo:hi])
                neighbors.update(edge for edge in (patch_start, patch_end)
                                 if shot_start < edge < shot_end)
                regressions = []
                for other in sorted(neighbors - {boundary}):
                    before = probe(stitched, other, shot_start, shot_end)
                    after = probe(candidate_stitch, other, shot_start, shot_end)
                    if (before["status"] == "alignment_error" or after["status"] == "alignment_error"
                            or (after["introduced"] and
                                after["output_score"] > before["output_score"] + 1e-8)):
                        regressions.append({"boundary": other, "before": before["output_score"],
                                            "after": after["output_score"]})
                if regressions:
                    attempt_record["neighbor_regressions"] = regressions
                attempt_record["seam_guard"] = ("neighbor_regression" if regressions else
                                                "passed" if seam_ok else "not_improved")

                attempt_record["status"] = "rejected"
                if quality_ok and seam_ok and not regressions:
                    quality_gain = sum(after - before for before, after in
                                       zip(before_quality, after_quality, strict=True)) / 200
                    utility = score_before - score_after + quality_gain - call_penalty * used
                    attempt_record.update(status="not_selected", utility=utility)
                    rank = (utility, -used, -(patch_end - patch_start))
                    if best is None or rank > best[0]:
                        best = (rank, patch_start, patch_end, replacement, attempt_record,
                                trials[trial_start:] + transitions[transition_start:])
                    if not band_frames:
                        break

            if best is not None:
                _, patch_start, patch_end, replacement, selected, committed = best
                stitched[patch_start:patch_end] = replacement
                record.update(status="accepted", accepted_attempt=selected["attempt"],
                              replacement_range=[patch_start, patch_end])
                selected["status"] = "accepted"
                for row in committed:
                    row["coordination_committed"] = True
            elif record["status"] == "budget_exhausted":
                pending_repairs.append({"boundary": boundary, "reason": "budget_exhausted"})

        for record in records:
            final = probe(stitched, record["boundary"], *shots[record["shot"]])
            record.update(final_output_score=final["output_score"],
                          final_introduced=final["introduced"])
            if settings.get("motion_compensation"):
                record["final_evidence"] = final
        return records

    def run(self, video_path, output_dir, *, shot_boundaries=None, reference=None):
        """Decode, restore window by window, and write the standard artifacts."""
        started = time.perf_counter()
        video_path = Path(video_path)
        frames, fps = read_media(video_path)
        work = Path(output_dir) / video_path.stem
        work.mkdir(parents=True, exist_ok=True)
        result = self.restore_frames(frames, fps, work=work,
                                     shot_boundaries=shot_boundaries,
                                     reference=reference)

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
            "clock": "wall_perf_counter",
        }
        with (work / "summary.json").open("w") as stream:
            json.dump(summary, stream, indent=2)
        self.last_summary = summary
        return out_path

    def _segment_clip(self, frames, fps, shots, settings):
        from baseline.agents.identifier import resolve_levels

        from .segmentation import plan_segments, screen_clip

        identifier_cfg = self.loop.cfg["agents"]["identifier"]
        levels = resolve_levels(identifier_cfg)
        stride = identifier_cfg.get("sample_stride", 8)

        def observe(start, end):
            clip = [frame.copy() for frame in frames[start:end]]
            evaluations = self.loop.identifier.evaluate(clip, sample_stride=stride, fps=fps)
            diagnosis = self.loop._aggregate_eval(evaluations)
            agenda = self.loop._eval_to_agenda(diagnosis, fps)
            return self.loop._task_severities(diagnosis, levels, agenda)

        def screen(start, end):
            return screen_clip(frames[start:end])

        screening_threshold = settings.get("screening_threshold")
        # Observation results are used for segment boundaries. The execution
        # loop still reports feasibility from its own diagnosis.
        previous_infeasible = self.loop.last_infeasible
        try:
            return plan_segments(
                shots, observe, levels, observation_frames=settings["observation_frames"],
                confirmation_windows=settings["confirmation_windows"],
                min_segment_frames=settings["min_segment_frames"],
                severity_delta=settings["severity_delta"],
                release_delta=settings.get("release_delta"),
                screen=screen if screening_threshold is not None else None,
                screening_threshold=screening_threshold,
                screening_stride=settings.get("screening_stride", 4),
                refinement_frames=settings.get("refinement_frames", 0))
        finally:
            self.loop.last_infeasible = previous_infeasible

    def restore_frames(self, frames, fps, *, work=None, shot_boundaries=None,
                       reference=None):
        """Run the loop on windows of ``frames`` and return the stitched result.

        ``shot_boundaries`` are the first frame indices of shots 2..n inside
        this clip. A window never crosses a cut and its halo never reaches into
        a neighbouring shot, so the last frame of one shot cannot become the
        context of the next.

        ``reference`` is an optional list of clean frames with the same
        geometry as ``frames``. When present, each window hands its own clean
        slice to the Identifier, which is what a relative-degradation diagnosis
        needs. The Qwen Identifier ignores it.
        """
        from baseline.orchestrator.loop import RestorationResult

        started = time.perf_counter()
        validate_frames(frames)
        if reference is not None and len(reference) != len(frames):
            raise ValueError(
                f"reference has {len(reference)} frames against {len(frames)}; "
                "a clean reference must share the clip's geometry")
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Input FPS must be positive and finite")
        # A fresh list per call. ``self.windows`` is also the list stored in the
        # returned summary, so appending to the old one would rewrite a previous
        # run's record and double-count this run's windows.
        self.windows = []
        stages = {}
        detected_cuts = None
        boundary_source = "explicit" if shot_boundaries is not None else "single_shot"
        shot_detection = self.settings.get("shot_detection", {})
        if shot_boundaries is None and shot_detection.get("enabled"):
            from .shot_detection import detect_shot_boundaries

            detection_started = time.perf_counter()
            detected_cuts = detect_shot_boundaries(
                frames, threshold=shot_detection["threshold"],
                min_shot_frames=shot_detection["min_shot_frames"])
            stages["shot_detection"] = time.perf_counter() - detection_started
            shot_boundaries = [cut["frame"] for cut in detected_cuts]
            boundary_source = "automatic"
        shots = plan_shots(len(frames), shot_boundaries)
        calls = Counter()
        segmentation = None
        segment_boundaries = None
        segmentation_calls = 0
        adaptive = self.settings.get("adaptive_segmentation", {})
        if adaptive.get("enabled"):
            scan_started = time.perf_counter()
            segmentation = self._segment_clip(frames, fps, shots, adaptive)
            stages["segmentation"] = time.perf_counter() - scan_started
            segmentation_calls = (sum("task_severities" in row for row in segmentation["observations"])
                                  + len(segmentation["refinement_observations"]))
            calls["identifier"] += segmentation_calls
            segment_boundaries = [boundary["frame"] for boundary in segmentation["boundaries"]]
        windows = plan_windows(len(frames), window_frames=self.settings["window_frames"],
                               halo_frames=self.settings["halo_frames"],
                               shot_boundaries=[start for start, _ in shots[1:]],
                               segment_boundaries=segment_boundaries)
        # One allowance for the whole shot set, deducted before each actual tool
        # call and rebuilt for every run.
        budget = ToolBudget(self.settings.get("max_tool_calls"))
        shot_plan = None
        if self.settings["planning_scope"] == "global":
            # One diagnosis and one plan for the shot. Each window then copies
            # this plan and only its acceptance is local, which is what makes
            # B comparable with C.
            shot_plan = self.loop.plan_shot(frames, fps)
        # One reference state per shot: a cut starts a new shot and must not
        # inherit the previous shot's plan.
        trackers = {}
        stitched, trials, transitions = [], [], []
        # Layered Router cost summed over this shot. Each window's loop reads
        # its client counters as a *delta*, so adding them here is the only
        # point where a whole-run number exists; reading `router.cost` once at
        # the end would instead give the running total of a Router that also
        # served every earlier case in the batch.
        router_cost = {}
        completed, pending = [], []
        base_summary = None
        for window in windows:
            # A window gets its own copy: a tool that mutates frames must not be
            # able to change a neighbouring window's input.
            window_frames = [frame.copy() for frame
                             in frames[window.input_start:window.input_end]]
            window_work = None
            if work is not None:
                window_work = Path(work) / f"window_{window.index:04d}"
            core_range = (window.core_offset, window.core_offset + window.core_length)
            reference_window = (reference[window.input_start:window.input_end]
                                if reference is not None else None)
            decider, decision_holder = None, {}
            if self.settings["planning_scope"] == "state_change":
                tracker = trackers.setdefault(window.shot, ShotStateTracker(
                    severity_delta=self.settings["state_change"]["severity_delta"],
                    use_severity_rule=self.settings["state_change"]["use_severity_rule"],
                    severity_direction=self.settings["state_change"]["severity_direction"],
                    adaptive_trigger=self.settings["state_change"].get("adaptive_trigger")))

                def decider(state, tracker=tracker, holder=decision_holder,
                            window=window):
                    decision = tracker.observe(
                        state["agenda"], state["severities"], state["levels"],
                        window=window.index, shot=window.shot,
                        core_range=(window.core_start, window.core_end))
                    holder.update(decision.as_record())
                    if decision.action in ("reuse", "clean"):
                        return list(decision.plan)
                    if self.settings["state_change"].get("router_context"):
                        # Schedule normally, but let the Router see why this
                        # window is planning again.
                        from baseline.orchestrator.local_restoration.state_change import (
                            ScheduleRequest)
                        context = decision.as_record()
                        evidence = decision.evidence or {}
                        current = evidence.get("current", {})
                        previous = evidence.get("reference", {})
                        levels = state["levels"]
                        deltas = {name: levels.index(value) - levels.index(previous[name])
                                  for name, value in current.items()
                                  if value in levels and previous.get(name) in levels}
                        changed = [name for name, value in deltas.items() if value]
                        context.update(
                            current_state=current, reference_state=previous,
                            previous_plan=list(tracker.reference_plan or ()),
                            task_delta=deltas, added=evidence.get("added", []),
                            removed=evidence.get("removed", []),
                            dominant_change=max(changed, key=lambda t: abs(deltas[t]), default=None),
                            remaining_tool_budget=budget.report())
                        if self.paired_experience is not None:
                            guidance = self.paired_experience.retrieve(state["agenda"], context)
                            if guidance:
                                context["paired_order_evidence"] = guidance
                                holder["paired_order_sha256"] = guidance["sha256"]
                        return ScheduleRequest(context)
                    return None

            used_before = budget.used
            # Passed only when there is a reference: a bare run must keep the
            # earlier call signature, so a loop stand-in that predates this
            # argument is not silently required to grow one.
            options = ({"reference_frames": reference_window}
                       if reference_window is not None else {})
            result = self.loop.restore_frames(
                window_frames, fps, work=window_work, core_range=core_range,
                initial_plan=(shot_plan["plan"] if shot_plan is not None else None),
                budget=budget, plan_decider=decider,
                # The clean content of the same window, when the call supplied
                # a reference clip. A relative-degradation Identifier needs it;
                # the Qwen one ignores it.
                **options)
            if len(result.frames) != len(window_frames):
                raise ValueError(
                    f"window {window.index}: loop returned {len(result.frames)} frames "
                    f"for {len(window_frames)} inputs; windowed mode needs frame-preserving tools")
            if abs(result.fps - fps) > 1e-9:
                raise ValueError(
                    f"window {window.index}: output FPS {result.fps} != input {fps}; "
                    "retiming tools are not supported in windowed mode")
            for offset, frame in enumerate(result.frames):
                if (getattr(frame, "shape", None) != frames[0].shape
                        or getattr(frame, "dtype", None) != frames[0].dtype):
                    raise ValueError(
                        f"window {window.index}, frame {window.input_start + offset}: "
                        f"expected {frames[0].shape} uint8, got {getattr(frame, 'shape', None)} "
                        f"{getattr(frame, 'dtype', None)}, tasks={result.summary.get('completed_tasks')}")
            core = result.frames[window.core_offset:window.core_offset + window.core_length]
            if len(core) != window.core_length:
                raise ValueError(f"window {window.index}: core slice has {len(core)} frames")
            stitched.extend(core)

            summary = result.summary
            if decider is not None and summary.get("plan_source") == "local":
                # Only a plan the Router actually produced becomes the reference;
                # a rejected or failed window must not seed the next one.
                tracker.record(summary.get("initial_plan") or [],
                               summary.get("task_severities") or {}, window.index)
            base_summary = base_summary or summary
            for trial in summary.get("trials", []):
                record = {**trial, "window": window.index,
                          "frame_range": [window.input_start, window.input_end],
                          "core_range": [window.core_start, window.core_end]}
                if window_work is not None:
                    for key in ("round_before", "candidate_frames"):
                        artifact = record.get(key)
                        if artifact and artifact.get("path"):
                            record[key] = {**artifact,
                                           "path": str(Path(window_work.name) / artifact["path"])}
                trials.append(record)
            for transition in summary.get("state_transitions", []):
                transitions.append({**transition, "window": window.index,
                                    "frame_range": [window.input_start, window.input_end],
                                    "core_range": [window.core_start, window.core_end]})
            for task in summary.get("completed_tasks", []):
                if task not in completed:
                    completed.append(task)
            for task in summary.get("pending_tasks", []):
                if task not in pending:
                    pending.append(task)
            for stage, seconds in (summary.get("timing", {}).get("stages") or {}).items():
                stages[stage] = stages.get(stage, 0.0) + seconds
            calls.update(summary.get("call_counts") or {})
            for name, value in (summary.get("router_cost") or {}).items():
                router_cost[name] = router_cost.get(name, 0) + value
            self.windows.append({
                "index": window.index,
                "shot": window.shot,
                "core_start": window.core_start, "core_end": window.core_end,
                "input_start": window.input_start, "input_end": window.input_end,
                "halo_frames": self.settings["halo_frames"],
                "status": summary.get("status"),
                "initial_plan": summary.get("initial_plan", []),
                "plan_source": summary.get("plan_source"),
                "plan_decision": dict(decision_holder),
                # What the Identifier diagnosed for this window, above the
                # trigger. Kept on the window rather than only inside the plan
                # decision: a reused window has no decision, and the comparison
                # needs to tell "the proxy saw the change" apart from "the rule
                # replanned because of it".
                "task_severities": dict(summary.get("task_severities") or {}),
                "completed_tasks": summary.get("completed_tasks", []),
                "pending_tasks": summary.get("pending_tasks", []),
                "tool_calls": summary["tool_calls"],
                **({"reflection_decisions": summary["reflection_decisions"]}
                   if "reflection_decisions" in summary else {}),
                "budget_used": budget.used - used_before,
                "budget_exhausted": bool(summary.get("budget_exhausted")),
                # This window's own Router cost (a delta), so a reader can
                # attribute a replan to the window that asked for it.
                "router_cost": dict(summary.get("router_cost") or {}),
                "timing": summary.get("timing"),
            })

        pending_repairs = []
        coordination = []
        coordination_calls = Counter()
        coordination_router_cost = {}
        first_pass_tool_calls = budget.used
        if self.settings["coordination"]["enabled"]:
            if all(window["status"] == "complete" for window in self.windows):
                coordination_started = time.perf_counter()
                # Reuse decisions belong to the first pass. Repair attempts use
                # its recorded plans and never update a shot's plan reference.
                coordination = self._coordinate(
                    frames, stitched, self.windows, shots, budget, fps, work,
                    trials, transitions, coordination_calls, pending_repairs,
                    router_cost=coordination_router_cost)
                calls.update(coordination_calls)
                stages["coordination"] = time.perf_counter() - coordination_started
            else:
                pending_repairs.append({"reason": "window_restoration_incomplete"})

        validate_frames(stitched, expected_count=len(frames))
        if stitched[0].shape != frames[0].shape:
            raise ValueError("stitched frames changed resolution")
        status = ("complete" if base_summary
                  and all(window["status"] == "complete" for window in self.windows)
                  and not pending and not pending_repairs else "incomplete")
        if shot_plan is not None:
            for stage, seconds in (shot_plan.get("timing", {}).get("stages") or {}).items():
                stages[stage] = stages.get(stage, 0.0) + seconds
            shot_calls = dict(shot_plan.get("call_counts") or {})
            shot_calls.setdefault("router_schedule", shot_calls.get("router", 0))
            calls.update(shot_calls)
            for name, value in (shot_plan.get("router_cost") or {}).items():
                router_cost[name] = router_cost.get(name, 0) + value
        summary = {
            "execution_mode": (base_summary or {}).get("execution_mode", "reflection"),
            "quality_validated": False,
            "mode": (base_summary or {}).get("mode"),
            "status": status,
            "orchestrator": dict(self.settings),
            "severity_reachability": self.severity_reach,
            "shots": [{"index": index, "start": start, "end": end}
                      for index, (start, end) in enumerate(shots)],
            "shot_boundary_source": boundary_source,
            **({"detected_shot_boundaries": detected_cuts} if detected_cuts is not None else {}),
            "windows": self.windows,
            "budget": budget.report(),
            "budget_exhausted": (any(window["budget_exhausted"] for window in self.windows)
                                 or any(row.get("reason") == "budget_exhausted"
                                        for row in pending_repairs)),
            # What the run actually attempted. ``tool_calls`` counts real
            # invocations (failures included), so it can be compared at equal
            # allowance; the benchmark's own ``tool_calls`` excludes failures.
            "cost": {"tool_calls": budget.used,
                     "first_pass_tool_calls": first_pass_tool_calls,
                     "coordination_tool_calls": budget.used - first_pass_tool_calls,
                     "identifier_calls": calls.get("identifier", 0),
                     "assessor_calls": calls.get("assessor", 0),
                     "router_calls": calls.get("router", 0),
                     # Separated because a reused plan costs no schedule at all:
                     # the two are what the state-change comparison is about.
                     "router_schedule_calls": calls.get("router_schedule", 0),
                     "router_reschedule_calls": calls.get("router_reschedule", 0),
                     "segmentation_identifier_calls": segmentation_calls,
                     "coordination_identifier_calls": coordination_calls.get("identifier", 0),
                     "coordination_assessor_calls": coordination_calls.get("assessor", 0),
                     "coordination_router_reschedule_calls": coordination_calls.get("router_reschedule", 0),
                     # Router cost summed from the per-window deltas, not read
                     # off the Router's running total (which also covers other
                     # cases in a batch). An offline run still reports here:
                     # its schedule_calls are real and its transport zeros are
                     # measured, not missing, so the keys are always present.
                     "router_cost": {**{name: 0 for name in ROUTER_COST_KEYS}, **router_cost},
                     "router_cost_first_pass": {name: router_cost.get(name, 0)
                                                for name in ROUTER_COST_KEYS},
                     "router_cost_coordination": {name: coordination_router_cost.get(name, 0)
                                                  for name in ROUTER_COST_KEYS}},
            **({"segmentation": segmentation} if segmentation is not None else {}),
            **({"coordination": coordination,
                "pending_repairs": pending_repairs,
                "initial_stitch_preserved_on_rejection": True}
               if self.settings["coordination"]["enabled"] else {}),
            # Global scope: the plan every window executed, and the diagnosis it
            # came from. Local scope: None, because no shot-level plan exists.
            "shot_plan": ({"agenda": shot_plan["agenda"], "plan": shot_plan["plan"],
                           "order_policy": shot_plan["order_policy"],
                           "infeasible": shot_plan["infeasible"],
                           "evaluation_frames": len(shot_plan["evaluations"])}
                          if shot_plan is not None else None),
            "initial_plan": shot_plan["plan"] if shot_plan is not None else [],
            "no_op": not any(window["initial_plan"] for window in self.windows),
            "tool_calls": budget.used,
            "completed_tasks": completed,
            "pending_tasks": pending,
            "infeasible_tasks": [],
            "trials": trials,
            "state_transitions": transitions,
            "frame_count": len(stitched), "fps": fps,
            "input_fps": fps, "input_frame_count": len(frames),
            "endpoint_span_seconds": (len(stitched) - 1) / fps,
            "identifier_schema": (base_summary or {}).get("identifier_schema"),
            "closed_loop_protocol": (base_summary or {}).get("closed_loop_protocol"),
            "protocol_resolution": (base_summary or {}).get("protocol_resolution"),
            "timing": {"total_seconds": time.perf_counter() - started,
                       "stages": stages, "clock": "wall_perf_counter"},
        }
        return RestorationResult(frames=stitched, fps=fps, summary=summary)
