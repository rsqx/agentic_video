"""Validated scheduling through AgenticIR CustomAPI or explicit offline mode."""
import json
import os
import re
from pathlib import Path

from baseline.orchestrator.order import describe, order


class Router:
    def __init__(self, cfg, llm_cfg, client=None):
        self.cfg = cfg
        self.llm_cfg = llm_cfg
        self.llm = client
        self.last_policy = None
        # Layered cost accounting for one Router instance. schedule and
        # reschedule are counted separately because "how often was the Router
        # asked" is what a state-change comparison measures; backend_calls is
        # how many of those reached the LLM; http_attempts adds the transport
        # retries underneath. An offline Router writes zeros with kinds, not
        # absence, so a report can tell "measured zero" from "not recorded".
        self.cost = {
            "schedule_calls": 0, "reschedule_calls": 0,
            "backend_calls": 0, "http_attempts": 0,
            "model_turns": 0, "usage_responses": 0,
            "prompt_tokens": 0, "completion_tokens": 0,
        }

    def cost_snapshot(self):
        """A copy that survives later mutations of the live counters."""
        return dict(self.cost)

    @staticmethod
    def validate_plan(plan, agenda):
        if (not isinstance(plan, list) or any(not isinstance(item, str) for item in plan)
                or len(plan) != len(agenda) or set(plan) != set(agenda)
                or len(set(plan)) != len(plan)):
            raise ValueError("Router plan must contain every pending task exactly once")
        return plan

    def _apply_order_policy(self, plan):
        """Reorder a validated plan according to ``order_policy``.

        Only order changes here: the plan is validated against the same agenda
        before and after, so the task set, the candidate tools and every budget
        switch stay exactly as they were. The policy and the concrete order it
        produced are kept on the router for the run record.
        """
        policy = self.cfg.get("order_policy", "router")
        seed = self.cfg.get("order_seed")
        if policy not in (None, "router"):
            reordered = order(plan, policy, seed=seed)
            # Re-validate: a policy must never add, drop or duplicate a task.
            Router.validate_plan(reordered, plan)
            plan = reordered
        self.last_policy = describe(policy or "router", seed=seed)
        self.last_policy["effective_order"] = list(plan)
        return plan

    def _client(self):
        if self.llm is None:
            from llm import CustomAPI
            block = self.llm_cfg["data"]["CUSTOM"]
            key = os.path.expandvars(block.get("API_KEY", ""))
            if not key or "${" in key:
                raise ValueError("Set the API key environment variable for the selected backend")
            self.llm = CustomAPI(
                config_path=Path(self.llm_cfg["config"]), silent=True,
                model=block["MODEL"], base_url=block["BASE_URL"], api_key=key,
                system_message="You plan restoration tasks. Return only a JSON object with a plan list.",
            )
        return self.llm

    def schedule(self, agenda, experience=None):
        self.cost["schedule_calls"] += 1
        if not agenda:
            self.last_policy = describe(self.cfg.get("order_policy", "router"),
                                        seed=self.cfg.get("order_seed"))
            self.last_policy["effective_order"] = []
            return []
        if self.cfg.get("type") == "offline":
            return self._apply_order_policy(list(agenda))
        return self._apply_order_policy(self._propose(agenda, experience))

    def reschedule(self, failed_subtask, prior_plan, experience=None, failed_trials=None):
        self.cost["reschedule_calls"] += 1
        if self.cfg.get("type") == "offline":
            return [task for task in prior_plan if task != failed_subtask] + [failed_subtask]
        return self._propose(prior_plan, experience, failed_subtask, failed_trials)

    def _propose(self, agenda, experience, failed_subtask=None, failed_trials=None):
        rules = ""
        if self.cfg.get("with_retrieval", True) and experience is not None:
            rules = experience.retrieve(agenda)
        plan_state = getattr(self, "plan_context", None)
        instruction = ("Order every pending task exactly once; never invent or drop tasks. "
                       "On failure, try a different ordering. Return {\"plan\": [task, ...]}.")
        if plan_state is not None:
            # Only present when the executor opted in for this exact call.
            instruction += (" A plan_state object gives the current and reference state, "
                            "trigger evidence, previous successful order, and remaining "
                            "tool budget. Use only relevant state evidence to order the "
                            "fixed pending task set. Never add or drop a task.")
        paired_guidance = (plan_state or {}).get("paired_order_evidence")
        if paired_guidance:
            instruction += (" Paired proxy data compares A (brightening) then B (denoising) "
                            "against B then A at the same severity. Positive AB-minus-BA "
                            "values favor A first. Consider quality, cost and sample size.")
        trials = failed_trials or []
        if getattr(self, "failure_feedback", False):
            relevant = [item for item in trials if isinstance(item, dict)
                        and item.get("task") == failed_subtask]
            trials = [{"task": item.get("task"), "tool": item.get("tool"),
                       "status": item.get("status"),
                       "failure_kind": ("technical_error" if item.get("status") in
                                        ("error", "verification_error", "assessment_error")
                                        else "duplicate_attempt" if item.get("status") ==
                                        "cached_failure" else "target_not_cleared"
                                        if item.get("status") == "rejected" else "other"),
                       "error_type": item.get("error_type"),
                       "error": str(item.get("error", ""))[:240],
                       "decision_source": item.get("decision_source"),
                       "severity": item.get("severity"),
                       "comparison_protocol": item.get("comparison_protocol")}
                      for item in relevant[-8:]]
        payload = {
            "pending_tasks": agenda, "experience": rules,
            "video_context": getattr(self, "video_context", None),
            "failed_subtask": failed_subtask, "failed_trials": trials,
            "instruction": instruction,
        }
        if plan_state is not None:
            # Absent (not null) when the option is off, so an offline or
            # non-state_change run serialises exactly the old payload.
            payload["plan_state"] = {key: value for key, value in plan_state.items()
                                     if key != "paired_order_evidence"}
        if paired_guidance:
            payload["paired_order_evidence"] = paired_guidance
        attempts = self.cfg.get("max_plan_attempts", 3)
        if not isinstance(attempts, int) or attempts < 1:
            raise ValueError("max_plan_attempts must be a positive integer")
        for _ in range(attempts):
            client = self._client()
            self.cost["backend_calls"] += 1
            before = (client.stats or {}).copy() if hasattr(client, "stats") else None
            response = client(prompt=json.dumps(payload))
            if before is not None:
                # Read the *delta*, not the client's running total: a Router
                # instance lives across windows and shots, so adding the total
                # each call would double-count every earlier attempt.
                after = client.stats
                for key in ("http_attempts", "usage_responses",
                            "prompt_tokens", "completion_tokens"):
                    self.cost[key] += after.get(key, 0) - before.get(key, 0)
                # The client counts a whole query as one "call"; a model turn
                # is one HTTP round within it, which for this client is the
                # same thing, so map it rather than requiring the key.
                # A model turn is one HTTP round within a query; for this
                # client the two coincide, so map the turn counter.
                self.cost["model_turns"] += (after.get("turns", 0)
                                             - before.get("turns", 0))
            try:
                response = response.strip()
                # Strip DeepSeek-R1 / MiniMax-M3 style <think>...</think> reasoning blocks.
                response = re.sub(r"<think>.*?</think>\s*", "", response, flags=re.DOTALL).strip()
                # Strip ```...``` markdown wrappers.
                if response.startswith("```") and response.endswith("```"):
                    response = "\n".join(response.splitlines()[1:-1]).strip()
                # Tolerate "explanation + JSON" by taking the substring from the first '{' onward.
                if not response.startswith("{"):
                    brace_idx = response.find("{")
                    if brace_idx >= 0:
                        response = response[brace_idx:]
                decoded = json.loads(response)
                return self.validate_plan(decoded["plan"], agenda)
            except (ValueError, KeyError, TypeError):
                payload["format_feedback"] = "Invalid plan. Return a JSON object containing exactly the pending tasks."
        raise ValueError("LLM returned invalid plans after the configured attempt limit")
