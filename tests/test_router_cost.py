"""Layered Router cost: schedule/reschedule, backend calls, HTTP attempts.

A report that says "the Router was asked less" has to be able to distinguish
four things that used to collapse into one number: the logic-level ask, the
requests that reached the LLM, the transport attempts underneath (retries
included), and the responses that actually carried usage. These tests pin the
separation, plus the two ways it could silently rot: a running total
double-counted across calls, and an offline Router reported as absence rather
than measured zeros.
"""
import json

from baseline.agents.router import Router


class Client:
    """Per-instance stats, shaped like the real CustomAPI.

    The reply echoes the agenda the Router sent, because a plan that omits a
    pending task is (correctly) rejected and retried -- a fixture that always
    answers ``["denoising"]`` would make every multi-task counter test fail on
    the Router's validation rather than on the counter under test.

    ``carries_usage=False`` models a provider response with no usage block: the
    transport counters still advance, the token counters do not.
    """

    def __init__(self, *, attempts_per_call=1, tokens=(50, 10), carries_usage=True):
        self.stats = {"calls": 0, "turns": 0, "http_attempts": 0,
                      "usage_responses": 0, "prompt_tokens": 0,
                      "completion_tokens": 0}
        self.attempts_per_call = attempts_per_call
        self.tokens = tokens
        self.carries_usage = carries_usage

    def __call__(self, prompt):
        self.stats["calls"] += 1
        self.stats["turns"] += 1
        self.stats["http_attempts"] += self.attempts_per_call
        if self.carries_usage:
            self.stats["usage_responses"] += 1
            self.stats["prompt_tokens"] += self.tokens[0]
            self.stats["completion_tokens"] += self.tokens[1]
        agenda = json.loads(prompt)["pending_tasks"]
        return json.dumps({"plan": list(agenda)})


def test_logic_counters_split_schedule_from_reschedule():
    router = Router({"type": "deepseek_custom"}, {}, client=Client())
    router.schedule(["denoising"])
    router.schedule(["denoising", "brightening"])
    router.reschedule("brightening", ["brightening"])
    cost = router.cost_snapshot()
    assert (cost["schedule_calls"], cost["reschedule_calls"]) == (2, 1)
    assert cost["backend_calls"] == 3


def test_http_attempts_count_retries_separately_from_backend_calls():
    router = Router({"type": "deepseek_custom"}, {}, client=Client(attempts_per_call=2))
    router.schedule(["denoising"])
    cost = router.cost_snapshot()
    assert cost["backend_calls"] == 1
    assert cost["http_attempts"] == 2, "the first attempt timed out; it still counts"


def test_tokens_are_read_as_deltas_not_running_totals():
    router = Router({"type": "deepseek_custom"}, {}, client=Client())
    router.schedule(["denoising"])
    router.schedule(["denoising"])
    cost = router.cost_snapshot()
    assert cost["prompt_tokens"] == 100, cost
    assert cost["completion_tokens"] == 20


def test_offline_records_measured_zeros_not_absence():
    router = Router({"type": "offline"}, {}, client=None)
    router.schedule([])
    router.schedule(["denoising"])
    router.reschedule("denoising", ["denoising"])
    assert router.cost_snapshot() == {
        "schedule_calls": 2, "reschedule_calls": 1, "backend_calls": 0,
        "http_attempts": 0, "model_turns": 0, "usage_responses": 0,
        "prompt_tokens": 0, "completion_tokens": 0}


def test_usage_coverage_is_counted():
    """A response without usage must lower coverage, not zero the tokens."""
    router = Router({"type": "deepseek_custom"}, {}, client=Client())
    router.schedule(["denoising"])
    # The same client now answers without a usage block: the request still
    # happened (calls/turns/http_attempts advance), so a report must see one
    # covered response out of two rather than treat the gap as zero cost.
    router.llm.carries_usage = False
    router.schedule(["denoising"])
    cost = router.cost_snapshot()
    assert cost["backend_calls"] == 2
    assert cost["usage_responses"] == 1, cost
    assert cost["prompt_tokens"] == 50, "tokens only from responses that carried usage"
