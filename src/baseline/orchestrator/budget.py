"""Whole-shot tool-call allowance, shared by every window of a shot.

Deducted immediately before a tool is actually invoked, so an attempt that
fails still spends: the work was done and the cost was paid. Rounds that never
reach a tool (no candidates, a cached failure, a plan that is empty) do not
spend, because no call happened.

Running out is *not* a tool error. It is reported as ``budget_exhausted``, is
not cached for a later round (a cache entry would make an accounting decision
look like a tool failure), and leaves the task pending with the frames the run
has already accepted.
"""


class ToolBudgetExhausted(RuntimeError):
    """The shot's tool-call allowance is spent; this is not a tool failure."""


class ToolBudget:
    def __init__(self, max_tool_calls=None):
        if max_tool_calls is not None and (
                isinstance(max_tool_calls, bool) or not isinstance(max_tool_calls, int)
                or max_tool_calls < 0):
            raise ValueError("max_tool_calls must be a non-negative integer or null, "
                             f"got {max_tool_calls!r}")
        self.limit = max_tool_calls
        self.used = 0

    def available(self):
        return self.limit is None or self.used < self.limit

    def spend(self):
        if not self.available():
            raise ToolBudgetExhausted(f"tool-call allowance {self.limit} is spent")
        self.used += 1

    def report(self):
        return {"max_tool_calls": self.limit, "used": self.used,
                "remaining": None if self.limit is None else self.limit - self.used}
