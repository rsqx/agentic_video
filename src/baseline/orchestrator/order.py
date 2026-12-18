"""Task-order policies for the fair sequential baselines.

The orchestrator receives the same diagnosis, the same task set, the same
candidate tools and the same budget in every policy; only the order in which the
tasks are attempted changes. Keeping that ordering in one small module means the
comparison can be audited: the policy name, the concrete order it produced, and
(for ``random``) the seed are all recorded next to the run.

Policies
--------
``router``
    Whatever the router proposed (the LLM, or agenda order in offline mode).
    This is the existing behaviour and the default.
``reverse``
    The reverse of the router's proposal. The baseline is therefore *the router's
    order for this same case*, not "agenda order" — an LLM router may propose
    something different from the agenda and reversing the agenda instead would
    confound two changes.
``random``
    A uniform shuffle of the router's proposal, driven by an explicit integer
    seed. A case without a seed is an error: an unrecorded shuffle cannot be
    reproduced, and silently seeding from the clock would produce a run whose
    numbers can never be checked again.
``expert``
    A fixed, deterministic rule table (see ``EXPERT_RULES``). The rules were
    written down before any comparison run and are not adjusted per case; a case
    whose tasks are all covered by the table is ordered by rule, and any task
    absent from the table is appended in router order with a recorded note. The
    point of a baseline is that it does not quietly become a different baseline
    depending on the input.

None of these policies change *which* tasks run, the candidate tools inside a
task, the reflection/rollback/reschedule switches, or the round budget. They are
order-only, and ``describe`` makes that claim testable.
"""
import random

POLICIES = ("router", "reverse", "random", "expert")

# Ordered rules, most important first. Each entry lists the tasks in the order
# they should be attempted *if present*. Rationale (fixed before testing):
#  1. Temporal work first. Frame-rate changes alter the frame count, and every
#     later tool was validated at the original count; interpolating at the end
#     would have to resample a sequence other tools already processed.
#  2. Super-resolution after temporal work for the same reason it is expensive
#     last among the pixel-level steps: resolving a degraded frame wastes the
#     upsampler, so the geometric degradations go first.
#  3. Geometric degradations (blur, haze, rain, noise) before photometric ones,
#     because a haze or rain model applied to a blurred frame cannot separate the
#     scene from the artefact.
#  4. Brightening last: it is the only monotone photometric step that compounds
#     with noise amplification, so it is applied to already-cleaned frames.
EXPERT_RULES = (
    ("video_frame_interpolation",),
    ("super-resolution", "video_super_resolution"),
    ("motion deblurring", "video_deblurring", "defocus deblurring"),
    ("dehazing", "video_dehazing"),
    ("deraining", "video_deraining"),
    ("denoising", "video_denoising"),
    ("video_decompression", "jpeg compression artifact removal"),
    ("brightening", "low_light_enhancement"),
)

# First-come position of every task name mentioned by the rules.
_EXPERT_POSITION = {}
for _position, _group in enumerate(EXPERT_RULES):
    for _task in _group:
        _EXPERT_POSITION.setdefault(_task, _position)


class OrderPolicyError(ValueError):
    """Raised when an order policy is misconfigured or cannot be applied."""


def _expert_key(task):
    return (_EXPERT_POSITION.get(task, len(EXPERT_RULES)), 0)


def expert_order(tasks):
    """Deterministically order ``tasks`` by the fixed rule table.

    Unknown tasks sort after every known one, keeping their relative input order
    so the result is stable rather than arbitrary.
    """
    indexed = list(enumerate(tasks))
    indexed.sort(key=lambda item: (_expert_key(item[1]), item[0]))
    return [task for _, task in indexed]


def unknown_for_expert(tasks):
    """Tasks not covered by the rule table, in input order."""
    return [task for task in tasks if task not in _EXPERT_POSITION]


def order(tasks, policy, *, seed=None):
    """Apply ``policy`` to ``tasks``; returns the new order (a new list)."""
    tasks = list(tasks)
    if policy not in POLICIES:
        raise OrderPolicyError(f"Unknown order policy {policy!r}; expected one of {POLICIES}")
    if policy == "router":
        return tasks
    if policy == "reverse":
        # Reversing an empty or single-element list is a no-op by construction.
        return list(reversed(tasks))
    if policy == "random":
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise OrderPolicyError(
                "The random order policy requires an integer seed; an unseeded "
                "shuffle cannot be reproduced from the run record")
        shuffled = list(tasks)
        random.Random(seed).shuffle(shuffled)
        return shuffled
    return expert_order(tasks)


def is_identity(tasks, policy, *, seed=None):
    """True when applying ``policy`` leaves the order unchanged.

    A comparison whose baseline happens to equal the treatment carries no
    signal, so the caller records this rather than reporting a comparison.
    """
    return order(tasks, policy, seed=seed) == list(tasks)


def describe(policy, *, seed=None):
    """Serializable description recorded alongside the run."""
    if policy not in POLICIES:
        raise OrderPolicyError(f"Unknown order policy {policy!r}; expected one of {POLICIES}")
    if policy == "random" and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise OrderPolicyError("The random order policy requires an integer seed")
    entry = {"policy": policy,
             "changes_order_only": True,
             "affects": ["task_order"],
             "fixed": ["diagnosis", "task_set", "candidate_tools", "budget",
                       "reflection", "rollback", "reschedule"]}
    if policy == "random":
        entry["seed"] = seed
        entry["prng"] = "random.Random(seed).shuffle"
    if policy == "expert":
        entry["rules"] = [list(group) for group in EXPERT_RULES]
        entry["unknown_task_handling"] = "appended in router order after all rules"
    return entry
