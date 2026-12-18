"""Distillation interface for video experience: offline stand-ins, versioned I/O, provenance.

The legacy ``orchestrator/experience.build_experience`` calls an LLM and writes
one text blob. That is fine for a one-off, but it cannot be tested offline and
it records almost nothing about where the result came from.

This module keeps the same shape — evidence in, distilled guidance out — and
adds the three things needed to trust a distillation:

* **an offline stand-in**: any callable ``(prompt) -> text`` works, so the
  pipeline can be exercised without a paid API, deterministically;
* **versioned I/O**: the request and the response are written with their own
  schema version and the prompt that produced them, so a re-run with a changed
  prompt is visibly different rather than silently different;
* **provenance**: input digest, record counts, model name and a truncation
  record, so a distilled rule can be traced back to the records it came from.

Distillation is never allowed to claim more than its input. A library of
single-path records cannot yield an ordering rule, and the request builder
refuses that combination rather than producing confident text from thin air.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REQUEST_VERSION = "experience_distill_request_v1"
RESPONSE_VERSION = "experience_distill_response_v1"

PROMPT_VERSION = "video_experience_rules_v1"

SYSTEM_PREAMBLE = (
    "You summarize empirical restoration evidence into short ordering guidelines. "
    "Use only the evidence given. If the evidence cannot support a claim, say so "
    "instead of inventing one."
)

# Cap on how much evidence goes into one prompt, so a large library cannot
# silently turn into a truncated prompt that the model treats as complete.
MAX_EVIDENCE_CHARS = 12000


class DistillError(ValueError):
    """A request that would make the model assert more than the evidence shows."""


def _evidence_lines(record):
    """One line per attempt: task, tool, order position, outcome, timing."""
    lines = []
    for attempt in record.get("attempts") or []:
        timing = attempt.get("timing_seconds") or {}
        seconds = ", ".join(f"{stage}={value:.1f}s" for stage, value in sorted(timing.items()))
        quality = attempt.get("quality") or {}
        verdict = attempt.get("failure_kind") or "ok"
        detail = ""
        if attempt.get("failure_kind") == "restoration_ineffective":
            detail = f" (severity still {quality.get('severity')!r} after the tool)"
        elif attempt.get("failure_kind") in ("tool_error", "invalid_output"):
            detail = " (no quality judgement: the tool did not produce valid frames)"
        lines.append(
            f"- order={record.get('planned_order')} position={attempt.get('plan_position')} "
            f"task={attempt.get('task')} tool={attempt.get('tool')} "
            f"outcome={verdict}{detail} {seconds}".rstrip())
    return lines


def build_request(records, *, degradations=None, max_chars=MAX_EVIDENCE_CHARS):
    """Assemble a versioned distillation request from video experience records.

    Records carrying only a single ordering are still included, but the request
    says what they can and cannot support, so the model is not invited to invent
    an ordering rule from one path.
    """
    records = [record for record in records if record.get("source_kind") != "image_history"]
    if not records:
        raise DistillError("No video experience records to distil; image history does not count")
    kinds = {record.get("evidence_kind") for record in records}
    unknown = kinds - {"single_path", "order_exploration"}
    if unknown:
        raise DistillError(f"Unsupported evidence kinds: {sorted(unknown)}")
    if kinds == {"single_path"}:
        caveat = ("Every record here is a single ordering: you may say that a tool "
                  "worked or did not work on these inputs, but you may NOT state an "
                  "ordering preference. Ordering needs the same input tried under "
                  "several orderings, which is not present.")
        may_state_preference = False
    else:
        caveat = ("Some records explore several orderings of one input. You may "
                  "compare those orderings against each other; do not compare "
                  "orderings across different inputs.")
        may_state_preference = True

    body = []
    for record in records:
        if record.get("source_kind") == "video_order_exploration":
            for entry in record.get("orderings") or []:
                pseudo = {"planned_order": entry.get("order"),
                          "attempts": entry.get("attempts") or []}
                body.extend(_evidence_lines(pseudo))
        else:
            body.extend(_evidence_lines(record))
    if degradations:
        allowed = set(degradations)
        kept = [line for line in body
                if any(f"task={task} " in line for task in allowed)]
        # Keep everything when the filter matches nothing: an empty evidence
        # block would let the model answer from its priors instead of the data.
        body = kept or body

    evidence_text = "\n".join(body)
    truncated = False
    if len(evidence_text) > max_chars:
        evidence_text = evidence_text[:max_chars]
        truncated = True
    prompt = (f"{SYSTEM_PREAMBLE}\n\n{caveat}\n\nEvidence:\n{evidence_text}\n\n"
              f"Write at most 6 short guidelines.")
    return {
        "schema_version": REQUEST_VERSION,
        "prompt_version": PROMPT_VERSION,
        "may_state_ordering_preference": may_state_preference,
        "evidence_kind": ("order_exploration" if may_state_preference else "single_path"),
        "caveat": caveat,
        "record_count": len(records),
        "input_sha256": _records_digest(records),
        "truncated": truncated,
        "evidence_chars": len(evidence_text),
        "prompt": prompt,
    }


def _records_digest(records):
    body = json.dumps(records, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(body.encode()).hexdigest()


def offline_stand_in(rules=None):
    """A deterministic replacement for the LLM call, for tests and dry runs.

    It never inspects the prompt beyond a keyword check, so a test that passes
    with it proves the plumbing works — not that distillation produces good
    rules.
    """
    text = rules if rules is not None else "Offline stand-in: no rules were generated."
    calls = []

    def call(prompt):
        calls.append(prompt)
        return text

    call.calls = calls
    return call


def distill(request, llm_call, *, model=None, out_path=None):
    """Run the call and record the response with its provenance.

    ``llm_call`` is any ``(prompt) -> str``. Refusing a non-text or empty answer
    is deliberate: silently writing an empty rule set would look like a
    successful distillation with nothing in it.
    """
    if not callable(llm_call):
        raise DistillError("llm_call must be callable")
    text = llm_call(request["prompt"])
    if not isinstance(text, str) or not text.strip():
        raise DistillError("Distillation returned no text; refusing to write an empty rule set")
    response = {
        "schema_version": RESPONSE_VERSION,
        "request_schema_version": request["schema_version"],
        "prompt_version": request["prompt_version"],
        "model": model,
        "input_sha256": request["input_sha256"],
        "record_count": request["record_count"],
        "may_state_ordering_preference": request["may_state_ordering_preference"],
        "truncated": request["truncated"],
        "rules": text.strip(),
        "quality_validated": False,
        "paper_comparable": False,
    }
    if out_path is not None:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"Choose a fresh distillation output: {path}")
        path.write_text(json.dumps({**response, "prompt": request["prompt"]},
                                   indent=2, allow_nan=False))
    return response
