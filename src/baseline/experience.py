"""Video experience records extracted from closed-loop trial logs.

The existing ``orchestrator/experience.py`` distils *image-domain* ordering
statistics from AgenticIR's ``fail_rate.json`` into one natural-language blob
that every schedule call receives whole. That blob is a legitimate historical
artifact, but it is not video experience: its orderings are image operations
(``denoising+brightening``), its "trial" unit is a single image, and there is no
record of which run produced it.

This module adds the **video** side as a separate, structured format and keeps
the image blob reachable only as an explicit historical option. Nothing here
trains or annotates; it reads existing ``summary.json`` trial records and
produces records that can be audited.

What a record must carry
------------------------
A trial log answers more than "did it work". It answers, per attempt:

* which task was attempted, in which position of which plan;
* which tool ran, and how long it took (tool / assessor / verification);
* what the quality actually did (input vs output assessment, both retained);
* whether the degradation was re-checked, and with what verdict;
* and, when it failed, **why** — which is not one thing:
  - ``tool_error``      the tool raised. Nothing is known about restoration
                        quality; the tool never produced frames to judge.
  - ``invalid_output``  the tool produced frames that violate the contract
                        (wrong count/shape/FPS). Also not a quality statement.
  - ``restoration_ineffective`` the tool ran and the re-check still found the
                        degradation. This *is* a quality statement.
  - ``no_candidate``    the toolbox had nothing for the task.
  Collapsing these into one "failed" count is what makes a system look better
  than it is: an OOM and a working-but-weak method are not the same evidence.

Single path vs exploration
--------------------------
One run yields one ordering. A rule like "denoise before brighten" needs the
same input tried under several orderings. The record therefore declares
``evidence_kind``:

``single_path``          one ordering of one input; supports "this worked here"
                         and nothing about ordering.
``order_exploration``    the same source content, degraded the same way, tried
                         under 2+ orderings, with the orderings listed.

An exploration record is only valid if every ordering was applied to the same
input — otherwise the comparison mixes input difficulty with ordering. That is
checked, not assumed.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

SCHEMA_VERSION = "video_experience_v1"

# How the record was obtained. ``image_history`` is the legacy AgenticIR blob:
# retained, but reachable only when explicitly requested.
SOURCE_KINDS = ("video_trial_log", "video_order_exploration", "image_history")

EVIDENCE_KINDS = ("single_path", "order_exploration")

# Failure taxonomy. The first two say nothing about restoration quality.
FAILURE_KINDS = ("tool_error", "invalid_output", "restoration_ineffective", "no_candidate")
QUALITY_BEARING_FAILURES = frozenset({"restoration_ineffective"})

TRIAL_STATUSES_ACCEPTED = "accepted"
TRIAL_STATUSES_QUALITY = "scored"


class ExperienceError(ValueError):
    """A record that would overstate what the evidence shows."""


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _timing(trial):
    """Per-stage seconds, kept as recorded — never summed across stages."""
    raw = trial.get("seconds") or {}
    return {stage: float(value) for stage, value in raw.items() if _finite(value)}


def _quality(trial):
    """The quality evidence a single trial carries.

    ``assessment`` is the assessor's view of that tool's *output*. The record
    keeps the raw score and the severity rather than only the accept/reject bit,
    because a rejected attempt at 72.5 and a rejected attempt at 5.0 are
    different evidence about the tool.
    """
    assessment = trial.get("assessment")
    quality = {"raw_score": None, "severity": trial.get("severity"),
               "decision_source": trial.get("decision_source"),
               "verification": trial.get("verification"),
               "severity_is_quality_proxy": None}
    if isinstance(assessment, dict):
        score = assessment.get("raw_score")
        quality["raw_score"] = float(score) if _finite(score) else None
        # The Assessor's band is kept under its own name. Copying it into
        # `severity` when the trial has none is how an Aa score was previously
        # read back as an Ai verdict.
        quality["assessor_band"] = assessment.get("severity")
        quality["severity_is_quality_proxy"] = assessment.get("severity_is_quality_proxy")
    checks = trial.get("verification_evaluations")
    if checks is not None:
        quality["rechecked"] = True
        quality["recheck_frames"] = len(checks)
    else:
        quality["rechecked"] = trial.get("verification") == "identifier"
    return quality


def classify_failure(trial):
    """Map a trial's status to the failure taxonomy, or ``None`` if it succeeded.

    The distinction this function exists to preserve: a tool that crashed tells
    you nothing about restoration quality, while a tool that ran and left the
    degradation in place tells you it was ineffective.
    """
    status = trial.get("status")
    if status in ("accepted", "executed"):
        return None
    if status in ("scored",):
        return None
    if status in ("no_candidates", "unavailable"):
        return "no_candidate"
    if status == "cached_failure":
        # The identical (version, task, tool) already failed on this exact state;
        # the reason was recorded then.
        return "tool_error"
    if status == "verification_error":
        return "invalid_output"
    if status == "assessment_error":
        return "invalid_output"
    if status == "rejected":
        return "restoration_ineffective"
    if status == "error":
        # A tool that raised, or output that broke the contract.
        return "invalid_output" if trial.get("error_type") in ("ValueError", "FrameContractError") \
            else "tool_error"
    raise ExperienceError(f"Unmapped trial status {status!r}; refusing to guess its meaning")


def _failure_detail(trial):
    return {"error_type": trial.get("error_type"), "error_message": trial.get("error"),
            "worker_cleanup": trial.get("worker_cleanup"),
            "cached": trial.get("status") == "cached_failure"}


def attempts_from_trial_log(summary, *, source_key):
    """Flatten one ``summary.json`` into one record per (round, task, tool) attempt.

    ``source_key`` identifies the input content, not the file path — the same
    clip under two names must compare as the same input.
    """
    if not isinstance(summary, dict):
        raise ExperienceError("Summary must be a mapping")
    tasks = summary.get("initial_plan")
    if not isinstance(tasks, list):
        raise ExperienceError("Summary has no initial_plan")
    agenda = (summary.get("task_order") or {}).get("agenda") or tasks
    order_record = summary.get("task_order") or {}
    attempts = []
    for trial in summary.get("trials") or []:
        status = trial.get("status")
        if status is None:
            raise ExperienceError("Trial without a status")
        failure = classify_failure(trial)
        attempts.append({
            "source_key": source_key,
            "task": trial.get("task"),
            "tool": trial.get("tool"),
            "round": trial.get("round"),
            "plan_position": _position(trial.get("task"), agenda),
            "status": status,
            "outcome": "no_failure" if failure is None else "failure",
            "failure_kind": failure,
            "quality_bearing": failure in QUALITY_BEARING_FAILURES,
            "quality": _quality(trial),
            "timing_seconds": _timing(trial),
            "frame_contract": {"input_fps": trial.get("input_fps"),
                               "output_fps": trial.get("output_fps")},
            "failure_detail": _failure_detail(trial) if failure else None,
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "source_kind": "video_trial_log",
        "evidence_kind": "single_path",
        "source_key": source_key,
        "agenda": list(agenda),
        "planned_order": list((summary.get("task_order") or {}).get("planned_order") or agenda),
        "executed_order": list((summary.get("task_order") or {}).get("executed_order")
                               or summary.get("completed_tasks") or []),
        "order_policy": order_record.get("policy"),
        "order_seed": order_record.get("seed"),
        "status": summary.get("status"),
        "attempts": attempts,
        "quality_validated": False,
        "paper_comparable": False,
    }


def _position(task, order):
    try:
        return list(order).index(task)
    except ValueError:
        return None


def exploration_record(records, *, expected_orderings):
    """Merge per-ordering records into one exploration record.

    Refuses when the records do not share an input: an "exploration" whose
    runs used different clips measures clip difficulty, not ordering.
    """
    if not records:
        raise ExperienceError("Exploration needs at least one record")
    if len(records) < 2:
        raise ExperienceError("Exploration needs at least two orderings; "
                              "one ordering is a single path")
    keys = {record["source_key"] for record in records}
    if len(keys) != 1:
        raise ExperienceError(f"Exploration records must share one input, got {sorted(keys)}")
    orderings = [tuple(record["planned_order"]) for record in records]
    if len(set(orderings)) != len(orderings):
        raise ExperienceError("Exploration repeats an ordering; duplicate runs add no evidence")
    if expected_orderings is not None and sorted(orderings) != sorted(map(tuple, expected_orderings)):
        raise ExperienceError("Exploration orderings do not match the declared set")
    return {
        "schema_version": SCHEMA_VERSION,
        "source_kind": "video_order_exploration",
        "evidence_kind": "order_exploration",
        "source_key": records[0]["source_key"],
        "orderings": [{"order": list(ordering),
                       "status": record["status"],
                       "attempts": record["attempts"]}
                      for ordering, record in zip(orderings, records)],
        "quality_validated": False,
        "paper_comparable": False,
    }


def image_history_record(blob, *, origin, note=None):
    """Wrap the legacy image-domain experience as an explicitly historical option.

    It is returned under its own ``source_kind`` and with ``domain`` fixed to
    ``image``, so nothing downstream can mistake it for video evidence.
    """
    if not isinstance(blob, str) or not blob.strip():
        raise ExperienceError("Image history must be nonempty text")
    if not origin:
        raise ExperienceError("Image history needs an origin for provenance")
    return {
        "schema_version": SCHEMA_VERSION,
        "source_kind": "image_history",
        "evidence_kind": "single_path",
        "domain": "image",
        "origin": str(origin),
        "text": blob,
        "note": note or ("Legacy AgenticIR image-domain ordering statistics. Their "
                         "orderings are image operations; they are not video "
                         "experience and must not be presented as such."),
        "quality_validated": False,
        "paper_comparable": False,
    }


def write_library(records, path, *, inputs=(), pinned=False, frozen_for=None):
    """Write an experience library with provenance and, optionally, a freeze.

    ``frozen_for`` names the evaluation the library was frozen for. A frozen
    library is what prevents test results from flowing back into the same
    evaluation: the reader refuses to accept an addition afterwards.
    """
    if not records:
        raise ExperienceError("An experience library must contain at least one record")
    from baseline.experience_audit import library_digest
    payload = {
        "schema_version": SCHEMA_VERSION,
        "pinned": bool(pinned),
        "frozen_for": frozen_for,
        "inputs": [dict(item) for item in inputs],
        "records": list(records),
    }
    payload["content_sha256"] = library_digest(payload)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Choose a fresh experience library path: {path}")
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return payload


def load_library(path, *, allow_unfrozen=False):
    """Load a library, refusing anything whose content hash does not match."""
    from baseline.experience_audit import library_digest
    path = Path(path)
    data = json.loads(path.read_text())
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ExperienceError(f"Unsupported experience schema {data.get('schema_version')!r}")
    recorded = data.pop("content_sha256", None)
    if recorded is None or recorded != library_digest(data):
        raise ExperienceError("Experience library content hash does not match; it was edited")
    data["content_sha256"] = recorded
    if data.get("frozen_for") is None and not allow_unfrozen:
        raise ExperienceError("Experience library is not frozen; freeze it for an evaluation first")
    return data
