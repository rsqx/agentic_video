"""Audit and freeze video experience libraries.

Two jobs:

1. **Audit** — every record is checked against the claim it makes. An
   ``order_exploration`` record whose orderings used different inputs is
   rejected; an attempt that claims to be quality-bearing but carries no
   quality evidence is rejected; an image-history record pretending to be video
   is rejected.

2. **Freeze** — a library pinned to one evaluation cannot be extended until
   that evaluation is over. This is the mechanical part of "no test results
   flowing back into the same evaluation": the reader of a frozen library for
   evaluation E refuses a library whose hash changed after E started.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from baseline.experience import (EVIDENCE_KINDS, FAILURE_KINDS, QUALITY_BEARING_FAILURES,
                                 SCHEMA_VERSION, SOURCE_KINDS, ExperienceError)

# Canonical serialisation: sorting keys makes the digest independent of
# insertion order, so re-writing an unchanged library keeps the same hash.
def _canonical(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def library_digest(payload):
    body = {k: v for k, v in payload.items() if k != "content_sha256"}
    return hashlib.sha256(_canonical(body).encode()).hexdigest()


def audit_library(data):
    """Return a report; ``ok`` is False if any error is found."""
    report = {"schema_version": SCHEMA_VERSION, "ok": True, "errors": [], "warnings": [],
              "counts": {}, "limitations": []}
    errors, warnings = report["errors"], report["warnings"]

    def error(message):
        errors.append(message)

    if data.get("schema_version") != SCHEMA_VERSION:
        error(f"schema_version {data.get('schema_version')!r} != {SCHEMA_VERSION!r}")
    recorded = data.get("content_sha256")
    if recorded and recorded != library_digest(data):
        error("content_sha256 does not match the body; the library was edited after writing")

    records = data.get("records")
    if not isinstance(records, list) or not records:
        error("Library must contain a nonempty records list")
        report["ok"] = False
        return report

    kinds = {}
    for index, record in enumerate(records):
        label = f"record[{index}]"
        source_kind = record.get("source_kind")
        kinds[source_kind] = kinds.get(source_kind, 0) + 1
        if source_kind not in SOURCE_KINDS:
            error(f"{label}: unknown source_kind {source_kind!r}")
            continue
        if record.get("evidence_kind") not in EVIDENCE_KINDS:
            error(f"{label}: evidence_kind {record.get('evidence_kind')!r} is not one of {EVIDENCE_KINDS}")
        if record.get("quality_validated") is not False:
            error(f"{label}: quality_validated must be False; this pipeline has not validated quality")
        if source_kind == "image_history":
            _check_image_history(record, label, error)
        elif source_kind == "video_trial_log":
            _check_single_path(record, label, error, warnings)
        elif source_kind == "video_order_exploration":
            _check_exploration(record, label, error)

    report["counts"] = {"records": len(records), "by_source_kind": kinds,
                        "video_records": sum(v for k, v in kinds.items() if k != "image_history"),
                        "image_history_records": kinds.get("image_history", 0)}
    if kinds.get("image_history"):
        report["limitations"].append(
            "Library contains image-domain history. It is retained as an explicit historical "
            "option and must not be counted as video experience.")
    if data.get("frozen_for") is None:
        report["limitations"].append("Library is not frozen for an evaluation; freeze before use")
    report["ok"] = not errors
    return report


def _check_attempt(attempt, label, error):
    failure = attempt.get("failure_kind")
    if attempt.get("outcome") == "failure":
        if failure not in FAILURE_KINDS:
            error(f"{label}: failure_kind {failure!r} is not in the taxonomy")
        bearing = attempt.get("quality_bearing")
        if bearing is not (failure in QUALITY_BEARING_FAILURES):
            error(f"{label}: quality_bearing={bearing!r} contradicts failure_kind={failure!r}")
        detail = attempt.get("failure_detail")
        if not isinstance(detail, dict):
            error(f"{label}: a failure must carry failure_detail")
    else:
        if failure is not None:
            error(f"{label}: successful attempt names failure_kind {failure!r}")
    timing = attempt.get("timing_seconds") or {}
    for stage, value in timing.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
            error(f"{label}: timing {stage}={value!r} is not a nonnegative number")
    quality = attempt.get("quality") or {}
    if quality.get("raw_score") is not None and not isinstance(quality["raw_score"], (int, float)):
        error(f"{label}: raw_score must be numeric or None")
    return attempt


def _check_single_path(record, label, error, warnings):
    if record.get("evidence_kind") != "single_path":
        error(f"{label}: a trial log is a single path, not an exploration")
    attempts = record.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        error(f"{label}: single-path record needs attempts")
        return
    for index, attempt in enumerate(attempts):
        _check_attempt(attempt, f"{label}.attempt[{index}]", error)
    failures = [a for a in attempts if a.get("outcome") == "failure"]
    tool_errors = [a for a in failures if a.get("failure_kind") == "tool_error"]
    quality = [a for a in failures if a.get("quality_bearing")]
    if tool_errors:
        warnings.append(f"{label}: {len(tool_errors)} tool error(s); those attempts say "
                        f"nothing about restoration quality")
    if quality:
        warnings.append(f"{label}: {len(quality)} ineffective-but-valid attempt(s)")


def _check_exploration(record, label, error):
    if record.get("evidence_kind") != "order_exploration":
        error(f"{label}: order_exploration record declares evidence_kind "
              f"{record.get('evidence_kind')!r}")
    orderings = record.get("orderings")
    if not isinstance(orderings, list) or len(orderings) < 2:
        error(f"{label}: exploration needs at least two orderings")
        return
    seen = set()
    for index, entry in enumerate(orderings):
        order = entry.get("order")
        if not isinstance(order, list) or not order:
            error(f"{label}.ordering[{index}]: order must be a nonempty list")
            continue
        key = tuple(order)
        if key in seen:
            error(f"{label}.ordering[{index}]: duplicate ordering {order}; it adds no evidence")
        seen.add(key)
        attempts = entry.get("attempts")
        if not isinstance(attempts, list) or not attempts:
            error(f"{label}.ordering[{index}]: needs attempts")
            continue
        for attempt_index, attempt in enumerate(attempts):
            _check_attempt(attempt, f"{label}.ordering[{index}].attempt[{attempt_index}]", error)
            if attempt.get("source_key") not in (None, record.get("source_key")):
                error(f"{label}.ordering[{index}]: attempt source_key differs from the record's; "
                      f"the orderings were not run on one input")


def _check_image_history(record, label, error):
    if record.get("domain") != "image":
        error(f"{label}: image history must declare domain='image'")
    if not record.get("origin"):
        error(f"{label}: image history needs an origin")
    if not isinstance(record.get("text"), str) or not record["text"].strip():
        error(f"{label}: image history needs its text")


def freeze(data, *, evaluation, path=None):
    """Pin a library to one evaluation and return the frozen payload.

    Once frozen, ``frozen_for`` is a nonempty evaluation id. ``assert_usable``
    then refuses any library whose digest differs from the one recorded when
    that evaluation started.
    """
    if not isinstance(evaluation, str) or not evaluation.strip():
        raise ExperienceError("Freezing requires a nonempty evaluation id")
    frozen = {k: v for k, v in data.items() if k != "content_sha256"}
    frozen["frozen_for"] = evaluation
    frozen["pinned"] = True
    frozen["content_sha256"] = library_digest(frozen)
    if path is not None:
        Path(path).write_text(json.dumps(frozen, indent=2, sort_keys=True, allow_nan=False))
    return frozen


def assert_usable(path, *, evaluation, expected_sha256=None):
    """Open a libraray for ``evaluation`` without letting it change mid-run.

    Two refusals, both deliberate:

    * the library is frozen for a *different* evaluation — using it is fine in
      principle, but not silently;
    * the library is frozen for this evaluation but its hash no longer matches
      the one taken when the evaluation started — that is test-result backflow.
    """
    from baseline.experience import load_library
    data = load_library(path)
    frozen_for = data.get("frozen_for")
    if frozen_for != evaluation:
        raise ExperienceError(
            f"Experience library is frozen for {frozen_for!r}, not {evaluation!r}")
    if expected_sha256 is not None and data["content_sha256"] != expected_sha256:
        raise ExperienceError(
            "Experience library changed during the evaluation it is frozen for; "
            "results could have flowed back into it")
    return data


def append_refused(path, *, evaluation):
    """Would adding a record to ``path`` be refused right now? Returns (bool, reason)."""
    from baseline.experience import load_library
    try:
        data = load_library(path, allow_unfrozen=True)
    except Exception as error:  # noqa: BLE001
        return True, f"library unreadable: {type(error).__name__}: {error}"
    frozen_for = data.get("frozen_for")
    if frozen_for is None:
        return False, "library is not frozen"
    if frozen_for == evaluation:
        return True, ("library is frozen for the evaluation currently running; "
                      "adding to it would let results flow back")
    return True, (f"library is frozen for {frozen_for!r}; freezing is not re-openable "
                  f"without an explicit new freeze")
