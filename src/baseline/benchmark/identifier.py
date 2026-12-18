"""Identifier test on the project's independent synthetic test split.

The model is measured through real generation, never through teacher-forced
loss. Parsing failures, missing categories and illegal labels are counted as
wrong answers: they are removed from no accuracy denominator.

Core formulas (per-category accuracy, balanced accuracy, active-severity
accuracy, ordinal MAE over valid predictions, the confusion matrix with its
``invalid`` column, and exact match) come from
``baseline.training.identifier.identification_metrics``. This module only adds
the presence/recall family, the output-reliability taxonomy, grouping by
recipe/severity and per-sample provenance records. It does not re-derive any
existing metric.
"""
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import time

from baseline.benchmark.protocol import (
    ProtocolError, RunDirectory, build_protocol, identifier_manifest_protocol,
    identifier_provenance, label_key, leakage_report, write_json,
)
from baseline.agents.identifier import LEVELS, VIDEO_DEGRADATIONS
from baseline.data.identifier import IdentifierDataset, check_protocol

# "Present" is defined by the declared label protocol: the first level is the
# absent control (``none`` on the four-level scale, ``very low`` on the legacy
# five-level one) and every other level means the degradation is present.
ABSENT_LEVEL = LEVELS[0]

PARSE_ERROR_TYPES = ("empty_response", "unparseable_json", "not_an_object",
                     "missing_categories", "extra_categories", "duplicate_keys",
                     "illegal_label", "unknown")


def classify_parse_failure(raw, categories):
    """Name the failure mode of one raw answer without deciding pass/fail.

    ``Identifier.parse`` is still the authority on whether an answer is valid;
    this classification runs only on answers it rejected, to report *why*.
    """
    if raw is None:
        return "empty_response"
    text = str(raw).strip()
    if not text:
        return "empty_response"
    import re
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = "\n".join(text.splitlines()[1:-1]).strip()
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError, ValueError):
        return "unparseable_json"
    if not isinstance(parsed, dict):
        return "not_an_object"
    keys = set(parsed)
    expected = set(categories)
    if expected - keys:
        return "missing_categories"
    if keys - expected:
        return "extra_categories"
    if any(value not in LEVELS for value in parsed.values()):
        return "illegal_label"
    return "unknown"


class RawRecorder:
    """Record every generation attempt while keeping the real predictor in use."""

    def __init__(self, predict):
        self._predict = predict
        self.calls = []
        self.seconds = []

    def __call__(self, image, prompt):
        started = time.perf_counter()
        raw = self._predict(image, prompt)
        self.seconds.append(time.perf_counter() - started)
        self.calls.append(raw)
        return raw


def _prediction_dict(parsed):
    """``Identifier.evaluate`` returns ``[[(category, level), ...]]``."""
    if parsed is None:
        return None
    first = parsed[0] if isinstance(parsed, (list, tuple)) and parsed else parsed
    if isinstance(first, dict):
        return dict(first)
    return {name: level for name, level in first}


def recipe_of(operations):
    return tuple(operations or ())


def degradation_class(operations):
    count = len(operations or ())
    if count == 0:
        return "clean"
    return "single" if count == 1 else "mixed"


def evaluate(identifier, dataset, *, progress=None):
    """Generate one answer per test clip and return per-sample records.

    The loop mirrors ``baseline.training.identifier.evaluate_identifier`` (same
    generation call, same treatment of a schema failure as a wrong answer), but
    additionally keeps the raw answer, attempt timing and failure taxonomy.
    IO/model errors other than the parser's own schema failure still abort: they
    are execution failures, not identification errors.
    """
    if isinstance(identifier.predictor, RawRecorder):
        recorder = identifier.predictor
    else:
        recorder = RawRecorder(identifier.predictor or identifier._predict)
        identifier.predictor = recorder
    stride = identifier.cfg.get("sample_stride", 8)
    records = []
    for index in range(len(dataset)):
        sample = dataset[index]
        prediction, error, error_type = None, None, None
        recorder.calls, recorder.seconds = [], []
        started = time.perf_counter()
        try:
            prediction = _prediction_dict(
                identifier.evaluate(sample["frames"], stride, fps=sample["fps"]))
        except ValueError as exc:
            if not str(exc).startswith("Invalid local Qwen identification after retries"):
                raise
            error, error_type = str(exc), classify_parse_failure(
                recorder.calls[-1] if recorder.calls else None, identifier.degradations)
        elapsed = time.perf_counter() - started
        raw_attempts = list(recorder.calls)
        attempt_errors = []
        for raw in raw_attempts[:-1] if prediction is not None else raw_attempts:
            attempt_errors.append(classify_parse_failure(raw, identifier.degradations))
        records.append({
            "id": sample["id"],
            "source_key": label_key(sample.get("source_id"), sample.get("source_sha256"),
                                    sample.get("source_video")),
            "source_id": sample.get("source_id"),
            "target": sample["labels"],
            "prediction": prediction,
            "raw_answers": raw_attempts,
            "attempt_count": len(raw_attempts),
            "failed_attempt_types": attempt_errors,
            "error_type": error_type,
            "error": error,
            "elapsed_seconds": elapsed,
            "operations": list(sample.get("operations") or []),
            "severity": sample.get("severity"),
            "degradation_class": degradation_class(sample.get("operations")),
            "split": sample.get("split"),
        })
        if progress:
            progress({"phase": "identifier", "samples": index + 1,
                      "total_samples": len(dataset), "error_type": error_type})
    return records


def presence_metrics(targets, predictions, category, *, absent=ABSENT_LEVEL):
    """Detection metrics for "this degradation is present".

    Recall keeps *all* actual positives in its denominator, so an unparseable
    answer on a degraded clip is a miss. Specificity uses only valid answers:
    a failed answer neither detected nor falsely claimed a degradation, and
    counting it as a true negative would reward failure.
    """
    tp = fp = fn = tn = invalid = 0
    for target, prediction in zip(targets, predictions):
        actual = target[category] != absent
        if prediction is None:
            invalid += 1
            if actual:
                fn += 1
            continue
        predicted = prediction[category] != absent
        if actual and predicted:
            tp += 1
        elif actual:
            fn += 1
        elif predicted:
            fp += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall else None)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "invalid": invalid,
            "precision": precision, "recall": recall, "f1": f1,
            "recall_denominator": tp + fn, "specificity_denominator": tn + fp}


def _core_metrics(records):
    from baseline.training.identifier import identification_metrics
    targets = [row["target"] for row in records]
    predictions = [row["prediction"] for row in records]
    if not records:
        return None
    return identification_metrics(targets, predictions)


def _subgroup(records, key, value):
    return [row for row in records if row.get(key) == value]


def summarize(records, *, categories=None):
    """Grouped metrics over per-sample records (formal or smoke)."""
    categories = list(categories or VIDEO_DEGRADATIONS)
    total = len(records)
    if not total:
        raise ProtocolError("No identifier records to summarize")
    core = _core_metrics(records)
    targets = [row["target"] for row in records]
    predictions = [row["prediction"] for row in records]
    presence = {category: presence_metrics(targets, predictions, category)
                for category in categories}
    parse_failures = sum(row["prediction"] is None for row in records)
    invalid_samples = [row["id"] for row in records if row["prediction"] is None]
    attempt_types = Counter()
    attempts = 0
    for row in records:
        for error_type in row.get("failed_attempt_types", []):
            attempt_types[error_type] += 1
        attempts += row.get("attempt_count", 0)
    # Final-answer reliability. A retried attempt that failed before a valid
    # answer is counted at attempt level, not as a sample failure.
    final_missing = sum(row["prediction"] is not None
                        and set(row["prediction"]) != set(categories) for row in records)
    final_illegal = sum(row["prediction"] is not None
                        and any(value not in LEVELS for value in row["prediction"].values())
                        for row in records)
    latencies = [row["elapsed_seconds"] for row in records]
    ordinal_pairs = []
    for target, prediction in zip(targets, predictions):
        if prediction is None:
            continue
        for category in categories:
            ordinal_pairs.append(abs(LEVELS.index(target[category])
                                     - LEVELS.index(prediction[category])))
    groups = {}
    for field, values in (
            ("degradation_class", ("clean", "single", "mixed")),
            ("severity", tuple(LEVELS))):
        block = {}
        for value in values:
            subset = _subgroup(records, field, value)
            if not subset:
                continue
            block[value] = {"samples": len(subset), **_core_metrics(subset)}
        groups[field] = block
    return {
        "samples": total,
        "source_groups": len({row["source_key"] for row in records}),
        "core": core,
        "presence": presence,
        "reliability": {
            "parse_failure_samples": parse_failures,
            "parse_failure_rate": parse_failures / total,
            "invalid_samples": invalid_samples,
            "missing_category_samples": final_missing,
            "missing_category_rate": final_missing / total,
            "illegal_label_samples": final_illegal,
            "illegal_label_rate": final_illegal / total,
            "generation_attempts": attempts,
            "failed_attempts_by_type": dict(attempt_types),
            "attempt_failure_rate": (sum(attempt_types.values()) / attempts) if attempts else 0.0,
        },
        "ordinal": {
            "severity_mae": (sum(ordinal_pairs) / len(ordinal_pairs)) if ordinal_pairs else None,
            "severity_mae_denominator": len(ordinal_pairs),
            "note": "denominator is valid (parsed) predictions only; invalid answers are "
                    "excluded here and counted as errors in every accuracy metric",
        },
        "groups": groups,
        "timing": {
            "mean_seconds": statistics.fmean(latencies),
            "median_seconds": statistics.median(latencies),
            "p95_seconds": (sorted(latencies)[max(0, math.ceil(.95 * len(latencies)) - 1)]),
            "total_seconds": sum(latencies),
        },
    }


def combination_coverage(test_records, train_records, *, audit_path=None):
    """Which recipes appear in the test split, and whether they count as unseen.

    ``unseen`` may only be *confirmed* by the dedicated audited dataset
    (``scripts/eval/audit_unseen_combination_data.py``), whose report reproduces the
    split from its seed and verifies combination isolation. A plain train
    manifest is a weaker check — it says a recipe is absent from train, not that
    the dataset was built and audited for unseen-combination testing — so it is
    labelled ``weak_evidence`` rather than ``confirmed``.
    """
    def recipes(rows):
        return Counter(recipe_of(row.get("operations")) for row in rows)
    test = recipes(test_records)
    result = {"test_recipes": {"+".join(recipe) or "clean": count
                               for recipe, count in sorted(test.items())}}
    if audit_path is not None:
        path = Path(audit_path).expanduser().resolve()
        if not path.is_file():
            result.update(unseen="unknown", reason=f"audit report missing: {path}")
            return result
        audit = json.loads(path.read_text())
        result.update(
            unseen="confirmed" if audit.get("accepted") else "unknown",
            audit={"path": str(path), "accepted": audit.get("accepted"),
                   "ready": audit.get("ready"), "protocol": audit.get("protocol"),
                   "combination_identity": audit.get("combination_identity"),
                   "errors": (audit.get("errors") or [])[:5]},
            reason=None if audit.get("accepted") else
            "the unseen-combination audit did not reach full acceptance",
        )
        return result
    if train_records is None:
        result.update(unseen="unknown", reason="no training manifest or audit was available")
        return result
    train = recipes(train_records)
    unseen = [recipe for recipe in test if recipe not in train]
    result.update(
        unseen="weak_evidence" if unseen else "none",
        reason="recipes absent from the train manifest do not by themselves prove the "
               "split was designed for unseen-combination testing; run "
               "scripts/eval/audit_unseen_combination_data.py and pass its report",
        seen_recipes=["+".join(recipe) or "clean" for recipe in sorted(test) if recipe in train],
        unseen_recipes=["+".join(recipe) or "clean" for recipe in sorted(unseen)],
        test_samples_per_unseen_recipe={"+".join(recipe) or "clean": test[recipe]
                                        for recipe in sorted(unseen)},
    )
    return result


def run(config, *, output, resume=False, max_samples=None, device=None,
        progress=None):
    """Execute the identifier test and write the standard artifact set."""
    from baseline.data.identifier import assert_disjoint

    ident_cfg, config_path, _root = _load(config)
    if device:
        ident_cfg["device"] = device
    manifest = Path(config["manifest"]).expanduser().resolve()
    dataset = IdentifierDataset(manifest)
    check_protocol(dataset, ident_cfg)

    training_manifests = {}
    datasets = {"test": dataset}
    manifest_fallbacks = {}
    for name, key in (("train", "train_manifest"), ("val", "val_manifest")):
        path, recorded = _provenance_manifest(config, config_path, name, key,
                                              manifest=manifest)
        if recorded is not None:
            manifest_fallbacks[name] = recorded
        if path is not None:
            datasets[name] = IdentifierDataset(path)
            training_manifests[name] = (datasets[name].rows, path)
    # Project invariant: the five identity fields must not overlap.
    assert_disjoint(dataset, datasets.get("train"), datasets.get("val"))
    leakage = leakage_report(test_rows=dataset.rows,
                             training_manifests=training_manifests)

    mode = "smoke" if max_samples is not None else "formal"
    protocol_data = identifier_manifest_protocol(manifest)
    selection = _selection_audit(config_path, config)
    model = {"name": config.get("name", config_path.parent.name),
             "config": str(config_path), "training": selection}
    protocol = build_protocol(
        "identifier", mode=mode,
        dataset={"manifest": str(manifest), "sha256": _sha(manifest),
                 "rows": len(dataset.rows), "split": "test",
                 "synthesis_protocol": protocol_data,
                 "label_protocol": {"schema": "video8", "levels": LEVELS,
                                    "present_definition": f"level != {ABSENT_LEVEL!r}",
                                    "remapped_to_paper_levels": False},
                 "leakage": leakage,
                 "manifest_fallbacks": manifest_fallbacks},
        model=model,
        metrics=("accuracy", "balanced_accuracy", "macro_f1", "severity_mae",
                 "presence_precision_recall_f1", "exact_match",
                 "parse_failure_rate", "confusion_with_invalid"),
        selection_data=selection.get("selection_split"),
        test_protocol={"generation": True, "teacher_forcing": False,
                       "invalid_counted_wrong": True},
        extra={"max_samples": max_samples,
               "combination_coverage": combination_coverage(
                   dataset.rows, datasets["train"].rows if "train" in datasets else None,
                   audit_path=config.get("unseen_audit"))},
    )
    if leakage["leakage_detected"] and mode == "formal":
        raise ProtocolError(f"Source leakage blocks formal testing: {leakage['findings']}")
    provenance = identifier_provenance(ident_cfg, config_path)
    provenance["manifests"] = {name: {"path": str(ds.manifest), "sha256": _sha(ds.manifest),
                                      "rows": len(ds.rows)}
                               for name, ds in datasets.items()}
    provenance["benchmark_config"] = {"path": config["_path"],
                                      "sha256": config["_sha256"]}

    run_dir = RunDirectory(output, resume=resume)
    _prepare(run_dir, protocol, provenance, ident_cfg)
    records_file = "predictions.jsonl"
    done, malformed, duplicates = run_dir.read_records(records_file)
    if malformed or duplicates:
        raise ProtocolError(f"Existing records are not usable: malformed={malformed} "
                            f"duplicates={duplicates}")
    if max_samples is not None:
        dataset.rows = dataset.rows[:max_samples]
    pending = [row for row in dataset.rows if row["id"] not in done]
    if pending:
        # ``_identifier`` is a test seam only: the CLI never sets it, and a real
        # run always constructs the configured Qwen2.5-VL model.
        identifier = config.get("_identifier")
        if identifier is None:
            from baseline.agents.identifier import Identifier
            identifier = Identifier(ident_cfg)
        try:
            for row in pending:
                # One clip per generation call: a crash can never lose a finished
                # sample, and every stored record is immediately complete.
                new = evaluate(identifier, _SingleRowDataset(dataset, row))
                for record in new:
                    run_dir.append(records_file, record)
                    done[record["id"]] = record
                if progress:
                    progress({"phase": "identifier", "samples": len(done),
                              "total_samples": len(dataset.rows),
                              "error_type": new[0]["error_type"]})
        finally:
            # Free the GPU before metric work; the loop holds the only reference.
            if hasattr(identifier, "model"):
                identifier.model = None
            if hasattr(identifier, "processor"):
                identifier.processor = None
    ordered = [done[row["id"]] for row in dataset.rows if row["id"] in done]
    summary = summarize(ordered)
    summary["combination_coverage"] = protocol["extra"]["combination_coverage"]
    summary["protocol"] = {"mode": mode, "manifest": str(manifest),
                           "samples_expected": len(dataset.rows),
                           "samples_scored": len(ordered),
                           "source_isolation_checked": bool(training_manifests),
                           "leakage": leakage,
                           "selection": selection}
    write_json(run_dir.file("metrics.json"), summary)
    from baseline.benchmark.reporting import write_report
    write_report("identifier", summary, run_dir.path, protocol=protocol)
    return summary


# --- helpers ----------------------------------------------------------------


def _sha(path):
    from baseline.benchmark.protocol import file_sha256
    return file_sha256(path)


def _load(config):
    from baseline.benchmark.protocol import load_identifier_config
    return load_identifier_config(config["config"])


def _provenance_manifest(config, config_path, name, key, *, manifest=None):
    """Resolve a split manifest: explicit key, else training.json, else sibling.

    The exported ``training.json`` is a snapshot of training time, and the
    dataset may have been rebuilt under a new version since. A recorded path
    that no longer exists is therefore not followed: the sibling of the *test*
    manifest is used instead, and the stale value is returned separately so
    the protocol can show which side of the split each check used.

    Returns ``(resolved_path_or_None, stale_recorded_path_or_None)``.
    """
    training = Path(config_path).parent / "training.json"
    metadata = json.loads(training.read_text()) if training.is_file() else {}
    value = config.get(key) or metadata.get(f"{name}_manifest")
    if value:
        path = Path(value).expanduser().resolve()
        if path.is_file():
            return path, None
        if manifest is not None:
            sibling = manifest.parent / f"{name}.jsonl"
            if sibling.is_file():
                return sibling.resolve(), str(path)
        return None, str(path)
    if manifest is not None:
        sibling = manifest.parent / f"{name}.jsonl"
        if sibling.is_file():
            return sibling.resolve(), None
    return None, None


def _selection_audit(config_path, config):
    """Which split chose this checkpoint, read from the export metadata."""
    training = Path(config_path).parent / "training.json"
    metadata = json.loads(training.read_text()) if training.is_file() else {}
    best = Path(config_path).parent.parent / "best_checkpoint.txt"
    epoch_dir = Path(config_path).parent
    selected = None
    if best.is_file():
        selected = best.read_text().strip()
    audit = {
        "checkpoint": str(epoch_dir),
        "best_checkpoint": selected,
        "selected_this_checkpoint": (Path(selected).resolve() == epoch_dir.resolve()
                                     if selected else None),
        "selection_split": "val",
        "test_used_for_selection": metadata.get("test_used_for_selection"),
        "smoke_run": metadata.get("smoke_run"),
        "train_manifest": metadata.get("train_manifest"),
        "val_manifest": metadata.get("val_manifest"),
        "test_manifest": metadata.get("test_manifest"),
    }
    if audit["test_used_for_selection"] is not False and config.get("require_independent_test", True):
        raise ProtocolError(
            "Checkpoint export does not state test_used_for_selection=false; "
            "the evaluation would not be a held-out test")
    if audit["selected_this_checkpoint"] is False and config.get("require_best_checkpoint", False):
        raise ProtocolError(f"Evaluated checkpoint is not the recorded best: {selected}")
    return audit


class _SingleRowDataset:
    """One dataset row with the parent's manifest context (for ``evaluate``)."""

    def __init__(self, dataset, row):
        self.manifest = dataset.manifest
        self.rows = [row]

    def __len__(self):
        return 1

    def __getitem__(self, index):
        row = self.rows[index]
        from baseline.media import read_media
        frames, fps = read_media(row["video"], fps=row.get("fps", 24))
        if "fps" not in row or not math.isclose(fps, row["fps"], rel_tol=1e-6):
            raise ValueError("Manifest and decoded FPS disagree")
        return {**row, "frames": frames, "fps": fps}


def _prepare(run_dir, protocol, provenance, cfg):
    resolved = {"identifier": cfg}
    return run_dir.initialize(protocol, resolved, provenance)
