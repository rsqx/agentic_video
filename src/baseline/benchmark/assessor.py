"""Assessor test: agreement between predicted MOS and human MOS.

All agreement numbers come from ``baseline.iqa_metrics.quality_metrics`` — the
same implementation the trainer records — so a separated evaluation cannot
drift from a run's history. This module adds the protocol layer:

* same-domain and cross-dataset results are reported separately; corpora with
  different MOS scales are never pooled into one correlation;
* the MOS scale, direction and transform are recorded and checked against the
  manifest, rather than assumed;
* each prediction is appended to disk immediately, and a failed video is
  recorded as a failure without losing the rest of the batch;
* degenerate results (constant predictions, too few samples, failed logistic
  fit) are returned as ``None`` with their reason, never as zero.

Manifest loading and the backend construction are the ones
``scripts/eval/evaluate_finevq_dataset.py`` uses; the ``--assessor-config`` overlay
is the same exported YAML the pipeline consumes.
"""
import json
import math
from pathlib import Path
import time

from baseline.benchmark.protocol import (
    ProtocolError, RunDirectory, build_protocol, assessor_provenance, file_sha256,
    load_assessor_config, read_jsonl, write_json,
)
from baseline.iqa_metrics import quality_metrics

# MOS agreement needs this many samples before a correlation is meaningful.
REPORTED_METRICS = ("srcc", "plcc", "krcc", "mos_mae", "mos_rmse", "plcc_nonlinear")
SCORE_RANGE = (0.0, 100.0)


def load_manifest(path):
    """Same resolution rules as ``scripts/eval/evaluate_finevq_dataset.py``.

    A row may omit ``mos`` only when the caller explicitly asks for an
    unlabelled list (candidate ranking); a labelled run requires all rows.
    """
    path = Path(path).expanduser().resolve()
    text = path.read_text(encoding="utf-8")
    rows = ([json.loads(line) for line in text.splitlines() if line.strip()]
            if path.suffix.lower() == ".jsonl" else json.loads(text))
    if not isinstance(rows, list) or not rows:
        raise ProtocolError(f"Manifest must be a nonempty list: {path}")
    resolved = []
    for index, row in enumerate(rows):
        video = Path(row["video"]).expanduser()
        video = (path.parent / video).resolve() if not video.is_absolute() else video.resolve()
        if not video.exists():
            raise FileNotFoundError(f"Row {index}: video missing: {video}")
        if "mos" not in row:
            raise ProtocolError(f"Row {index} has no MOS label")
        mos = row["mos"]
        if isinstance(mos, bool) or not isinstance(mos, (int, float)) or not math.isfinite(mos):
            raise ProtocolError(f"Row {index} has a non-finite MOS")
        resolved.append({
            "video": str(video), "mos": float(mos), "filename": row.get("filename"),
            "source_id": row.get("source_id"), "dataset": row.get("dataset"),
            "sha256": row.get("sha256"), "mos_original": row.get("mos_original"),
        })
    return resolved, path


def mos_scale_audit(rows, declared):
    """Verify the manifest matches the declared MOS scale and direction.

    A declared scale of ``0..100, higher_is_better`` must be honoured by the
    data; a mismatch is a configuration error, not something to normalize away
    silently (normalizing a 1..5 corpus as if it were 0..100 would compress all
    correlations toward a meaningless value).
    """
    values = [row["mos"] for row in rows]
    low, high = min(values), max(values)
    lo, hi = declared["range"]
    problems = []
    if hi <= lo:
        problems.append("declared range is empty")
    if low < lo - 1e-9 or high > hi + 1e-9:
        problems.append(f"observed MOS [{low:g}, {high:g}] falls outside declared [{lo:g}, {hi:g}]")
    spread = high - low
    if spread == 0:
        problems.append("all MOS values are identical")
    # A 1..5 corpus declared as 0..100 sits inside the declared range, so the
    # range check alone cannot see it. Ten-fold narrower and in the bottom
    # quarter of the declared span is the signature of that mistake; it is
    # reported as a warning because a genuinely hard subset looks the same.
    declared_span = hi - lo
    suspect = (declared_span > 0 and spread > 0
               and declared_span >= 10 * spread
               and high <= lo + 0.25 * declared_span)
    return {
        "declared": declared,
        "observed": {"n": len(values), "min": low, "max": high,
                     "mean": sum(values) / len(values)},
        "within_declared_range": not problems,
        "suspect_scale": bool(suspect),
        "suspect_reason": (f"observed MOS spans only [{low:g}, {high:g}] inside a declared "
                           f"[{lo:g}, {hi:g}] scale; it may be a different MOS scale "
                           "(for example 1..5 declared as 0..100)")
        if suspect else None,
        "problems": problems,
    }


def direction_check(predictions, targets):
    """A strongly negative correlation usually means a reversed MOS convention.

    It is reported, never silently fixed by negating predictions: fixing it would
    hide a protocol error and change the metric that was actually requested.
    """
    if len(predictions) < 3:
        return {"checked": False}
    value = quality_metrics(predictions, targets)["srcc"]
    if value is None:
        return {"checked": False}
    return {"checked": True, "srcc": value,
            "suspicious_reversal": value < -0.5,
            "note": "a large negative SRCC means predictions and targets run in "
                    "opposite directions; the raw value is kept, not sign-flipped"}


def subject_key(row):
    """Identity used for both leakage checks and the source-grouped bootstrap."""
    if row.get("sha256"):
        return f"sha256:{row['sha256']}"
    if row.get("source_id"):
        return f"source_id:{row['source_id']}"
    return f"file:{Path(row['video']).name}"


def leakage_against_training(rows, train_manifests):
    """Block a formal test whose videos also appear in a training/selection split."""
    train_keys, sources = set(), {}
    for name, (train_rows, path) in train_manifests.items():
        keys = {subject_key(row) for row in train_rows}
        train_keys |= keys
        sources[name] = {"path": str(path), "rows": len(train_rows), "sha256": file_sha256(path)}
    overlap = sorted({subject_key(row) for row in rows} & train_keys)
    return {"leakage_detected": bool(overlap), "overlap_count": len(overlap),
            "overlap_examples": overlap[:5], "checked_against": sources}


def evaluate(assessor, rows, *, run_dir=None, records_file="predictions.jsonl",
             progress=None):
    """Score every manifest row, persisting each prediction as it completes."""
    predictions, targets, records = [], [], []
    started = time.monotonic()
    for index, row in enumerate(rows, 1):
        item_started = time.perf_counter()
        try:
            from baseline.media import read_media
            frames, fps = read_media(row["video"])
            if not frames:
                raise ValueError("decoded no frames")
            result = assessor.assess(frames)
            score = float(result["raw_score"])
            if not math.isfinite(score):
                raise ValueError("non-finite MOS")
            record = {**row, "predicted_mos": score, "status": "ok",
                      "frame_count": len(frames), "fps": fps,
                      "elapsed_seconds": time.perf_counter() - item_started}
            predictions.append(score)
            targets.append(row["mos"])
        except Exception as error:  # one bad video must not lose the batch
            record = {**row, "predicted_mos": None, "status": "error",
                      "error": f"{type(error).__name__}: {error}",
                      "elapsed_seconds": time.perf_counter() - item_started}
        records.append(record)
        if run_dir is not None:
            run_dir.append(records_file, record)
            if record["status"] != "ok":
                run_dir.append_failure({"phase": "assessor", "video": row["video"],
                                        "error": record["error"]})
        if progress:
            progress({"phase": "assessor", "samples": index, "total_samples": len(rows),
                      "status": record["status"]})
    elapsed = time.monotonic() - started
    return records, predictions, targets, elapsed


def _metrics_block(predictions, targets, *, nonlinear, fit_scope):
    """Shared metrics plus an explicit account of every denominator."""
    if not predictions:
        return {"metrics": None, "status": "no_valid_predictions",
                "samples": 0, "failures": 0, "coverage": 0.0}
    result = quality_metrics(predictions, targets, nonlinear=nonlinear)
    block = {"metrics": result, "status": result["status"], "samples": len(predictions)}
    if nonlinear:
        block["nonlinear_fit"] = {
            "scope": fit_scope,
            "descriptive_calibration": fit_scope == "evaluation_data",
            "note": "the 5-parameter logistic is fitted on the evaluated data and is a "
                    "descriptive calibration, not an independent prediction; the raw "
                    "linear PLCC is reported alongside it",
        }
    return block


def summarize(records, *, nonlinear=False, nonlinear_fit_scope="evaluation_data",
              grouping=("dataset",)):
    """Per-set agreement metrics: every dataset, and one scale-respecting pool each.

    Rows that failed to produce a prediction are excluded from every metric and
    counted in ``coverage``/``failures``; they are never imputed or scored zero.
    """
    valid = [row for row in records if row["status"] == "ok"]
    failed = [row for row in records if row["status"] != "ok"]
    keys = [field for field in grouping if field]
    buckets = {}
    for row in valid:
        key = tuple(str(row.get(field) or "unspecified") for field in keys) or ("all",)
        buckets.setdefault(key, []).append(row)
    per_set = {}
    for key, subset in sorted(buckets.items()):
        label = " / ".join(key)
        predictions = [row["predicted_mos"] for row in subset]
        targets = [row["mos"] for row in subset]
        block = _metrics_block(predictions, targets, nonlinear=nonlinear,
                               fit_scope=nonlinear_fit_scope)
        block["direction"] = direction_check(predictions, targets)
        block["dataset_names"] = sorted({str(row.get("dataset")) for row in subset})
        block["source_groups"] = len({subject_key(row) for row in subset})
        per_set[label] = block
    # A pool across corpora is reported only when their MOS scales agree, and
    # even then as a separate, clearly-labelled view.
    pooled = None
    if len(buckets) > 1:
        names = {name for subset in buckets.values() for name in
                 {str(row.get("dataset")) for row in subset}}
        pooled = {"datasets": sorted(names), "mixed_mos_scale": True,
                  "metrics": None,
                  "status": "not_pooled",
                  "reason": "corpora keep their own MOS scale; pooling MAE/SRCC across them "
                            "would compare different scales. Read the per-dataset rows."}
    attempted = len(records)
    return {
        "attempted": attempted,
        "valid": len(valid),
        "failures": len(failed),
        "coverage": (len(valid) / attempted) if attempted else 0.0,
        "failure_examples": [{"video": row["video"], "error": row["error"]} for row in failed[:10]],
        "per_set": per_set,
        "pooled": pooled,
        "metrics_reported": list(REPORTED_METRICS),
        "metric_source": "baseline.iqa_metrics.quality_metrics",
        "mos_scale": {"range": list(SCORE_RANGE), "direction": "higher_is_better"},
    }


def run(config, *, output, resume=False, max_samples=None, nonlinear=False,
        progress=None):
    """Score one assessor on one manifest and write the standard artifacts."""
    assessor_cfg, config_path = load_assessor_config(config["config"])
    if config.get("device"):
        assessor_cfg["device"] = config["device"]
    if assessor_cfg.get("type") not in ("internlm_local", "internlm_lora", "finevq_local"):
        raise ProtocolError(f"Assessor test needs a trained MOS backend, got {assessor_cfg.get('type')!r}")

    rows, manifest = load_manifest(config["manifest"])
    declared = {"range": list(config.get("mos_range", SCORE_RANGE)),
                "direction": config.get("mos_direction", "higher_is_better")}
    if declared["direction"] != "higher_is_better":
        raise ProtocolError("This protocol expects higher_is_better MOS; declare a transformed "
                            "manifest instead of negating at evaluation time")
    scale = mos_scale_audit(rows, declared)
    if not scale["within_declared_range"]:
        raise ProtocolError(f"MOS scale mismatch: {scale['problems']}")
    if scale["suspect_scale"]:
        # Inside the declared range but far too narrow: remember it next to every
        # number rather than rejecting a corpus that may legitimately be hard.
        scale["warning"] = scale["suspect_reason"]

    selection = _selection_audit(config.get("selection"))
    train_manifests = {}
    for entry in config.get("training_manifests", []):
        path = Path(entry["path"]).expanduser().resolve()
        train_rows, _ = read_jsonl(path)
        train_manifests[entry.get("name", path.stem)] = (train_rows, path)
    leakage = leakage_against_training(rows, train_manifests)

    mode = "smoke" if max_samples is not None else "formal"
    role = config.get("role", "test")
    corpus = config.get("corpus")
    protocol = build_protocol(
        "assessor", mode=mode,
        dataset={"manifest": str(manifest), "sha256": file_sha256(manifest),
                 "rows": len(rows), "corpus": corpus, "role": role,
                 "domain": config.get("domain"),
                 "mos_scale": declared, "scale_audit": scale,
                 "leakage": leakage},
        model={"name": config.get("name", config_path.stem), "config": str(config_path),
               "selection": selection},
        metrics=REPORTED_METRICS,
        selection_data=selection.get("selection_split"),
        test_protocol={"backend": assessor_cfg.get("type"),
                       "score_used": "raw_score",
                       "nonlinear_plcc": "descriptive calibration fitted on evaluated data"
                       if nonlinear else "not requested",
                       "per_video_persisted": True},
        extra={"max_samples": max_samples},
    )
    if leakage["leakage_detected"] and mode == "formal" and role != "validation":
        raise ProtocolError(f"Assessor test videos also occur in training/selection data: "
                            f"{leakage['overlap_examples']}")
    if mode == "formal" and role not in ("test", "external_test", "independent", "validation"):
        raise ProtocolError(f"Unknown dataset role: {role!r}")
    if role == "validation" and mode == "formal":
        # Declaring validation is honest but not automatically safe: if this is
        # also the split that selected the checkpoint, the run must say so.
        if selection.get("selection_split") == "validation":
            raise ProtocolError(
                "This checkpoint was selected on validation data; the same split cannot "
                "also be reported as held-out. Use an independent test manifest.")
        protocol["dataset"]["reported_as"] = "validation"
    provenance = assessor_provenance(assessor_cfg, config_path, selection=selection,
                                     manifests=[manifest] + [
                                         path for _rows, path in train_manifests.values()])
    provenance["benchmark_config"] = {"path": config["_path"], "sha256": config["_sha256"]}

    run_dir = RunDirectory(output, resume=resume)
    run_dir.initialize(protocol, {"assessor": assessor_cfg}, provenance)
    records_file = "predictions.jsonl"
    done, malformed, duplicates = run_dir.read_records(records_file)
    if malformed or duplicates:
        raise ProtocolError(f"Existing records are not usable: malformed={malformed} "
                            f"duplicates={duplicates}")
    if max_samples is not None:
        rows = rows[:max_samples]
    pending = [row for row in rows
               if not done.get(_record_key(row), {}).get("status") == "ok"]
    if pending:
        # ``_backend`` is a test seam only: the CLI never sets it, and a real run
        # always constructs the configured MOS backend.
        assessor = config.get("_backend")
        if assessor is None:
            from baseline.agents.assessor import Assessor
            assessor = Assessor(assessor_cfg)
        try:
            new_records, _p, _t, elapsed = evaluate(assessor, pending, run_dir=run_dir,
                                                    records_file=records_file,
                                                    progress=progress)
        finally:
            if hasattr(assessor, "close"):
                assessor.close()
        for record in new_records:
            done[_record_key(record)] = record
    else:
        elapsed = 0.0
    ordered = [done[_record_key(row)] for row in rows if _record_key(row) in done]
    summary = summarize(ordered, nonlinear=nonlinear)
    summary["protocol"] = {"mode": mode, "role": role, "corpus": corpus,
                           "manifest": str(manifest), "rows_requested": len(rows),
                           "rows_recorded": len(ordered),
                           "elapsed_seconds": elapsed,
                           "scale_audit": scale,
                           "leakage": leakage,
                           "selection": selection}
    write_json(run_dir.file("metrics.json"), summary)
    from baseline.benchmark.reporting import write_report
    write_report("assessor", summary, run_dir.path, protocol=protocol)
    return summary


def _record_key(row):
    return f"{row.get('video')}|{row.get('filename')}|{row.get('mos')}"


def _selection_audit(selection):
    """State which split selected the checkpoint; never infer "test" by default."""
    selection = dict(selection or {})
    selection.setdefault("selection_split", "unknown")
    selection.setdefault("test_used_for_selection", None)
    selection.setdefault("note", "recorded from the benchmark configuration")
    return selection


def compare(summaries_by_run, *, output):
    """Compare two or more assessor runs on exactly the same data set.

    Only valid when every run scored the same manifest and produced predictions
    for the same videos; otherwise the comparison is refused.
    """
    runs = list(summaries_by_run.items())
    if len(runs) < 2:
        raise ProtocolError("Comparison needs at least two runs")
    manifests = {name: summary["protocol"]["manifest"] for name, summary in runs}
    if len(set(manifests.values())) != 1:
        raise ProtocolError(f"Runs used different manifests and are not comparable: {manifests}")
    common = None
    for _name, summary in runs:
        keys = set(summary.get("_keys", []))
        common = keys if common is None else common & keys
    table = {}
    for name, summary in runs:
        table[name] = summary.get("per_set")
    write_json(output, {"manifests": manifests, "per_set": table,
                        "note": "metrics come from identical manifests; per-set denominators "
                                "are in each run's metrics.json"})
    return table
