"""Grouped statistics, source-grouped bootstrap intervals and the Markdown report.

Three rules drive every number here:

1. **Grouped resampling.** Multiple degradations of one source clip are not
   independent samples. Intervals resample *sources*, moving all of a source's
   cases together.
2. **Explicit denominators.** A mean is only reported with the count of paired
   cases that produced it. Cases without a valid final output never contribute a
   zero.
3. **Paired means.** Input, output and delta use the same case subset, so a
   delta is always a difference of two means over identical cases.

Nothing here imports torch or a model; all inputs are JSON records produced by
the other modules.
"""
from collections import Counter, defaultdict
import math
from pathlib import Path

import numpy as np

from baseline.benchmark.protocol import REPORT

FULL_REFERENCE = ("psnr", "ssim", "lpips")
NO_REFERENCE = ("maniqa", "clipiqa", "musiq")
# An improvement smaller than this is reported as "tie" rather than "better".
DEFAULT_TOLERANCES = {"psnr": 0.01, "ssim": 1e-4, "lpips": 1e-4}


# --- statistics -------------------------------------------------------------


def bootstrap_mean_ci(values_by_source, *, statistic=np.mean, samples=2000,
                      confidence=0.95, seed=0):
    """Cluster bootstrap over sources; ``values_by_source`` is a list of arrays.

    Returns ``(point, low, high)``. Fewer than two sources cannot define an
    interval; callers get ``None`` bounds and the point estimate.
    """
    groups = [np.asarray(values, dtype=float) for values in values_by_source if len(values)]
    if not groups:
        return None, None, None
    point = float(statistic(np.concatenate(groups)))
    if len(groups) < 2:
        return point, None, None
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        picked = rng.integers(0, len(groups), len(groups))
        sample = np.concatenate([groups[index] for index in picked])
        draws.append(float(statistic(sample)))
    alpha = (1 - confidence) / 2
    low, high = np.quantile(draws, [alpha, 1 - alpha])
    return point, float(low), float(high)


def _paired(records, metric, *, require=("input_metrics", "output_metrics")):
    """Cases where both sides of a comparison are defined."""
    selected = []
    for record in records:
        before = _metric(record.get("input_metrics"), metric)
        after = _metric(record.get("output_metrics"), metric)
        if before is None or after is None:
            continue
        selected.append((record, before, after))
    return selected


def _metric(report, metric):
    if not report:
        return None
    value = (report.get("metrics") or {}).get(metric)
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def _psnr_infinite(record, side):
    """Whether one side of a case was an exact reconstruction (PSNR=+inf).

    ``system.delta_block`` stores the resolved flag at the record's top level
    (``input_psnr_infinite``/``output_psnr_infinite``); a raw ``evaluate_frames``
    report carries it inside the metric report. Both are read so a hand-built or
    older record cannot silently hide a +inf case from the counts.
    """
    flag = record.get(f"{side}_psnr_infinite")
    if flag is None:
        flag = (record.get(f"{side}_metrics") or {}).get("psnr_infinite")
    return bool(flag)


def _group_means(pairs, *, by_source=True):
    groups = defaultdict(list)
    for record, before, after in pairs:
        key = record.get("source_key") if by_source else record.get("id")
        groups[key].append((before, after))
    return groups


def paired_block(records, metric, *, seed=0):
    """Input mean, output mean and paired delta over one identical case subset.

    Equal weight per video: each video contributes its own paired value. When a
    source has several degradations, the interval resamples sources rather than
    cases.
    """
    pairs = _paired(records, metric)
    if not pairs:
        return {"metric": metric, "defined": 0, "status": "no_paired_cases"}
    groups = _group_means(pairs)
    deltas_by_source = [np.array([after - before for before, after in rows])
                        for rows in groups.values()]
    point, low, high = bootstrap_mean_ci(deltas_by_source, seed=seed)
    total_infinite = sum(_psnr_infinite(record, "input") for record, _b, _a in pairs) \
        if metric == "psnr" else 0
    return {
        "metric": metric,
        "status": "ok",
        "defined": len(pairs),
        "input_mean": float(np.mean([before for _r, before, _a in pairs])),
        "output_mean": float(np.mean([after for _r, _b, after in pairs])),
        "delta_mean": point,
        "delta_ci95": [low, high] if low is not None else None,
        "ci_method": "source-cluster bootstrap, 2000 resamples, percentile",
        "sources": len(groups),
        "input_psnr_infinite_cases": total_infinite,
    }


def improvement_rates(records, *, tolerances=None, attempted=None):
    """Per-metric better/tie/worse counts and the unmeasurable remainder.

    ``records`` are the cases with valid outputs. ``attempted`` is the full case
    list, so the report can state how many attempts could not be measured at
    all instead of hiding them.
    """
    tolerances = {**DEFAULT_TOLERANCES, **(tolerances or {})}
    table = {}
    for metric, direction in (("psnr", 1), ("ssim", 1), ("lpips", -1)):
        better = tie = worse = 0
        measured = 0
        unmeasurable = []
        for record in records:
            before = _metric(record.get("input_metrics"), metric)
            after = _metric(record.get("output_metrics"), metric)
            if before is None or after is None:
                unmeasurable.append(record.get("id"))
                continue
            measured += 1
            change = direction * (after - before)
            if change > tolerances[metric]:
                better += 1
            elif change < -tolerances[metric]:
                worse += 1
            else:
                tie += 1
        attempted_count = len(attempted) if attempted is not None else len(records) + len(unmeasurable)
        table[metric] = {
            "attempted": attempted_count,
            "measured": measured,
            "unmeasurable": attempted_count - measured,
            "unmeasurable_ids": unmeasurable,
            "better": better, "tie": tie, "worse": worse,
            "better_fraction_measured": better / measured if measured else None,
            "better_fraction_attempted": better / attempted_count if attempted_count else None,
            "tolerance": tolerances[metric],
            "direction": "higher_is_better" if direction > 0 else "lower_is_better",
        }
    return table


def _field_value(record, field):
    """One grouping value, deriving the axes that are not stored directly.

    ``operation_count`` and ``rain`` are properties of ``operations``, not
    fields of the record. Deriving them here keeps the persisted record schema
    unchanged while letting the report stratify by the axes a reviewer asks
    for: single / 2-op / 3-op, and whether rain is in the recipe.
    """
    if field == "operation_count":
        operations = record.get("operations")
        return None if operations is None else str(len(operations))
    if field == "rain":
        operations = record.get("operations")
        return None if operations is None else ("rain" if "rain" in operations else "no_rain")
    return None if record.get(field) is None else str(record.get(field))


def _subgroup_fields(records):
    """The default breakdown, plus the axes the data actually supports.

    A ``gt_composite_v1`` run separates held-out cells and seen/unseen
    combinations; those are the axes an unseen-combination claim is read on, so
    they are reported whenever the records actually carry them. Operation count
    and the presence of rain are added because a single headline delta hides
    both: the composite cases and the rain cases behave differently, and a mean
    over all of them describes neither.
    """
    fields = ["geometry", "recipe", "severity"]
    for name in ("operation_count", "rain", "cell", "combo_seen"):
        if any(_field_value(record, name) is not None for record in records):
            fields.append(name)
    return tuple(fields)


def subgroup_blocks(records, fields=("geometry", "recipe", "severity")):
    """Paired statistics per degradation family, severity and stratum.

    A record whose derived value is unavailable is excluded from that dimension
    rather than grouped under a "None" bucket, which would put an unknown
    category into the table as if it were a category.
    """
    out = {}
    for field in fields:
        values = sorted({_field_value(record, field) for record in records
                         if _field_value(record, field) is not None})
        block = {}
        for value in values:
            subset = [record for record in records if _field_value(record, field) == value]
            block[value] = {
                "cases": len(subset),
                "sources": len({record.get("source_key") for record in subset}),
                "psnr": paired_block(subset, "psnr"),
                "ssim": paired_block(subset, "ssim"),
                "lpips": paired_block(subset, "lpips"),
            }
        out[field] = block
    return out


# --- system summary ---------------------------------------------------------


def dataset_split(record):
    """Which pool a case belongs to: ``train``, ``val`` or ``test``.

    The four ``gt_composite_v1`` cells are train / val / test_seen_combo /
    test_unseen_combo. The cell names are kept for the seen/unseen comparison,
    but the split is what decides which number is a result and which is a
    diagnostic: a mean over all four is mostly train data and must not be
    presented as the primary result.
    """
    cell = record.get("cell")
    if cell is None:
        return None
    return "test" if str(cell).startswith("test") else str(cell)


def split_blocks(records):
    """Paired statistics per dataset split, with test first."""
    blocks = {}
    for split in ("test", "val", "train"):
        subset = [record for record in records if dataset_split(record) == split]
        if not subset:
            continue
        blocks[split] = {
            "cases": len(subset),
            "sources": len({record.get("source_key") for record in subset}),
            "psnr": paired_block(subset, "psnr"),
            "ssim": paired_block(subset, "ssim"),
            "lpips": paired_block(subset, "lpips"),
            "improvement": improvement_rates(subset),
        }
    return blocks


def outcome_blocks(records, *, severe_negative_psnr=1.0):
    """The counts a mean over cases cannot show.

    A pipeline can improve the mean while leaving a fifth of the clips
    untouched and a handful much worse. Those three groups have different
    causes -- nothing routed, nothing accepted, something accepted that should
    not have been -- so they are counted separately, by id, with the threshold
    stated.
    """
    no_op, pending, severe = [], [], []
    for record in records:
        if record.get("no_op"):
            no_op.append(record.get("id"))
        if record.get("pending_tasks"):
            pending.append(record.get("id"))
        delta = _metric_from_delta(record, "psnr")
        if delta is not None and delta <= -severe_negative_psnr:
            severe.append({"id": record.get("id"), "delta_psnr": delta})
    return {
        "no_op": {"cases": len(no_op), "ids": no_op,
                  "definition": "no task was planned for the clip or any of its windows"},
        "pending": {"cases": len(pending), "ids": pending,
                    "definition": "at least one planned task was never accepted"},
        "severe_negative": {"cases": len(severe), "ids": severe,
                            "threshold_psnr": -severe_negative_psnr,
                            "definition": "final output at least this far below its own input"},
    }


def _metric_from_delta(record, metric):
    """The stored delta, or the difference of the two metric reports.

    ``delta`` is written by the system suite, but a record assembled elsewhere
    (or an older one) may only carry the two metric reports. Falling back to
    them keeps the threshold from silently matching nothing: a missing field
    would otherwise look like "no case was worse".
    """
    delta = record.get("delta") or {}
    value = delta.get(metric)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    before = _metric(record.get("input_metrics"), metric)
    after = _metric(record.get("output_metrics"), metric)
    if before is None or after is None:
        return None
    return after - before


def policy_record(records):
    """The loop policy the run used, taken from the cases themselves.

    A single run must not contain two policies: that means the code or the
    config changed midway, which is exactly the provenance defect the full-80
    run had. Mixed policies are reported as such rather than resolved to the
    first or the majority.
    """
    seen = {}
    for record in records:
        policy = record.get("closed_loop_policy")
        if policy is not None:
            key = repr(sorted(policy.items()))
            seen.setdefault(key, {"policy": policy, "cases": 0})["cases"] += 1
    if not seen:
        return {"status": "not_recorded",
                "note": "cases predate closed_loop_policy; the policy cannot be verified from them"}
    if len(seen) > 1:
        return {"status": "mixed", "variants": list(seen.values()),
                "note": "one run contains more than one policy; results are not attributable"}
    only = next(iter(seen.values()))
    return {"status": "single", **only}


def system_summary(records, *, config=None, protocol=None, tolerances=None):
    """All reported system views, computed from the persisted per-case records."""
    statuses = Counter(record.get("status") for record in records)
    valid = [record for record in records if record.get("output_exists")
             and record.get("status") not in ("error", "protocol_violation")]
    complete = [record for record in valid if record.get("status") == "complete"]
    invalid = [record for record in records if record not in valid]
    main = {
        "cases": len(valid),
        "sources": len({record.get("source_key") for record in valid}),
        "psnr": paired_block(valid, "psnr"),
        "ssim": paired_block(valid, "ssim"),
        "lpips": paired_block(valid, "lpips"),
        "improvement": improvement_rates(valid, tolerances=tolerances, attempted=records),
    }
    complete_only = {
        "cases": len(complete),
        "psnr": paired_block(complete, "psnr"),
        "ssim": paired_block(complete, "ssim"),
        "lpips": paired_block(complete, "lpips"),
    }
    behavior = {
        "tool_calls": sum(record.get("tool_calls") or 0 for record in records),
        "rejections": sum(record.get("rejections") or 0 for record in records),
        "rollbacks": sum(record.get("rollbacks") or 0 for record in records),
        "reschedules": sum(record.get("reschedules") or 0 for record in records),
        "no_op_cases": sum(bool(record.get("no_op")) for record in valid),
        "pipeline_seconds_total": sum(record.get("pipeline_seconds") or 0 for record in records),
    }
    timings = [record.get("pipeline_seconds") for record in records
               if record.get("pipeline_seconds") is not None]
    if timings:
        behavior["pipeline_seconds_mean"] = float(np.mean(timings))
    failures = Counter(record.get("failure") for record in invalid)
    # A case whose input and output are both exact reconstructions drops out of
    # the paired set entirely, so its +inf status would vanish from the report.
    # Count it here, over all valid cases, alongside the paired-side count.
    infinite = {"input_only": [], "output_only": [], "both": []}
    for record in valid:
        before = _psnr_infinite(record, "input")
        after = _psnr_infinite(record, "output")
        if before and after:
            infinite["both"].append(record.get("id"))
        elif after:
            infinite["output_only"].append(record.get("id"))
        elif before:
            infinite["input_only"].append(record.get("id"))
    return {
        "main": main,
        "complete_only": complete_only,
        "execution": {
            "attempted": len(records),
            "status_counts": dict(statuses),
            "valid_output_cases": len(valid),
            "incomplete_with_output": sum(record.get("status") == "incomplete" for record in valid),
            "protocol_violations": sum(record.get("status") == "protocol_violation" for record in records),
            "errors": sum(record.get("status") == "error" for record in records),
            "error_types": dict(failures),
            "error_ids": [record.get("id") for record in records
                          if record.get("status") == "error"],
            "psnr_infinite_cases": {key: len(ids) for key, ids in infinite.items()},
            "psnr_infinite_ids": infinite,
            "note": "main includes incomplete and rolled-back cases that still produced a "
                    "final output; complete_only is supplementary and has its own denominator; "
                    "errors contribute no quality value and are counted, never zero-filled",
        },
        "subgroups": subgroup_blocks(valid, fields=_subgroup_fields(valid)),
        "splits": split_blocks(valid),
        "outcomes": outcome_blocks(valid),
        "policy": policy_record(records),
        "behavior": behavior,
        "tolerances": {**DEFAULT_TOLERANCES, **(tolerances or {})},
        "quality_validated": bool(valid),
        "paper_comparable": False,
    }


# --- report -----------------------------------------------------------------


def _fmt(value, digits=4):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _paired_table(block):
    lines = ["| metric | cases | sources | input | output | delta | 95% CI (source bootstrap) |",
             "|---|---|---|---|---|---|---|"]
    for metric in ("psnr", "ssim", "lpips"):
        entry = block.get(metric, {})
        ci = entry.get("delta_ci95")
        lines.append(f"| {metric} | {entry.get('defined', 0)} | {entry.get('sources', 0)} "
                     f"| {_fmt(entry.get('input_mean'))} | {_fmt(entry.get('output_mean'))} "
                     f"| {_fmt(entry.get('delta_mean'))} "
                     f"| {'n/a' if not ci else f'[{_fmt(ci[0])}, {_fmt(ci[1])}]'} |")
    return lines


def _policy_section(policy):
    """State the loop policy before any number that depends on it.

    Two runs of the same pipeline with different trigger or acceptance policies
    are different systems. A report that puts their deltas side by side without
    naming the policy invites exactly the comparison that must not be made.
    """
    if not policy:
        return []
    status = policy.get("status")
    lines = ["## Closed-loop policy", ""]
    if status == "single":
        entry = policy["policy"]
        lines += [f"- trigger level: **{entry.get('trigger_level')}** "
                  f"(index {entry.get('trigger_index')} of {len(entry.get('severity_levels') or [])})",
                  f"- acceptance: **{entry.get('acceptance')}**",
                  f"- best recovery: **{entry.get('rollback_recovers_best')}**"
                  + (f" (min gain {entry.get('recovery_min_gain')} level)"
                     if entry.get("rollback_recovers_best") else ""),
                  f"- cases: {policy.get('cases')}", ""]
    elif status == "mixed":
        lines += [f"**This run contains {len(policy.get('variants') or [])} different policies.** "
                  "Its result cannot be attributed to any one of them; compare policies "
                  "across separate runs instead.", "",
                  "| policy | cases |", "|---|---|"]
        for variant in policy.get("variants") or []:
            lines.append(f"| `{variant['policy']}` | {variant['cases']} |")
        lines.append("")
    else:
        lines += [f"The policy was not recorded for these cases ({policy.get('note')}).", ""]
    return lines


def _split_sections(summary):
    """Test-only first; val and train as diagnostics with their own denominators.

    ``gt_composite_v1`` was not used to train any checkpoint, but that makes
    *no* cell a test of generality in the usual sense: the split only says which
    source clips the combination was seen on. Reporting all four cells as one
    number would weight the result towards the train pool (48 of 80 cases),
    which is why the primary table is the test pool alone.
    """
    splits = summary.get("splits") or {}
    lines = []
    if "test" not in splits:
        # A run without a test cell (a smoke subset, or a dataset without
        # splits) still needs a headline, so fall back to all valid cases --
        # and says so rather than calling it a test.
        lines += ["## Main result (diagnostic: no test split in this run)", ""]
        lines += _paired_table(summary["main"])
        lines += ["", _improvement_table(summary["main"]["improvement"]), ""]
        return lines
    test = splits["test"]
    lines += ["## Main result — test split (primary)", "",
              "Test pool: held-out source clips only. This is the number to quote.", ""]
    lines += _paired_table(test)
    lines += ["", _improvement_table(test["improvement"]), ""]
    others = [(name, block) for name, block in splits.items() if name != "test"]
    if others:
        lines += ["## Diagnostic splits (not a result)", ""]
        for name, block in others:
            lines += [f"### {name} — {block['cases']} cases, {block['sources']} sources", ""]
            lines += _paired_table(block)
            lines += [""]
    lines += ["## All cases, pooled (diagnostic)", "",
              "Pooled over every pool in the run. The mix of splits differs between "
              "runs, so this is for internal comparison, never a paper number.", ""]
    lines += _paired_table(summary["main"])
    lines += ["", _improvement_table(summary["main"]["improvement"]), ""]
    return lines


def _improvement_table(rates):
    lines = ["| metric | measured | unmeasurable | better | tie | worse | better (measured) "
             "| better (attempted) |", "|---|---|---|---|---|---|---|---|"]
    for metric, row in rates.items():
        lines.append(f"| {metric} | {row['measured']} | {row['unmeasurable']} | {row['better']} "
                     f"| {row['tie']} | {row['worse']} | "
                     f"{_fmt(row['better_fraction_measured'])} | "
                     f"{_fmt(row['better_fraction_attempted'])} |")
    return "\n".join(lines)


def _outcome_section(outcomes):
    """The three groups a mean hides: no-op, pending, and much-worse-than-input."""
    if not outcomes:
        return []
    no_op, pending, severe = outcomes["no_op"], outcomes["pending"], outcomes["severe_negative"]
    lines = ["## Cases a mean over cases would hide", "",
             "| group | cases | definition |", "|---|---|---|",
             f"| no-op | {no_op['cases']} | {no_op['definition']} |",
             f"| pending | {pending['cases']} | {pending['definition']} |",
             f"| severe negative | {severe['cases']} | {severe['definition']} "
             f"(PSNR threshold {severe['threshold_psnr']}) |", ""]
    if severe["ids"]:
        lines += ["Severe negative cases (final output worse than its own input):", "",
                  "| case | dPSNR |", "|---|---|"]
        lines += [f"| `{row['id']}` | {_fmt(row['delta_psnr'])} |" for row in severe["ids"]]
        lines.append("")
    return lines


def render_report(kind, summary, *, protocol=None):
    """A Markdown report built only from stored artifacts."""
    lines = [f"# Standard test report — {kind}", ""]
    if protocol:
        lines += [f"- mode: **{protocol.get('mode')}**",
                  f"- training performed: {protocol.get('training')}",
                  f"- test data used for checkpoint selection: "
                  f"{protocol.get('checkpoint_selection_used_test')}", ""]
    if kind == "system":
        execution = summary["execution"]
        lines += ["## Execution", "",
                  f"attempted **{execution['attempted']}**, valid outputs "
                  f"**{execution['valid_output_cases']}**, incomplete-with-output "
                  f"**{execution['incomplete_with_output']}**, protocol violations "
                  f"**{execution['protocol_violations']}**, errors **{execution['errors']}**", ""]
        dataset = (protocol or {}).get("dataset") or {}
        if dataset.get("gt_dataset"):
            gt = dataset["gt_dataset"]
            lines += ["Data: **gt_composite_v1** — audited before use"
                      f" (protocol {gt.get('protocol_version')}), manifest "
                      f"`{gt.get('sha256', '')[:12]}`; cells {dataset.get('cells')}, "
                      f"seen/unseen combinations {dataset.get('combo_seen_counts')}. "
                      "No checkpoint was trained on this dataset, so every cell is an "
                      "evaluation cell; seen and unseen combinations are compared in the "
                      "`combo_seen` subgroup, not assumed from a cell name.", ""]
        lines += _policy_section(summary.get("policy"))
        lines += _split_sections(summary)
        lines += _outcome_section(summary.get("outcomes"))
        lines += ["", f"## Complete-only (supplementary)", ""]
        lines += _paired_table(summary["complete_only"])
        lines += ["", f"complete-only cases: {summary['complete_only']['cases']}", ""]
        lines += ["## By degradation family (diagnostic, all cases)", ""]
        for field, groups in summary["subgroups"].items():
            lines += [f"### {field}", "", "| group | cases | sources | dPSNR | dSSIM | dLPIPS |",
                      "|---|---|---|---|---|---|"]
            for name, block in groups.items():
                lines.append(f"| {name} | {block['cases']} | {block['sources']} "
                             f"| {_fmt(block['psnr'].get('delta_mean'))} "
                             f"| {_fmt(block['ssim'].get('delta_mean'))} "
                             f"| {_fmt(block['lpips'].get('delta_mean'))} |")
            lines.append("")
        infinite = execution.get("psnr_infinite_cases") or {}
        if any(infinite.values()):
            lines += ["Exact-reconstruction PSNR is +inf, recorded as null with "
                      "`psnr_infinite`, excluded from means and never clipped to a ceiling."
                      f" Cases with an infinite **input** PSNR: {infinite.get('input_only', 0)}"
                      f" (+{infinite.get('both', 0)} where both sides are exact);"
                      f" infinite **output** PSNR: {infinite.get('output_only', 0)}"
                      f" (+{infinite.get('both', 0)}). Both-infinite cases cannot form a delta "
                      "and are listed in `metrics.json`, not averaged in.", ""]
    elif kind == "assessor":
        lines += ["## Agreement per set", "",
                  "| set | samples | source groups | SRCC | PLCC (raw) | KRCC | MAE | RMSE | status |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for name, block in summary["per_set"].items():
            metrics = block.get("metrics") or {}
            lines.append(f"| {name} | {block.get('samples')} | {block.get('source_groups')} "
                         f"| {_fmt(metrics.get('srcc'))} | {_fmt(metrics.get('plcc'))} "
                         f"| {_fmt(metrics.get('krcc'))} | {_fmt(metrics.get('mos_mae'))} "
                         f"| {_fmt(metrics.get('mos_rmse'))} | {block.get('status')} |")
        lines += ["", f"coverage: {_fmt(summary.get('coverage'))} "
                      f"({summary.get('valid')}/{summary.get('attempted')})", ""]
        if summary.get("pooled"):
            lines += [f"Cross-corpus pooling: **{summary['pooled']['status']}** — "
                      f"{summary['pooled']['reason']}", ""]
    elif kind == "identifier":
        core = summary.get("core") or {}
        lines += ["## Headline", "",
                  f"- samples: **{summary.get('samples')}** across "
                  f"**{summary.get('source_groups')}** source groups",
                  f"- parse failures: **{summary['reliability']['parse_failure_samples']}** "
                  f"({_fmt(summary['reliability']['parse_failure_rate'])})",
                  f"- exact match (all 8 labels): **{_fmt(core.get('exact_match'))}**",
                  f"- severity MAE (valid predictions only, n="
                  f"{summary['ordinal']['severity_mae_denominator']}): "
                  f"**{_fmt(summary['ordinal']['severity_mae'])}**", "",
                  "## Per category", "",
                  "| category | accuracy | balanced acc | macro F1 (present) | precision | recall "
                  "| presence F1 |", "|---|---|---|---|---|---|---|"]
        for name, block in summary["presence"].items():
            category = (core.get("per_category") or {}).get(name, {})
            lines.append(f"| {name} | {_fmt(category.get('accuracy'))} "
                         f"| {_fmt(category.get('balanced_accuracy'))} "
                         f"| {_fmt(block.get('f1'))} "
                         f"| {_fmt(block.get('precision'))} | {_fmt(block.get('recall'))} "
                         f"| {_fmt(block.get('f1'))} |")
        coverage = summary.get("combination_coverage") or {}
        lines += ["", f"Unseen combinations: **{coverage.get('unseen', 'unknown')}** "
                      f"{coverage.get('reason', '')}", ""]
    return "\n".join(lines) + "\n"


def write_report(kind, summary, run_dir, *, protocol=None):
    path = Path(run_dir) / REPORT
    path.write_text(render_report(kind, summary, protocol=protocol))
    return path
