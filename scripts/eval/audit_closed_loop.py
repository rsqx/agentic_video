"""Re-derive a system run's failure structure from its own case/trial records.

The full-80 report summarised this run as "33 incomplete, 25 of them rain".
That reads as one failure mode. It is at least three:

* the Identifier routes nothing at all (empty agenda);
* the Identifier routes a task, the tools run, and none is accepted;
* some tasks are accepted and one is left pending.

They have different causes and different fixes, and a report that adds them
together cannot tell which fix worked. This script recomputes the split from
``cases.jsonl`` and the per-case ``summary.json`` the loop itself wrote, so the
numbers do not depend on anyone's reading of the markdown report.

Nothing here is estimated: every field comes from a stored record. Where a
record is missing (older runs predate ``decision_source``) it is reported as
unknown rather than inferred into the aggregate.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def _load_cases(run_dir):
    return [json.loads(line) for line in (run_dir / "cases.jsonl").read_text().splitlines()
            if line.strip()]


def _summary_for(run_dir, case_id):
    """The loop's own summary, which carries fields cases.jsonl does not copy."""
    matches = sorted((run_dir / "work" / case_id / "pipeline").glob("*/summary.json"))
    if not matches:
        return None
    return json.loads(matches[0].read_text())


def _ops_of(case):
    return list(case.get("operations") or [])


def _classify(summary):
    """One label per case, ordered so the earliest blocking cause wins.

    ``agenda_empty`` is not "no tool was accepted" -- no tool was ever asked.
    Conflating the two is what made 18 no-ops look like 18 tool failures.
    """
    if summary is None:
        return "no_summary"
    planned = summary.get("initial_plan") or any(
        window.get("initial_plan") for window in summary.get("windows", []))
    if summary.get("no_op", not planned):
        return "agenda_empty"
    statuses = Counter(t.get("status") for t in summary.get("trials", []))
    ran = sum(statuses[k] for k in ("accepted", "rejected", "scored", "executed"))
    if not summary.get("tool_calls", ran):
        return "agenda_but_no_tool_ran"
    if not summary.get("pending_tasks"):
        return "all_tasks_completed"
    if not summary.get("completed_tasks"):
        return "agenda_but_no_acceptance"
    return "partially_completed"


def _identity_output(case):
    """True when the pipeline returned the input unchanged.

    SSIM 1.0 and identical PSNR against GT means the written frames decode to
    the input pixels; comparing media directly would fail on mp4 round-trip
    noise that has nothing to do with the pipeline's decisions.
    """
    delta = case.get("delta") or {}
    return delta.get("psnr") == 0.0 and delta.get("ssim") == 0.0


CONSIDERED = ("accepted", "rejected")


def _decision_source(trial):
    """Who decided, for trials that carry a decision.

    A ``scored`` trial never reached a verdict -- ranking happened but the
    candidate was not selected, so the loop recorded no decision at all. That
    is not a missing field and must not be counted as one; only an
    accepted/rejected trial without ``decision_source`` is a record written
    before the field existed.
    """
    if trial.get("decision_source"):
        return trial["decision_source"]
    if trial.get("status") in CONSIDERED:
        return "unknown(legacy)"
    return "no_decision"


def _trial_rows(summary):
    rows = []
    for trial in summary.get("trials", []) if summary else []:
        assessment = trial.get("assessment") or {}
        rows.append({
            "round": trial.get("round"),
            "task": trial.get("task"),
            "tool": trial.get("tool"),
            "status": trial.get("status"),
            # Inferring "identifier" for a missing field would recreate the
            # exact conflation the field was added to prevent, so absence is
            # reported as absence.
            "decision_source": _decision_source(trial),
            "severity": trial.get("severity"),
            "identifier_severity": trial.get("identifier_severity"),
            "verification": trial.get("verification"),
            "selected": bool(trial.get("selected")),
            "assessor_raw": assessment.get("raw_score"),
            "assessor_band": assessment.get("severity"),
            # The band comes from a no-reference regression score. It is a
            # quality bucket, not a degradation diagnosis, so it is never
            # reported under the same name as an Identifier verdict.
            "assessor_is_proxy": assessment.get("severity_is_quality_proxy"),
        })
    return rows


def audit(run_dir, *, tie_epsilon=0.05):
    run_dir = Path(run_dir)
    cases = _load_cases(run_dir)
    classes = Counter()
    per_case = []
    op_stats = defaultdict(Counter)
    decisions = Counter()
    rejections = Counter()
    versions = Counter()

    for case in cases:
        case_id = case["id"]
        summary = _summary_for(run_dir, case_id)
        label = _classify(summary)
        classes[label] += 1
        delta = case.get("delta") or {}
        identity = _identity_output(case)
        psnr_delta = delta.get("psnr")
        tie = psnr_delta is not None and abs(psnr_delta) <= tie_epsilon
        trials = _trial_rows(summary)
        for trial in trials:
            decisions[trial["decision_source"]] += 1
            if trial["status"] == "rejected":
                rejections[trial["task"]] += 1
        for op in _ops_of(case):
            op_stats[op][label] += 1
        row = {
            "id": case_id,
            "cell": case.get("cell"),
            "combo_seen": case.get("combo_seen"),
            "operations": _ops_of(case),
            "declared_severity": case.get("severity"),
            "class": label,
            "pipeline_status": case.get("pipeline_status"),
            "initial_plan": (summary or {}).get("initial_plan", []),
            "completed_tasks": (summary or {}).get("completed_tasks", []),
            "pending_tasks": (summary or {}).get("pending_tasks", []),
            "delta_psnr": psnr_delta,
            "identity_output": identity,
            "psnr_tie": tie,
            "trials": trials,
        }
        per_case.append(row)

    return {
        "run": str(run_dir),
        "cases": len(cases),
        "classes": dict(classes),
        "identity_outputs": sum(row["identity_output"] for row in per_case),
        "psnr_ties": sum(row["psnr_tie"] for row in per_case),
        "decision_source": dict(decisions),
        "rejections_by_task": dict(rejections),
        "operations": {op: dict(counts) for op, counts in sorted(op_stats.items())},
        "per_case": per_case,
    }


def _render(report):
    lines = ["# Closed-loop audit", "", f"Run: `{report['run']}`", "",
             f"Cases: {report['cases']}", "", "## Failure classes", "",
             "| class | n | meaning |", "|---|---|---|"]
    meanings = {
        "agenda_empty": "Identifier routed nothing; no tool was ever asked",
        "agenda_but_no_tool_ran": "agenda non-empty, every trial errored or was cached",
        "agenda_but_no_acceptance": "tools ran, none passed acceptance",
        "partially_completed": "some tasks accepted, at least one left pending",
        "all_tasks_completed": "every planned task accepted",
        "no_summary": "no summary.json on disk",
    }
    for name, count in sorted(report["classes"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{name}` | {count} | {meanings.get(name, '')} |")
    lines += ["", f"Pixel-identical outputs: {report['identity_outputs']}",
              f"PSNR ties (|Δ|<=0.05): {report['psnr_ties']}", "",
              "## Decision source", "", "| source | trials |", "|---|---|"]
    for name, count in sorted(report["decision_source"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{name}` | {count} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="System run directory containing cases.jsonl")
    parser.add_argument("--output", type=Path, help="Write JSON here (defaults next to the run)")
    parser.add_argument("--markdown", type=Path, help="Write the summary table here")
    args = parser.parse_args()
    report = audit(args.run)
    output = args.output or (args.run / "closed_loop_audit.json")
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    if args.markdown:
        args.markdown.write_text(_render(report))
    print(json.dumps({k: v for k, v in report.items() if k != "per_case"},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
