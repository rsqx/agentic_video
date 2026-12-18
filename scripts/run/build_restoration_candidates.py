"""Build the restoration-video proxy dataset (candidate records) from run outputs.

Reads case ``report.json`` files: every saved candidate becomes one record under
one group per (source, degraded input). Labels are left unset by default — a
candidate produced by the pipeline has no human score, and inventing one would
make the corpus useless for its stated purpose.

``--labels`` supplies labels from an external file, each entry declaring whether
it is ``human_mos`` or ``iqa_pseudo``. The kind is a required field, so a
pseudo-label cannot be attached under the guise of MOS.

The output is named the restoration-video proxy dataset. It is not Res-VQ and
the builder refuses any output name that says otherwise.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from baseline.data.restoration_candidates import (DATASET_NAME, assert_dataset_name,
                                                  candidate_record, group_by_source)

REPORTS = ("report.json", "summary.json")


def _candidate_paths(report):
    """Candidate videos a trial produced, when the run saved them.

    Current runs persist only the case's final output; an intermediate trial's
    frames are dropped after scoring. So this yields nothing for most existing
    reports, and the caller falls back to the final output. Emitting a path that
    is not on disk would be worse than emitting one honest record.
    """
    for trial in report.get("trials") or []:
        for key in ("output", "output_path", "candidate", "saved_output"):
            value = trial.get(key)
            if isinstance(value, str) and value and Path(value).exists():
                yield trial, value


def _summary_of(report):
    path = report.get("summary")
    if isinstance(path, str) and Path(path).is_file():
        return json.loads(Path(path).read_text())
    return {}


def _final_candidate(report, summary):
    """The case's restored video, with the order that produced it as its variant."""
    output = summary.get("output") or report.get("output")
    if not isinstance(output, str) or not output or not Path(output).exists():
        return None
    executed = (summary.get("task_order") or {}).get("executed_order") or \
        summary.get("completed_tasks") or []
    return {"candidate": output,
            "tool": {"task": (summary.get("task_order") or {}).get("policy") or "pipeline",
                     "name": "pipeline", "variant": "+".join(executed) or None}}


def _source_of(report, degraded):
    """Stable identity of the clean source behind a degraded input.

    Reports name the clean ground truth when the benchmark provided one; that is
    the source the split must group on. Otherwise the parent directory of the
    degraded clip stands in, and the provenance says the key is weaker.
    """
    if report.get("gt"):
        return str(report["gt"])
    if report.get("source_video"):
        return str(report["source_video"])
    return str(Path(degraded).parent)


def _load_labels(path):
    """Explicit labels keyed by candidate path; unlisted candidates stay unlabelled."""
    if path is None:
        return {}
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise SystemExit(f"{path} must map candidate paths to label objects")
    for key, value in data.items():
        if not isinstance(value, dict) or "label_source" not in value:
            raise SystemExit(f"{key}: label entry needs a label_source")
    return data


def _record(source, degraded, candidate, tool, seed, labels):
    given = labels.get(str(candidate), {})
    return candidate_record(
        group_id=Path(degraded).name, source=source, degraded=str(degraded),
        candidate=str(candidate), tool=tool,
        label_source=given.get("label_source", "none"), label=given.get("label"),
        rank=given.get("rank"), seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True,
                        help="A report directory searched for case reports")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-name", default=DATASET_NAME)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--labels", type=Path, default=None,
                        help="JSON mapping candidate path -> {label_source, label, rank}. "
                             "Each entry declares its own kind, so human MOS and a "
                             "pseudo-label can never be attached by accident")
    args = parser.parse_args()
    assert_dataset_name(args.dataset_name)
    labels = _load_labels(args.labels)

    records, skipped, final_only = [], [], []
    for path in sorted(Path(args.reports).rglob("report.json")):
        report = json.loads(path.read_text())
        degraded = report.get("input")
        if not degraded:
            skipped.append({"report": str(path), "reason": "no input"})
            continue
        source = _source_of(report, degraded)
        emitted = 0
        for trial, candidate in _candidate_paths(report):
            tool = trial.get("tool")
            if not tool:
                continue
            records.append(_record(source, degraded, str(candidate),
                                   {"task": trial.get("task", "unknown"), "name": tool},
                                   report.get("seed"), labels))
            emitted += 1
        if not emitted:
            final = _final_candidate(report, _summary_of(report))
            if final is None:
                skipped.append({"report": str(path), "reason": "no saved candidate video"})
                continue
            records.append(_record(source, degraded, final["candidate"], final["tool"],
                                   report.get("seed"), labels))
            final_only.append({"report": str(path),
                               "note": "only the final pipeline output was saved; the "
                                       "intermediate trial candidates no longer exist"})
    if not records:
        raise SystemExit(f"Found no candidate outputs under {args.reports}; "
                         f"skipped: {json.dumps(skipped)[:400]}")

    # Grouped split proves the property instead of assuming it.
    splits = group_by_source(records, seed=args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in splits.items():
        (args.output / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    provenance = {
        "dataset_name": args.dataset_name,
        "schema_version": records[0]["schema_version"],
        "paper_comparable": False,
        "note": ("Proxy corpus of restoration candidates. Not Res-VQ: it has no human "
                 "MOS from that source, and candidate labels default to none."),
        "grouping": "split by source; candidates of one source never cross splits",
        "seed": args.seed,
        "counts": {name: len(rows) for name, rows in splits.items()},
        "skipped": skipped,
        "final_output_only": final_only,
        "label_sources": sorted({row["label_source"] for row in records}),
        "labels_supplied": len(labels),
    }
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
