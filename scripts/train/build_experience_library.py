"""Build, audit and freeze a video experience library from run outputs.

No model is loaded and nothing is trained. Input is a directory of
``summary.json`` files produced by the closed loop (or a single one), plus
optionally a set of orderings of one input to merge into an exploration record.

Exit status is 0 only when the library audits clean and, with ``--freeze``, is
also frozen for the named evaluation.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from baseline.experience import (ExperienceError, attempts_from_trial_log, exploration_record,
                                 load_library, write_library)
from baseline.experience_audit import audit_library, freeze


def _summaries(root):
    root = Path(root)
    if root.is_file():
        return [root]
    found = sorted(root.rglob("summary.json"))
    # A batch summary is a nested per-case key; a case summary has trials.
    return [path for path in found if "trials" in json.loads(path.read_text())]


def _source_key(summary):
    """Content identity of the input, not its path.

    ``source_sha256`` is set by data preparation; without it the summary's own
    input directory name stands in, and the audit warns that it is a weak key.
    """
    digest = summary.get("source_sha256")
    if digest:
        return digest
    name = Path(summary.get("input", "")).name
    if not name:
        raise ExperienceError("Summary has neither source_sha256 nor an input path")
    return f"name:{name}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries", type=Path, required=True,
                        help="A summary.json or a directory searched recursively")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--explore-input", type=Path, default=None,
                        help="A directory whose case summaries share one input; merged "
                             "into one order_exploration record instead of single paths")
    parser.add_argument("--freeze-for", default=None,
                        help="Evaluation id this library is frozen for")
    parser.add_argument("--pinned", action="store_true")
    args = parser.parse_args()

    paths = _summaries(args.summaries)
    if not paths:
        raise SystemExit(f"No summary.json with trials under {args.summaries}")
    if args.explore_input:
        explore_paths = [p for p in _summaries(args.explore_input)
                         if Path(json.loads(p.read_text()).get("input", "")).name]
        explore = [attempts_from_trial_log(json.loads(p.read_text()), source_key=_source_key(
            json.loads(p.read_text()))) for p in explore_paths]
        explore = [record for record in explore if record["source_key"] == explore[0]["source_key"]]
        records = [exploration_record(explore, expected_orderings=None)]
    else:
        records = [attempts_from_trial_log(json.loads(path.read_text()),
                                           source_key=_source_key(json.loads(path.read_text())))
                   for path in paths]
    payload = write_library(records, args.output, pinned=args.pinned,
                            frozen_for=None, inputs=[{"path": str(p)} for p in paths])
    if args.freeze_for:
        payload = freeze(load_library(args.output, allow_unfrozen=True),
                         evaluation=args.freeze_for, path=args.output)
    report = audit_library(load_library(args.output, allow_unfrozen=True))
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
