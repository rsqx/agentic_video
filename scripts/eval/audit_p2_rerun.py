"""P2 targeted re-run audit: worker teardown, DSTNet extents, failure resolution.

This is audit-time tooling layered on the frozen :func:`baseline.audit.audit_run`
report. It adds the three dimensions the P2 re-run has to evidence and leaves the
integrity/branch/metric denominators exactly as the base audit computes them:

1. worker teardown records for every trial (process-group reap + GPU release),
2. DSTNet input/output extents and FPS on the case that used to crash,
3. whether the specific failures seen in the baseline run are gone.

Read-only; no model loading, no GPU.

    PYTHONDONTWRITEBYTECODE=1 /data1/rrj/conda_envs/agentic_video/bin/python -B \
      scripts/eval/audit_p2_rerun.py \
      --run-dir experiments/reproduction/p1-agent2-v5-rerun \
      --manifest experiments/reproduction/p0-20261028-agent2-v5-rerun/manifest.json \
      --snapshot experiments/reproduction/p0-20261028-agent2-v5-rerun/snapshot.json \
      --baseline-run experiments/reproduction/p1-agent2-v4 \
      --output experiments/reproduction/p1-agent2-v5-rerun-audit.json
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from baseline.audit import audit_run, audit_exit_code

DSTNET_PREFIX = "dstnet"


def _read_jsonl(path):
    rows = []
    if not Path(path).is_file():
        return rows
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _read_json(path):
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}


def _frame_extent(directory):
    """Spatial extent of a clip directory, read from one PNG header."""
    from PIL import Image
    files = sorted(p for p in Path(directory).glob("*.png"))
    if not files:
        return None
    with Image.open(files[0]) as image:
        return list(image.size)  # (width, height)


def _work_dir(run_dir, record):
    return Path(run_dir) / str(record.get("variant")) / str(record.get("id")) / str(record.get("id"))


def worker_cleanup_evidence(records):
    """Every executed trial should carry the teardown record of its worker."""
    trials, missing = [], []
    for record in records:
        for trial in record.get("trials") or []:
            if not isinstance(trial, dict) or "tool" not in trial:
                continue
            cleanup = trial.get("worker_cleanup")
            entry = {"variant": record.get("variant"), "id": record.get("id"),
                     "round": trial.get("round"), "task": trial.get("task"),
                     "tool": trial.get("tool"), "status": trial.get("status"),
                     "cleanup": cleanup}
            if isinstance(cleanup, dict):
                trials.append(entry)
            else:
                # Tools short-circuited before spawning a worker (cached failure,
                # unavailable, no candidates) legitimately have no teardown.
                missing.append(entry)
    executed = [row for row in trials if row["status"] != "cached_failure"]
    confirmed = [row for row in executed if row["cleanup"].get("gpu_release_confirmed") is True]
    leftovers = [row for row in executed if row["cleanup"].get("process_group_leftovers")]
    unconfirmed = [row for row in executed if row["cleanup"].get("gpu_release_confirmed") is not True]
    return {
        "trials_with_cleanup_record": len(trials),
        "trials_without_cleanup_record": len(missing),
        "executed_trials": len(executed),
        "gpu_release_confirmed": len(confirmed),
        "gpu_release_unconfirmed": [
            {"id": row["id"], "tool": row["tool"], "status": row["status"],
             "reason": row["cleanup"].get("gpu_release_reason"),
             "pids": row["cleanup"].get("gpu_release_pids")} for row in unconfirmed],
        "process_group_leftovers": [
            {"id": row["id"], "tool": row["tool"], "pids": row["cleanup"]["process_group_leftovers"]}
            for row in leftovers],
        "per_trial": trials,
        "trials_without_record": [
            {"id": row["id"], "tool": row["tool"], "status": row["status"]} for row in missing],
        "note": "A cleanup record is written by the tool that spawned the worker, on both "
                "the success and the failure path. It reports what the reaper observed, "
                "not what was intended.",
    }


def dstnet_evidence(run_dir, records, manifest_cases):
    cases = []
    for record in records:
        relevant = [t for t in (record.get("trials") or [])
                    if isinstance(t, dict) and str(t.get("tool", "")).startswith(DSTNET_PREFIX)]
        if not relevant:
            continue
        case_id = record.get("id")
        manifest = manifest_cases.get(case_id) or {}
        input_extent = _frame_extent(manifest["input"]) if manifest.get("input") else None
        work = _work_dir(run_dir, record)
        metadata = _read_json(work / "result_frames" / "metadata.json")
        summary = _read_json(work / "summary.json")
        cases.append({
            "id": case_id,
            "input_extent_wh": input_extent,
            "final_output_extent_wh": (list(reversed(metadata["shape"][:2]))
                                       if metadata.get("shape") else None),
            "final_output_frame_count": metadata.get("frame_count"),
            "final_output_fps": metadata.get("fps") or summary.get("fps"),
            "final_input_fps": summary.get("input_fps"),
            "trials": [{"tool": t.get("tool"), "status": t.get("status"),
                        "error_type": t.get("error_type"),
                        "error_head": (t.get("error") or "").splitlines()[0][:200] if t.get("error") else None,
                        "input_fps": t.get("input_fps"), "output_fps": t.get("output_fps"),
                        "cleanup": t.get("worker_cleanup")} for t in relevant],
        })
    return {
        "cases": cases,
        "note": "The adapter pads to a multiple of 16 and crops back to the input extent, so "
                "the final output extent must equal the input extent. A trial that reaches the "
                "network at a padded extent cannot be read from these records; that seam is "
                "covered by tests/test_dstnet_padding.py against the real architecture.",
    }


def original_failure_resolution(baseline_run, records, case_ids):
    before = {row.get("id"): row for row in _read_jsonl(Path(baseline_run) / "results.jsonl")}
    after = {row.get("id"): row for row in records}
    out = []
    for case_id in case_ids:
        old, new = before.get(case_id), after.get(case_id)
        if not old or not new:
            out.append({"id": case_id, "compared": False,
                        "reason": "missing baseline or re-run record"})
            continue
        def failures(record):
            return [{"tool": t.get("tool"), "error_type": t.get("error_type"),
                     "error_head": (t.get("error") or "").splitlines()[0][:160]}
                    for t in (record.get("trials") or [])
                    if isinstance(t, dict) and t.get("status") == "error"]
        old_failures, new_failures = failures(old), failures(new)
        old_tools = {row["tool"] for row in old_failures}
        new_tools = {row["tool"] for row in new_failures}
        # A tool that simply never ran in the re-run is not a resolved tool: the
        # claim "this defect is fixed" needs the same tool to have executed and
        # left no error record. Absence is reported as untested, not as a pass.
        rerun_tools = {t.get("tool") for t in (new.get("trials") or [])
                       if isinstance(t, dict) and t.get("tool")}
        untested = sorted(old_tools - rerun_tools)
        out.append({
            "id": case_id, "compared": True,
            "baseline_status": old.get("status"), "rerun_status": new.get("status"),
            "baseline_failing_tools": sorted(old_tools),
            "rerun_failing_tools": sorted(new_tools),
            "resolved_tools": sorted((old_tools & rerun_tools) - new_tools),
            "untested_tools": untested,
            "new_failing_tools": sorted(new_tools - old_tools),
            "baseline_error_heads": old_failures,
            "rerun_error_heads": new_failures,
            "status_resolved": old.get("status") != "complete" and new.get("status") == "complete",
        })
    return {
        "cases": out,
        "note": "Resolution is claimed only where the same tool that failed in the baseline "
                "run executed again and left no error record. A tool that did not run is "
                "reported as untested, and a different tool succeeding is not evidence that "
                "the original defect is fixed.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--baseline-run", type=Path, required=True,
                        help="Earlier run whose failures this re-run is meant to resolve")
    parser.add_argument("--output", type=Path,
                        help="Write the combined JSON report here; stdout always gets a summary")
    args = parser.parse_args()
    if not args.manifest.is_file():
        parser.error(f"Manifest not found: {args.manifest}")
    if args.snapshot is not None and not args.snapshot.is_file():
        parser.error(f"Snapshot not found: {args.snapshot}")
    if args.output and args.output.exists():
        parser.error(f"Refusing to overwrite an audit report: {args.output}")

    report = audit_run(args.run_dir, args.manifest, args.snapshot)
    records = _read_jsonl(args.run_dir / "results.jsonl")
    manifest = _read_json(args.manifest)
    manifest_cases = {row["id"]: row for row in manifest.get("cases") or [] if row.get("id")}
    case_ids = sorted({row.get("id") for row in records})

    report["p2"] = {
        "worker_cleanup": worker_cleanup_evidence(records),
        "dstnet": dstnet_evidence(args.run_dir, records, manifest_cases),
        "original_failures": original_failure_resolution(args.baseline_run, records, case_ids),
        "baseline_run": str(Path(args.baseline_run).resolve()),
        "quality_validated": False,
        "paper_comparable": False,
    }
    report["limitations"] = report["limitations"] + [
        "This re-run is a targeted subset of previously failing cases; its means are not "
        "comparable with the full 11-case run and carry no population-level claim.",
    ]

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False, default=str))
        print(f"wrote {args.output}")

    p2 = report["p2"]
    cleanup = p2["worker_cleanup"]
    print(f"worker_cleanup: {cleanup['gpu_release_confirmed']}/{cleanup['executed_trials']} "
          f"executed trials confirm GPU release, leftovers={len(cleanup['process_group_leftovers'])}, "
          f"without_record={cleanup['trials_without_cleanup_record']}")
    for entry in p2["original_failures"]["cases"]:
        if entry.get("compared"):
            print(f"  {entry['id']}: {entry['baseline_status']} -> {entry['rerun_status']}, "
                  f"resolved={entry['resolved_tools']}, untested={entry['untested_tools']}, "
                  f"new={entry['new_failing_tools']}")
    for entry in p2["dstnet"]["cases"]:
        print(f"  dstnet {entry['id']}: input {entry['input_extent_wh']} -> output "
              f"{entry['final_output_extent_wh']}, fps {entry['final_input_fps']} -> "
              f"{entry['final_output_fps']}, trials "
              f"{[(t['tool'], t['status']) for t in entry['trials']]}")
    integrity = report["run_integrity"]
    print(f"run_integrity: {integrity['status']}  cases {integrity['record_pairs']}/"
          f"{integrity['expected_pairs']}  issues {integrity.get('issue_counts')}")
    return audit_exit_code(report)


if __name__ == "__main__":
    raise SystemExit(main())
