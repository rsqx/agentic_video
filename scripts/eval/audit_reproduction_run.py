"""Offline audit of a reproduction run directory; read-only, no model loading.

Command (run from the project root):

    PYTHONDONTWRITEBYTECODE=1 /data1/rrj/conda_envs/agentic_video/bin/python -B \
      scripts/eval/audit_reproduction_run.py \
      --run-dir experiments/reproduction/p1-20261028 \
      --manifest experiments/reproduction/p0-20261028-final/manifest.json \
      --snapshot experiments/reproduction/p0-20261028-final/snapshot.json \
      --output experiments/reproduction/p1-20261028-audit.json

Exit codes: 0 integrity ok, 2 integrity failed, 3 nothing auditable.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from baseline.audit import audit_run, audit_exit_code

REQUIRED_KEYS = ("schema_version", "run_integrity", "execution_coverage", "metric_coverage",
                 "limitations", "evidence_paths")


def summarise(report):
    integrity = report["run_integrity"]
    if integrity.get("status") == "no_dir":
        return [f"run dir missing: {report['run_dir']}"]
    execution = report["execution_coverage"]
    lines = [f"run_integrity: {integrity['status']}  "
             f"cases {integrity['record_pairs']}/{integrity['expected_pairs']}  "
             f"issues {integrity.get('issue_counts')}"]
    for item in integrity["missing"][:5]:
        lines.append(f"  missing  {item['variant']}/{item['id']}")
    for item in integrity["duplicates"][:5]:
        lines.append(f"  duplicate {item['variant']}/{item['id']} x{item['count']}")
    for issue in [i for i in integrity["issues"] if i["severity"] == "error"][:8]:
        lines.append(f"  ERROR {issue['code']}: {issue['detail']}")
    lines.append(f"mode_counts: {execution.get('mode_counts')}  "
                 f"real_model_agent_cases: {execution.get('real_model_agent_cases')}")
    for name, entry in execution.get("branches", {}).items():
        lines.append(f"  branch {name}: {entry['status']} — {entry['note']}")
    for variant, row in report["metric_coverage"].get("per_variant", {}).items():
        metrics = {m: (None if v["mean_complete"] is None else round(v["mean_complete"], 4))
                   for m, v in row["metrics"].items()}
        lines.append(f"metrics {variant} complete={row['complete']}/{row['attempted']}: {metrics}")
    lines.append("quality_validated: false  paper_comparable: false")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", type=Path, help="Write the JSON report here; stdout always gets a summary")
    args = parser.parse_args()

    if not args.manifest.is_file():
        parser.error(f"Manifest not found: {args.manifest}")
    if args.snapshot is not None and not args.snapshot.is_file():
        parser.error(f"Snapshot not found: {args.snapshot}")
    if args.output and args.output.exists():
        parser.error(f"Refusing to overwrite an audit report: {args.output}")

    report = audit_run(args.run_dir, args.manifest, args.snapshot)
    missing = [key for key in REQUIRED_KEYS if key not in report]
    if missing:
        raise SystemExit(f"Internal error: audit report lacks {missing}")
    if args.output:
        text = json.dumps(report, indent=2, allow_nan=False, default=str)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
        print(f"wrote {args.output}")
    print("\n".join(summarise(report)))
    return audit_exit_code(report)


if __name__ == "__main__":
    raise SystemExit(main())
