"""Audit the unseen-combination dataset.

Exit status is 0 only for full acceptance: ``--decode all --verify-sources`` with
no findings. The audit checks three isolation axes independently (source id,
source content hash, combination) and audits the combination axis twice — once
on the set and once on the application order — because they are different
claims and a dataset can pass one while failing the other.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from baseline.data.unseen_audit import audit_unseen_combinations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decode", choices=["all", "controls", "none"], default="all")
    parser.add_argument("--verify-sources", action="store_true",
                        help="Re-hash every clean source; required for full acceptance")
    args = parser.parse_args()
    report = audit_unseen_combinations(args.dataset, decode=args.decode,
                                       verify_sources=args.verify_sources)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
