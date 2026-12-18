"""Validate Identifier dataset completion, source isolation, labels and media.

Exit status is 0 only for full acceptance: ``--decode all --verify-sources`` with
no findings.  ``--decode none`` and ``--decode controls`` still perform every
manifest/provenance check but verify pixels only for a subset (or not at all);
their reports say so and are not full acceptance.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from baseline.data.audit import audit_identifier_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decode", choices=["all", "controls", "none"], default="all")
    parser.add_argument("--verify-sources", action="store_true")
    parser.add_argument("--expect-severities", nargs="+", metavar="LEVEL",
                        help="active severity tiers the protocol is expected to contain")
    parser.add_argument("--expect-sources", type=int,
                        help="exact number of unique sources expected")
    parser.add_argument("--exclude-source-id", action="append", default=[],
                        metavar="ID", help="source_id that must NOT appear; repeatable")
    args = parser.parse_args()
    report = audit_identifier_data(
        args.dataset, decode=args.decode, verify_sources=args.verify_sources,
        expect_severities=args.expect_severities, expect_sources=args.expect_sources,
        excluded_source_ids=args.exclude_source_id,
        progress=lambda r: print(json.dumps(r), flush=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({k: v for k, v in report.items() if k != "protocol"}))
    return 0 if report["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
