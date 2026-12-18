"""Unified entry point for the standard Identifier / Assessor / system tests.

    preflight   verify paths, checkpoint provenance, data isolation and modes
    identifier  generate on the independent test split and score it
    assessor    score human-MOS manifests with one MOS backend
    system      degrade clean GT, run the real agent loop, score against GT
    report      render a report from finished run directories

Nothing here trains or downloads. Every suite writes the same artifact set:

    protocol.json  resolved_config.yaml  provenance.json
    predictions.jsonl | cases.jsonl  metrics.json  failures.jsonl  report.md

Use ``--resume`` to continue an interrupted suite; it refuses to resume when the
protocol, config or asset hashes changed.

Examples
--------
    python -B scripts/run/run_standard_tests.py preflight
    python -B scripts/run/run_standard_tests.py identifier
    python -B scripts/run/run_standard_tests.py identifier --max-samples 8 \
        --output experiments/benchmark/identifier/smoke
    python -B scripts/run/run_standard_tests.py assessor --nonlinear-plcc
    python -B scripts/run/run_standard_tests.py system --max-cases 9 \
        --output experiments/benchmark/system/smoke
    python -B scripts/run/run_standard_tests.py report --runs <dir> [<dir> ...]
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_CONFIG = ROOT / "configs/benchmark_standard.yaml"


def _emit(event):
    print(json.dumps(event), flush=True)


def _identifier_target(config, output, max_samples):
    entry = dict(config["identifier"])
    entry["_path"] = config["_path"]
    entry["_sha256"] = config["_sha256"]
    entry["output"] = str(output)
    return entry


def _assessor_targets(config, args):
    """Primary assessor plus optional comparison, each with its own output."""
    primary = dict(config["assessor"])
    primary["_path"] = config["_path"]
    primary["_sha256"] = config["_sha256"]
    if args.output:
        primary["output"] = str(args.output)
    targets = [primary]
    comparison = config.get("assessor_comparison")
    if comparison and not args.primary_only:
        base = config.get("assessor", {})
        for manifest in comparison.get("manifests") or [{}]:
            target = {**primary, **{k: v for k, v in comparison.items() if k != "manifests"}}
            target.update({k: v for k, v in manifest.items() if k not in ("manifest",)})
            target["manifest"] = manifest.get("manifest") or base.get("manifest")
            target["config"] = comparison["config"]
            target["name"] = comparison.get("name", Path(comparison["config"]).stem)
            target["selection"] = base.get("selection")
            target["training_manifests"] = base.get("training_manifests", [])
            suffix = Path(target["manifest"]).stem
            target["output"] = f"{comparison['output']}-{suffix}"
            if args.output:
                target["output"] = f"{args.output}-{suffix}"
            targets.append(target)
    return targets


def cmd_preflight(args, config):
    from baseline.benchmark.protocol import preflight
    report = preflight(config, check_models=not args.skip_models)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] or report["warnings_only"] else 2


def cmd_identifier(args, config):
    from baseline.benchmark import identifier as suite
    from baseline.benchmark.protocol import test_mode_from
    if args.formal and args.max_samples is not None:
        raise SystemExit("--max-samples cannot be combined with --formal")
    test_mode_from(args.max_samples, formal_flag=args.formal)
    target = _identifier_target(config, args.output or config["identifier"]["output"], args.max_samples)
    summary = suite.run(target, output=target["output"], resume=args.resume,
                        max_samples=args.max_samples, device=args.device, progress=_emit)
    print(json.dumps({"metrics": summary["core"], "reliability": summary["reliability"]},
                     indent=2))
    return 0


def cmd_assessor(args, config):
    from baseline.benchmark import assessor as suite
    if args.formal and args.max_samples is not None:
        raise SystemExit("--max-samples cannot be combined with --formal")
    summaries = {}
    for target in _assessor_targets(config, args):
        # One target may name several manifests (comparison run); split them so
        # each corpus gets its own directory, scale and leakage check.
        target = {**target, "device": args.device}
        summary = suite.run(target, output=target["output"], resume=args.resume,
                            max_samples=args.max_samples, nonlinear=args.nonlinear_plcc,
                            progress=_emit)
        summaries[target["name"]] = {"output": target["output"],
                                     "per_set": summary["per_set"],
                                     "coverage": summary["coverage"]}
    print(json.dumps(summaries, indent=2))
    return 0


def cmd_system(args, config):
    from baseline.benchmark import system as suite
    if args.formal and args.max_cases is not None:
        raise SystemExit("--max-cases cannot be combined with --formal")
    target = {**config["system"], "_path": config["_path"], "_sha256": config["_sha256"]}
    if args.case_order:
        # CLI overlay: only affects which cases a truncated run picks, and is
        # recorded in protocol.json, so two orders cannot silently share a dir.
        target["dataset"] = {**target.get("dataset", {}), "case_order": args.case_order}
    output = args.output or target["output"]
    summary = suite.run(target, output=output, resume=args.resume,
                        max_cases=args.max_cases, device=args.device, progress=_emit)
    print(json.dumps({"main": summary["main"], "execution": summary["execution"]}, indent=2))
    return 0


def _recompute_system(run, metrics):
    """Rebuild a system summary from ``cases.jsonl`` with the current analysis.

    ``metrics.json`` is a cache of the analysis code at the time of the run. A
    later report that read it back would keep showing the old sections -- and
    would keep *missing* the new ones -- even though every input value is still
    on disk. ``cases.jsonl`` is the evidence; ``metrics.json`` is a derived
    view. Recomputing keeps rendered reports current without rerunning cases.
    """
    from baseline.benchmark.reporting import system_summary
    path = run / "cases.jsonl"
    if not path.is_file():
        return metrics, None
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not records:
        return metrics, None
    fresh = system_summary(records, tolerances=metrics.get("tolerances"))
    # Fields the run wrote once and analysis does not derive are carried over.
    for key in ("protocol",):
        if key in metrics:
            fresh[key] = metrics[key]
    return fresh, len(records)


def cmd_report(args, config):
    from baseline.benchmark.reporting import render_report, system_summary  # noqa: F401
    if not args.runs:
        raise SystemExit("report needs at least one run directory")
    sections = []
    for run in args.runs:
        run = Path(run).expanduser().resolve()
        protocol_path = run / "protocol.json"
        metrics_path = run / "metrics.json"
        if not protocol_path.is_file() or not metrics_path.is_file():
            raise SystemExit(f"Not a finished standard-test run: {run}")
        protocol = json.loads(protocol_path.read_text())
        metrics = json.loads(metrics_path.read_text())
        if protocol["kind"] == "system":
            metrics, recomputed = _recompute_system(run, metrics)
            if recomputed:
                print(f"recomputed {recomputed} records from cases.jsonl in {run}",
                      file=sys.stderr)
        sections.append(render_report(protocol["kind"], metrics, protocol=protocol))
    text = "\n\n---\n\n".join(sections)
    if args.output:
        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text)
        print(f"wrote {output}")
    else:
        print(text)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("preflight", help="verify assets, provenance, isolation and modes")
    p.add_argument("--skip-models", action="store_true",
                   help="hash weights but do not import torch just to inspect them")
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("identifier", help="greatest held-out generation test")
    p.add_argument("--output", type=Path)
    p.add_argument("--max-samples", type=int, help="smoke subset (never formal)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--formal", action="store_true",
                   help="assert this is the formal run (default when no limit is given)")
    p.add_argument("--device", default=None)
    p.set_defaults(func=cmd_identifier)

    p = sub.add_parser("assessor", help="MOS agreement test for one or more backends")
    p.add_argument("--output", type=Path)
    p.add_argument("--max-samples", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--formal", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--nonlinear-plcc", action="store_true",
                   help="also fit the 5-parameter logistic (descriptive calibration)")
    p.add_argument("--primary-only", action="store_true",
                   help="skip the configured comparison backend")
    p.set_defaults(func=cmd_assessor)

    p = sub.add_parser("system", help="degrade clean GT and score the real pipeline")
    p.add_argument("--output", type=Path)
    p.add_argument("--max-cases", type=int, help="smoke subset (never formal)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--formal", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--case-order", choices=["manifest", "composites_first", "stratified"],
                   help="case order before a --max-cases truncation (default from config)")
    p.set_defaults(func=cmd_system)

    p = sub.add_parser("report", help="render report.md for finished runs")
    p.add_argument("--runs", nargs="+", type=Path)
    p.add_argument("--output", type=Path)
    p.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    from baseline.benchmark.protocol import load_benchmark_config
    config = load_benchmark_config(args.config)
    return args.func(args, config)


if __name__ == "__main__":
    raise SystemExit(main())
