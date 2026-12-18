"""Run manifest-driven non-training experiments and controlled ablations."""
import argparse
import json
import math
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from baseline.config import load_config
from baseline.experiments import ABLATIONS, load_manifest, run_experiments
from baseline.iqa import OPTIONAL_METRICS
from baseline.reproduction import fingerprint, verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/baseline_p0.yaml"))
    p.add_argument("--assessor-config", type=Path, help="Explicit Assessor overlay; otherwise preserve config")
    p.add_argument("--identifier-config", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--variants", nargs="+", choices=ABLATIONS, default=["full"])
    p.add_argument("--llm")
    p.add_argument("--offline-router", action="store_true")
    p.add_argument("--tools", nargs="+", help="Explicitly limit candidate memberships for a smoke experiment")
    p.add_argument("--max-rounds", type=int)
    p.add_argument("--max-samples", type=int)
    p.add_argument("--device", default="cpu", help="Metric device; agent/tool devices come from config")
    p.add_argument("--alignment", choices=["strict", "resize_output_to_gt"], default="strict")
    p.add_argument("--sample-stride", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--order-seed", type=int,
                   help="Seed for the random order policy; required by --variants order_random")
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--extra-metrics", nargs="+", choices=sorted(OPTIONAL_METRICS), default=[],
                   help="Optional metrics to add; the variant name is recorded in the output. "
                        "A full-reference extra is reported not_applicable on rows without GT")
    p.add_argument("--snapshot", type=Path, help="Verify frozen code/data/weights before launching")
    p.add_argument("--plan-only", action="store_true", help="Validate and show counts without loading any model")
    args = p.parse_args()
    if any(x is not None and x < 1 for x in (args.max_rounds, args.max_samples)):
        p.error("Sample and round limits must be positive")
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.sample_stride < 1 or len(set(args.variants)) != len(args.variants):
        p.error("Require positive timeout/stride and unique variants")
    if len(set(args.extra_metrics)) != len(args.extra_metrics):
        p.error("Duplicate --extra-metrics entries")
    random_variants = [v for v in args.variants if ABLATIONS[v].get("order_policy") == "random"]
    if random_variants and args.order_seed is None:
        p.error("--variants order_random requires --order-seed so the shuffle is reproducible")
    if args.order_seed is not None and not random_variants:
        p.error("--order-seed only applies to order_random")
    snapshot_digest = None
    if args.snapshot:
        snapshot = json.loads(args.snapshot.read_text())
        verified = verify(snapshot)
        if not verified["ok"]:
            p.error(f"Frozen assets changed: {verified['changed_or_missing']}")
        frozen_paths = {row["path"] for row in snapshot["files"]}
        if any(str(path.resolve()) not in frozen_paths for path in (args.config, args.manifest)):
            p.error("Config and manifest must belong to the supplied snapshot")
        snapshot_digest = fingerprint(args.snapshot)["sha256"]
    rows = load_manifest(args.manifest)
    total = len(rows)
    rows = rows[:args.max_samples]
    cfg = load_config(args.config, backend=args.llm, assessor_path=args.assessor_config,
                      identifier_path=args.identifier_config)
    if args.offline_router:
        cfg["agents"]["router"]["type"] = "offline"
    if args.max_rounds is not None:
        cfg["agents"]["router"]["max_reflection_rounds"] = args.max_rounds
    if args.tools:
        selected = set(args.tools)
        unknown = selected - set(cfg["toolbox"]["models"]) - {"constant_shift"}
        if unknown:
            p.error(f"Unknown tools: {sorted(unknown)}")
        cfg["toolbox"]["image_tools"] = {task: [n for n in names if n in selected]
                                        for task, names in cfg["toolbox"]["image_tools"].items()}
    plan = dict(manifest=str(args.manifest.resolve()), total_cases=total, selected_cases=len(rows),
                variants=args.variants, planned_runs=len(rows)*len(args.variants),
                subset=args.max_samples is not None, tools=args.tools,
                offline_router=cfg["agents"]["router"].get("type") == "offline",
                router_type=cfg["agents"]["router"].get("type"), snapshot_sha256=snapshot_digest,
                manifest_sha256=fingerprint(args.manifest)["sha256"],
                training=False, quality_validated=False,
                metric_device=args.device, alignment=args.alignment, sample_stride=args.sample_stride,
                seed=args.seed, extra_metrics=args.extra_metrics, order_seed=args.order_seed)
    if args.plan_only:
        print(json.dumps(plan, indent=2))
        return 0
    records = run_experiments(cfg, rows, args.output, variants=args.variants, device=args.device,
        alignment=args.alignment, sample_stride=args.sample_stride, seed=args.seed, timeout=args.timeout,
        protocol=plan, extra_metrics=tuple(args.extra_metrics), order_seed=args.order_seed)
    return 0 if all(r["status"] == "complete" and "output_metrics" in r for r in records) else 2


if __name__ == "__main__":
    raise SystemExit(main())
