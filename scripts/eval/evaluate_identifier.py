"""Generate eight-category predictions and report held-out severity metrics."""
import argparse
import json
from pathlib import Path
import sys
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Exported identifier.yaml or training config")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh report directory")
    parser.add_argument("--max-samples", type=int, help="Smoke evaluation only")
    parser.add_argument("--train-manifest", type=Path, help="Leakage check for a base model without exported training metadata")
    parser.add_argument("--allow-seen-sources", action="store_true",
                        help="Evaluate on sources that also appear in training. The overlap is "
                             "counted into metrics['source_overlap'] so the report cannot present "
                             "the number as source-isolated; use only for recipe-transfer tests.")
    args = parser.parse_args()
    from baseline.agents.identifier import Identifier
    from baseline.training.identifier import evaluate_identifier, positive_int
    from baseline.data.identifier import IdentifierDataset, assert_disjoint, check_protocol

    # Before anything expensive: claim the memory this run will need, so a
    # co-tenant's standby watcher cannot take it during the multi-minute load.
    from gpu_reserve import reserve_from_env
    reserve_from_env("evaluate_identifier")

    config = yaml.safe_load(args.config.read_text())
    cfg = dict(config["identifier"])
    if cfg.get("type") != "qwen_vl_local" or cfg.get("schema") != "video8":
        raise ValueError("Generation evaluation requires the real video8 Identifier")
    root = Path(config.get("project_root", Path(__file__).resolve().parents[2])).expanduser().resolve()
    for key in ("model_path", "lora_path", "processor_path"):
        if cfg.get(key):
            cfg[key] = str((root / Path(cfg[key]).expanduser()).resolve())
    data = IdentifierDataset(args.manifest)
    check_protocol(data, cfg)
    metadata = args.config.parent / "training.json"
    provenance = json.loads(metadata.read_text()) if metadata.exists() else {}
    train_manifest = args.train_manifest or provenance.get("train_manifest") or config.get("training", {}).get("train_manifest")
    overlap = None
    if train_manifest:
        training = IdentifierDataset(root / train_manifest)
        if args.allow_seen_sources:
            shared = sorted({r["source_id"] for r in training.rows} & {r["source_id"] for r in data.rows})
            overlap = {"train_sources": len({r["source_id"] for r in training.rows}),
                       "eval_sources": len({r["source_id"] for r in data.rows}),
                       "shared_sources": len(shared), "shared_source_ids": shared,
                       "source_isolation": not shared}
        else:
            assert_disjoint(training, data)
    elif cfg.get("lora_path"):
        raise ValueError("Adapter evaluation requires training provenance or --train-manifest for source leakage checking")
    if args.max_samples is not None:
        data.rows = data.rows[:positive_int(args.max_samples, "max_samples")]
    if args.output.exists():
        raise FileExistsError(args.output)
    identifier = Identifier(cfg)
    metrics, records = evaluate_identifier(identifier, data, progress=lambda e: print(json.dumps(e), flush=True))
    args.output.mkdir(parents=True)
    metrics.update(manifest=str(data.manifest), config=str(args.config.resolve()),
                   smoke_run=args.max_samples is not None or bool(provenance.get("smoke_run", False)),
                   training_smoke_run=provenance.get("smoke_run"),
                   evaluation_subset=args.max_samples is not None,
                   source_isolation_checked=bool(train_manifest),
                   source_overlap=overlap)
    (args.output/"metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    (args.output/"predictions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
