"""Offline Assessor preflight; optional CPU language compatibility probe."""
import argparse
import json
from pathlib import Path
import sys
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from baseline.config import load_config
from baseline.agents.internlm_loader import asset_report, probe_language


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2] / "configs/baseline_p0.yaml")
    parser.add_argument("--assessor-config", type=Path, help="Assessor-only YAML overlay")
    parser.add_argument("--training", action="store_true", help="Read training YAML; a new regression head is allowed")
    parser.add_argument("--probe-language", action="store_true", help="Validate local tensor shapes, tokenizer and tiny CPU decoder; does not load 8B weights")
    args = parser.parse_args()
    if args.training:
        if args.assessor_config:
            parser.error("Use --config with --training")
        path = args.config.expanduser().resolve()
        document = yaml.safe_load(path.read_text())
        cfg = dict(document["assessor"])
        root = Path(document.get("project_root", path.parent.parent)).expanduser()
        root = root if root.is_absolute() else path.parent / root
        for key in ("model_path", "spatial_model_path", "motion_model_path", "regression_checkpoint", "lora_path", "spatial_lora_path"):
            if cfg.get(key):
                asset = Path(cfg[key]).expanduser()
                cfg[key] = str(asset if asset.is_absolute() else root / asset)
    else:
        cfg = load_config(args.config, assessor_path=args.assessor_config)["agents"]["assessor"]
    if cfg.get("type") == "finevq_local":
        if args.probe_language:
            parser.error("--probe-language is specific to InternLM; FineVQ uses an independent worker")
        from baseline.agents.finevq import asset_report as finevq_assets
        rows = finevq_assets(cfg)
    else:
        rows = asset_report(cfg, training=args.training)
    report = {"backend": cfg.get("type"), "quality_validated": False, "assets": rows, "ready": all(r["status"] == "available" for r in rows)}
    if args.probe_language:
        try:
            report["language_probe"] = probe_language(cfg)
        except Exception as exc:
            report["language_probe"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ready"] and report.get("language_probe", {}).get("status", "compatible") == "compatible" else 2


if __name__ == "__main__":
    raise SystemExit(main())
