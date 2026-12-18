"""Run local Qwen + selectable video MOS P0 or inspect restoration assets."""
import argparse
import json
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from baseline.config import load_config
from baseline.tools import load_toolbox


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2] / "configs/baseline_p0.yaml")
    p.add_argument("--assessor-config", type=Path, help="Assessor-only YAML overlay, e.g. configs/assessor_finevq.yaml")
    p.add_argument("--identifier-config", type=Path, help="Exported Identifier LoRA identifier.yaml overlay")
    p.add_argument("--orchestrator-config", type=Path, help="YAML overlay with an orchestrator mapping")
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path, default=Path("experiments/baseline"))
    p.add_argument("--qwen-model", type=Path)
    p.add_argument("--llm", help="Router backend from configs/llm_backends.yaml")
    p.add_argument("--offline-router", action="store_true", help="Fixed task order; identifier/assessor still real")
    p.add_argument("--check-tools", action="store_true")
    p.add_argument("--probe", action="store_true", help="Also load local tool weights in their configured environments")
    p.add_argument("--tools", nargs="+", help="Only inspect/probe these tool names (space separated)")
    p.add_argument("--shot-boundaries", nargs="*", type=int,
                   help="first frame indices of shots 2..n; local_restoration only")
    args = p.parse_args()
    cfg = load_config(args.config, backend=args.llm, assessor_path=args.assessor_config,
                      identifier_path=args.identifier_config)
    if args.orchestrator_config is not None:
        overlay = yaml.safe_load(args.orchestrator_config.read_text())
        if not isinstance(overlay, dict) or not isinstance(overlay.get("orchestrator"), dict):
            p.error("--orchestrator-config requires an orchestrator mapping")
        cfg["orchestrator"] = overlay["orchestrator"]
    if args.check_tools or args.probe:
        candidates = [(task, tool) for task, tools in load_toolbox(cfg["toolbox"]).items() for tool in tools]
        selected = set(args.tools or [])
        unknown = selected - {tool.tool_name for _, tool in candidates}
        if unknown:
            p.error(f"Unknown tools: {', '.join(sorted(unknown))}")
        rows = [dict(task=task, **(tool.probe() if args.probe else tool.availability()))
                for task, tool in candidates if not selected or tool.tool_name in selected]
        print(json.dumps(rows, indent=2))
        return 0 if all(row["status"] == "available" for row in rows) else 2
    if args.tools:
        p.error("--tools requires --check-tools or --probe")
    if args.input is None:
        p.error("--input is required for inference")
    if args.qwen_model:
        cfg["agents"]["identifier"]["model_path"] = str(args.qwen_model.expanduser().resolve())
    if args.offline_router:
        cfg["agents"]["router"]["type"] = "offline"
    from baseline.orchestrator.factory import build_loop
    loop = None
    try:
        loop = build_loop(cfg)
        if args.shot_boundaries is not None:
            if not getattr(loop, "supports_shot_boundaries", False):
                p.error("--shot-boundaries requires orchestrator.type: local_restoration")
            print(loop.run(args.input, args.output, shot_boundaries=args.shot_boundaries))
        else:
            print(loop.run(args.input, args.output))
    except Exception as error:
        work = args.output / args.input.stem
        work.mkdir(parents=True, exist_ok=True)
        (work / "summary.json").write_text(json.dumps({
            "input": str(args.input), "status": "error", "trials": [],
            "error_type": type(error).__name__, "error": str(error),
            "quality_validated": False, "lossless_output": None}, indent=2))
        raise
    finally:
        if loop is not None:
            loop.close()
    return 0 if loop.last_summary["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
