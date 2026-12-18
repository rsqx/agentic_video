"""CPU smoke with explicit mock agents, or routing through a real LLM."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from baseline.config import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", default="deepseek", choices=["deepseek", "glm", "zhipu", "minimax", "myds"])
    parser.add_argument("--offline", action="store_true", help="Use mock agents and deterministic routing")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/moa_vr.yaml")
    parser.add_argument("--video", type=Path, help="Small input video; generates a fixture if omitted")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/smoke")
    args = parser.parse_args()
    cfg = load_config(args.config, backend=args.llm)
    # This entry point always uses mock perception and assessment, explicitly recorded in summary.
    cfg["agents"]["identifier"].update(type="stub", stub_degradations=[["dark", "medium"]])
    cfg["agents"]["assessor"]["type"] = "stub"
    if args.offline:
        cfg["agents"]["router"]["type"] = "offline"
    cfg["toolbox"] = {"image_tools": {"brightening": ["constant_shift"]}, "video_tools": {}}
    from baseline.orchestrator.loop import ThreeAgentLoop
    from baseline.video_io import write_video
    import numpy as np
    video = args.video
    if video is None:
        video = args.output / "fixture.mp4"
        frames = [np.full((32, 48, 3), 12 + i * 2, dtype=np.uint8) for i in range(12)]
        write_video(video, frames, 12.0)
    print(f"Mock identifier/assessor; router={'offline' if args.offline else args.llm}; real CPU brightening")
    loop = ThreeAgentLoop(cfg)
    out = loop.run(video, args.output)
    print(f"status={loop.last_summary['status']}; output={out}")
    return 0 if loop.last_summary["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
