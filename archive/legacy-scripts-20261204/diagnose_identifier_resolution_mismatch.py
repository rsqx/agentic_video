"""Diagnose why the Identifier under-rates noise/blur in gt_composite_v1.

Run A feeds the dataset's degraded clips exactly as shipped (degraded at the
source's native 480x854, then the Qwen processor downsamples to 224x420 for
inference). Run B takes the *clean* frames, downsamples them to max_side=512
first -- the order used when the Identifier's own training data was built --
and degrades there. Same sigma / kernel, same source, same model.

If run A reports "low" and run B reports "medium" for the same parameter value,
the under-rating is a train/serve resolution mismatch, not a bad model or a
bad dataset severity label.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baseline.media import read_media  # noqa: E402
from baseline.data.degradations import synthesize_video  # noqa: E402


def downscale(frames, max_side=512):
    height, width = frames[0].shape[:2]
    scale = min(1.0, max_side / max(height, width))
    size = (int(width * scale) // 8 * 8, int(height * scale) // 8 * 8)
    return [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--dataset", default=str(ROOT / "data/benchmark/gt-composite-v1"))
    parser.add_argument("--identifier-config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    from baseline.agents.identifier import Identifier
    from baseline.config import load_config

    dataset = Path(args.dataset)
    rows = {json.loads(line)["case_id"]: json.loads(line)
            for line in (dataset / "manifest.jsonl").read_text().splitlines() if line.strip()}

    cfg = load_config(ROOT / "configs/moa_vr.yaml",
                      identifier_path=Path(args.identifier_config))
    identifier = Identifier(cfg["agents"]["identifier"])

    results = []
    for case_id in args.cases:
        row = rows[case_id]
        clean, fps = read_media(dataset / row["gt_path"])
        shipped, shipped_fps = read_media(dataset / row["degraded_path"])
        operations, severity = row["operations"], row["severity"]

        shrunk = downscale(clean)
        regrown, _, _ = synthesize_video(shrunk, fps, operations, severity, row["seed"])

        a_eval = identifier.evaluate(shipped, fps=shipped_fps)
        b_eval = identifier.evaluate(regrown, fps=fps)
        entry = {"case_id": case_id, "operations": operations, "severity": severity,
                 "native_hw": list(clean[0].shape[:2]),
                 "trainorder_hw": list(regrown[0].shape[:2]),
                 "A_shipped": a_eval, "B_trainorder": b_eval}
        results.append(entry)
        print(json.dumps({"case": case_id, "ops": operations,
                          "A": a_eval, "B": b_eval}), flush=True)

    Path(args.output).write_text(json.dumps(results, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
