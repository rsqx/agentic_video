"""Decide between the two candidate fixes for the Identifier under-rating.

Candidate A (data side): build the case in training order -- clean frames area
resized to max_side=512, *then* degraded, exactly as the Identifier's own
synthetic data was built -- and serve at the unchanged 100352 pixel budget.

Candidate B (serving side): leave the clip alone and raise max_pixels.

Both are measured on the same model at the same time, against the shipped clip
as a control, so the choice does not rest on a cross-run comparison.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baseline.data.degradations import synthesize_video  # noqa: E402
from baseline.media import read_media  # noqa: E402

CASES = ["aerobatics_noise_medium_000", "chamaleon_blur_medium_000",
         "golf_compression_medium_000", "gym_dark_medium_000",
         "lock_noise_medium_000", "salsa_haze_medium_000",
         "orchid_compression_medium_000", "tandem_compression_medium_000"]


def train_order(frames, max_side=512):
    """Area resize to max_side with sides rounded down to multiples of 8."""
    height, width = frames[0].shape[:2]
    scale = min(1.0, max_side / max(height, width))
    size = (int(width * scale) // 8 * 8, int(height * scale) // 8 * 8)
    return [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "data/benchmark/gt-composite-v1"))
    parser.add_argument("--identifier-config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cases", nargs="+", default=CASES)
    parser.add_argument("--serving-budget", type=int, default=275000)
    args = parser.parse_args()

    import yaml
    from baseline.agents.identifier import Identifier
    from baseline.config import load_config

    dataset = Path(args.dataset)
    rows = {json.loads(line)["case_id"]: json.loads(line)
            for line in (dataset / "manifest.jsonl").read_text().splitlines() if line.strip()}
    base = yaml.safe_load(Path(args.identifier_config).read_text())["identifier"]
    stride = base.get("sample_stride", 8)

    results = []
    for case_id in args.cases:
        row = rows[case_id]
        clean, fps = read_media(dataset / row["gt_path"])
        shipped, shipped_fps = read_media(dataset / row["degraded_path"])

        shrunk = train_order(clean)
        rebuilt, rebuilt_fps, _ = synthesize_video(shrunk, fps, row["operations"],
                                                   row["severity"], row["seed"])

        variants = {}
        for label, frames, frame_fps, budget in (
                ("shipped@100352", shipped, shipped_fps, 100352),
                ("shipped@serving", shipped, shipped_fps, args.serving_budget),
                ("train_order@100352", rebuilt, rebuilt_fps, 100352)):
            cfg = load_config(ROOT / "configs/moa_vr.yaml")
            cfg["agents"]["identifier"] = {**base, "max_pixels": budget}
            identifier = Identifier(cfg["agents"]["identifier"])
            verdict = dict(identifier.evaluate(frames, stride, fps=frame_fps)[0])
            del identifier
            variants[label] = {op: verdict[op] for op in row["operations"]}

        entry = {"case_id": case_id, "declared": row["severity"],
                 "operations": row["operations"],
                 "shipped_hw": list(shipped[0].shape[:2]),
                 "train_order_hw": list(rebuilt[0].shape[:2]),
                 "verdicts": variants}
        results.append(entry)
        print(json.dumps(entry), flush=True)

    Path(args.output).write_text(json.dumps(results, indent=2))
    levels = {"very low": 0, "low": 1, "medium": 2, "high": 3, "very high": 4}
    for label in ("shipped@100352", "shipped@serving", "train_order@100352"):
        correct = sum(1 for r in results
                      if all(levels[r["verdicts"][label][op]] >= 2 for op in r["operations"]))
        print(json.dumps({"variant": label, "correct": f"{correct}/{len(results)}"}))


if __name__ == "__main__":
    main()
