"""Score a whole MOS manifest with a configured video MOS backend and report metrics.

``scripts/eval/score_assessor.py`` scores a single video and reloads the model every
time. This script keeps one backend alive for the whole manifest, so a 240
or 1016 video set is scored with a single model load.

It reports the same metrics the Assessor trainer records (MAE, PLCC, SRCC)
so a pre-trained backend can be compared directly against a trained run.

Usage:
    /data1/rrj/conda_envs/finevq-isolated/bin/python -B scripts/eval/evaluate_finevq_dataset.py \
        --assessor-config configs/assessor_finevq.yaml \
        --manifest data/assessor/val.jsonl \
        --output experiments/nontraining/finevq-konvid-val.json
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from baseline.agents.assessor import Assessor
from baseline.config import load_config
from baseline.iqa_metrics import CURVE_LOGISTIC_4, CURVES
from baseline.media import read_media


def quality_metrics(predictions, targets, *, nonlinear=False, curve=CURVE_LOGISTIC_4):
    """Same metric definitions the trainer uses, so the numbers compare."""
    from baseline.iqa_metrics import quality_metrics as shared
    return shared(predictions, targets, nonlinear=nonlinear, curve=curve)


def load_manifest(path):
    path = Path(path).expanduser().resolve()
    source = path.read_text(encoding="utf-8")
    rows = ([json.loads(line) for line in source.splitlines() if line.strip()]
            if path.suffix.lower() == ".jsonl" else json.loads(source))
    resolved = []
    for row in rows:
        video = Path(row["video"]).expanduser()
        video = (path.parent / video).resolve() if not video.is_absolute() else video.resolve()
        resolved.append({"video": str(video), "mos": float(row["mos"]),
                         "focus": row.get("focus"), "filename": row.get("filename")})
    return resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[2] / "configs/baseline_p0.yaml")
    parser.add_argument("--assessor-config", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--nonlinear-plcc", action="store_true",
                        help="also fit a MOS-mapping curve and report plcc_nonlinear; "
                             "the linear plcc is always reported separately")
    parser.add_argument("--nonlinear-curve", choices=CURVES, default=CURVE_LOGISTIC_4,
                        help="which pyiqa curve to fit (default: logistic_4params)")
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    if args.limit is not None:
        rows = rows[:args.limit]

    cfg = load_config(args.config, assessor_path=args.assessor_config)
    assessor = Assessor(cfg["agents"]["assessor"])

    predictions, targets, records = [], [], []
    started = time.monotonic()
    try:
        for index, row in enumerate(rows, 1):
            frames, _ = read_media(row["video"])
            result = assessor.assess(frames)
            score = float(result["raw_score"])
            predictions.append(score)
            targets.append(row["mos"])
            records.append({"filename": row.get("filename"), "video": row["video"],
                            "target_mos": row["mos"], "predicted_mos": score})
            if index % 20 == 0 or index == len(rows):
                elapsed = time.monotonic() - started
                print(f"  [{index}/{len(rows)}] {elapsed:.0f}s "
                      f"({elapsed / index:.2f}s/video, eta {(len(rows) - index) * elapsed / index:.0f}s)",
                      flush=True)
    finally:
        assessor.close()

    metrics = quality_metrics(predictions, targets, nonlinear=args.nonlinear_plcc,
                              curve=args.nonlinear_curve)
    payload = {
        "backend": cfg["agents"]["assessor"].get("type"),
        "manifest": str(args.manifest),
        "metrics": metrics,
        "nonlinear_plcc_requested": bool(args.nonlinear_plcc),
        "nonlinear_curve": args.nonlinear_curve if args.nonlinear_plcc else None,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "records": records,
    }
    text = json.dumps(payload, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
        print(f"wrote {args.output}")
    print(json.dumps({"metrics": metrics, "elapsed_seconds": payload["elapsed_seconds"]},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
