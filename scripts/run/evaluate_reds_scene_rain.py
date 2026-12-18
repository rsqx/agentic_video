"""Compare restoration of matched white and scene-lit REDS rain."""
from argparse import ArgumentParser
from math import isclose
from pathlib import Path
from statistics import fmean

import numpy as np

from compare_reds_derainers import (
    LOCAL_REGISTRY, MODELS, ROOT, cv2, psnr, read_media, render, score_frames, write_record, yaml,
)
from baseline.media import write_frames


def image_metrics(frames, clean, rain_mask):
    residual = np.abs(np.asarray(frames, dtype=np.int16) - clean)
    return {
        "psnr_db": psnr(score_frames(frames, clean)),
        "rain_mae": float(residual[rain_mask].mean()),
        "background_mae": float(residual[~rain_mask].mean()),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sources", nargs="+", default=["039", "095", "107"])
    parser.add_argument("--models", nargs="+", choices=("s2vd_nturain", "rainmamba_vidss"),
                        default=["s2vd_nturain", "rainmamba_vidss"])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    config = yaml.safe_load((ROOT / "configs/baseline_p0.yaml").read_text())["toolbox"]["models"]
    tools = {}
    for model in args.models:
        settings = {**config[model], "device": args.device}
        if model == "rainmamba_vidss":
            settings.update(python="/data1/rrj/conda_envs/video-demo/bin/python",
                            worker_pythonpath="/data1/rrj/conda_envs/rainmamba/lib/python3.10/site-packages")
        tools[model] = LOCAL_REGISTRY[model](settings)

    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source in args.sources:
        folder = args.input / source
        clean, fps = read_media(folder / "reference")
        mask_frames, mask_fps = read_media(folder / "mask")
        if len(mask_frames) != len(clean) or not isclose(mask_fps, fps):
            raise ValueError(f"{source}: rain mask timeline mismatch")
        mask = np.asarray(mask_frames)[..., 0] != 0
        if mask.shape != np.asarray(clean).shape[:-1] or not mask.any() or mask.all():
            raise ValueError(f"{source}: invalid rain mask geometry")
        frame_index = 7
        entries = [("干净参考", clean[frame_index])]
        inputs = {}
        for variant in ("white", "scene"):
            frames, rate = read_media(folder / variant / "input")
            if (len(frames) != len(clean) or not isclose(rate, fps)
                    or np.asarray(frames).shape != np.asarray(clean).shape):
                raise ValueError(f"{source}/{variant}: input alignment mismatch")
            before = image_metrics(frames, clean, mask)
            if before["background_mae"] != 0 or before["rain_mae"] <= 0:
                raise ValueError(f"{source}/{variant}: invalid masked rain input")
            inputs[variant] = frames, before
        if abs(inputs["white"][1]["rain_mae"] - inputs["scene"][1]["rain_mae"]) > .5:
            raise ValueError(f"{source}: paired rain intensities differ")
        for variant, title in (("white", "白色雨丝"), ("scene", "场景光照雨丝")):
            frames, before = inputs[variant]
            entries.append((title, frames[frame_index]))
        for model, tool in tools.items():
            entries.append((MODELS[model], clean[frame_index]))
            for variant, title in (("white", "白色"), ("scene", "场景光照")):
                frames, before = inputs[variant]
                print(f"Running {source}/{model}/{variant}", flush=True)
                restored, rate = tool.run(frames, fps=fps, return_fps=True)
                if (len(restored) != len(clean) or not isclose(rate, fps)
                        or np.asarray(restored).shape != np.asarray(clean).shape):
                    raise ValueError(f"{source}/{model}/{variant}: output alignment mismatch")
                after = image_metrics(restored, clean, mask)
                record = {
                    "source": source, "model": model, "variant": variant,
                    "frames": len(clean), "fps": fps, "input": before, "restored": after,
                    "psnr_gain_db": after["psnr_db"] - before["psnr_db"],
                    "rain_mae_reduction_pct": 100 * (1 - after["rain_mae"] / before["rain_mae"]),
                }
                rows.append(record)
                write_frames(args.output / source / model / variant, restored, fps)
                write_record(args.output / source / model / f"{variant}.json", record)
                entries.append((f"{title}复原 · {after['rain_mae']:.2f} 雨区 MAE", restored[frame_index]))
                print(record, flush=True)
        render(entries, args.output / source / "comparison.png")
    means = {}
    for model in tools:
        means[model] = {}
        for variant in ("white", "scene"):
            group = [row for row in rows if row["model"] == model and row["variant"] == variant]
            means[model][variant] = {
                "input_psnr_db": fmean(row["input"]["psnr_db"] for row in group),
                **{key: fmean(row["restored"][key] for row in group)
                   for key in ("psnr_db", "rain_mae", "background_mae")},
                **{key: fmean(row[key] for row in group)
                   for key in ("psnr_gain_db", "rain_mae_reduction_pct")},
            }
    write_record(args.output / "summary.json", {"means": means, "cases": rows})


if __name__ == "__main__":
    main()
