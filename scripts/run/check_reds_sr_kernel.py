"""Compare original and antialiased x4 REDS inputs on fixed SR checkpoints."""
from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import isclose
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from recheck_reds_restoration_tools import (
    MANIFEST, ROOT, SOURCES, align_input, cv2, load_toolbox, pair_rows, psnr,
    read_media, score_frames, write_record, yaml,
)


MODELS = {"vrt_sr": 17, "rvrt_sr_bi_reds": 18}
SCORE_FRAMES = 17


def scores(frames, gt):
    mse = score_frames(frames, gt)
    luma = lambda items: [cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)[..., 0] for frame in items]
    return {"rgb_psnr_db": psnr(mse), "luma_psnr_db": psnr(score_frames(luma(frames), luma(gt))),
            "rgb_frame_mse": mse}


def run_case(tool, frames, gt, fps):
    baseline = align_input("sr", frames[:SCORE_FRAMES], gt)[0]
    before = scores(baseline, gt)
    restored, rate = tool.run(frames, fps=fps, return_fps=True)
    if len(restored) != len(frames) or restored[0].shape != gt[0].shape or not isclose(rate, fps):
        raise ValueError("Tool output differs from the target geometry")
    after = scores(restored[:SCORE_FRAMES], gt)
    return {"bicubic": before, "restored": after,
            "rgb_gain_db": after["rgb_psnr_db"] - before["rgb_psnr_db"],
            "luma_gain_db": after["luma_psnr_db"] - before["luma_psnr_db"]}


def antialiased_x4(frames):
    upstream = ROOT / "external/VRT-main/utils/utils_image.py"
    spec = spec_from_file_location("vrt_resize_utils", upstream)
    resize_utils = module_from_spec(spec)
    spec.loader.exec_module(resize_utils)
    return [
        np.clip(np.rint(255 * resize_utils.imresize_np(frame.astype(np.float32) / 255, .25,
                                                      antialiasing=True)), 0, 255).astype(np.uint8)
        for frame in frames
    ]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    pairs = {row["source_id"]: (row, gt) for row, gt in pair_rows(MANIFEST)
             if row["operations"] == ["low resolution"] and row["severity"] == "medium"}
    config = yaml.safe_load((ROOT / "configs/baseline_p0.yaml").read_text())["toolbox"]
    tools = {tool.tool_name: tool for items in load_toolbox(config).values() for tool in items}
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for source in SOURCES:
        row, gt_path = pairs[source]
        clean, fps = read_media(gt_path)
        original, degraded_fps = read_media(MANIFEST.parent / row["video"])
        frame_count = max(MODELS.values())
        indices = row["timing"]["retained_indices"]
        if not (len(clean) == len(original) == len(indices) and fps == degraded_fps == row["fps"]
                and indices == list(range(len(clean))) and clean[0].shape[:2] == (288, 512)
                and original[0].shape[:2] == (72, 128)):
            raise ValueError(f"{source}: input and reference do not share the expected x4 grid")
        clean = clean[:frame_count]
        original = original[:frame_count]
        assert all(np.array_equal(lq, cv2.resize(gt, (128, 72), interpolation=cv2.INTER_CUBIC))
                   for lq, gt in zip(original, clean, strict=True)), source
        antialiased = antialiased_x4(clean)
        for model, count in MODELS.items():
            for kernel, media in (("opencv", original), ("antialiased", antialiased)):
                path = args.output / f"{source}-{model}-{kernel}.json"
                if path.is_file():
                    record = json.loads(path.read_text())
                else:
                    print(f"Running {source} {model} {kernel}", flush=True)
                    record = {"source": source, "id": row["id"], "model": model, "kernel": kernel,
                              "model_frames": count, "scored_frames": SCORE_FRAMES, "fps": fps,
                              "original_opencv_exact": True,
                              **run_case(tools[model], media[:count], clean[:SCORE_FRAMES], fps)}
                    write_record(path, record)
                records.append(record)
                print(f"{source} {model} {kernel}: {record['rgb_gain_db']:+.4f} dB", flush=True)
    means = {model: {kernel: fmean(r["rgb_gain_db"] for r in records
                                  if r["model"] == model and r["kernel"] == kernel)
                     for kernel in ("opencv", "antialiased")} for model in MODELS}
    write_record(args.output / "summary.json", {"means": means, "cases": records})
    print(json.dumps(means), flush=True)


if __name__ == "__main__":
    main()
