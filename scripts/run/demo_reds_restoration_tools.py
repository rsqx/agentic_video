"""Run one deterministic medium-severity REDS v2 example per restoration task."""
from argparse import ArgumentParser
from fractions import Fraction
import json
from math import isclose
from pathlib import Path
import sys
from time import perf_counter

import av

from compare_identifier_baselines import (
    MANIFEST, ROOT, align_input, cv2, pair_rows, psnr, read_media, score_frames, write_record,
)
from baseline.tools import load_toolbox
from baseline.video_io import read_video

import yaml


TASKS = {
    "dark": "low_light_enhancement",
    "noise": "video_denoising",
    "blur": "video_deblurring",
    "rain": "video_deraining",
    "haze": "video_dehazing",
    "compression": "video_decompression",
    "low resolution": "video_super_resolution",
    "low frame rate": "video_frame_interpolation",
}


def export(path, frames, fps):
    height, width = frames[0].shape[:2]
    with av.open(str(path), "w", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=Fraction(fps).limit_denominator())
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.options = {"crf": "15", "preset": "fast", "threads": "1"}
        for image in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    decoded, decoded_fps = read_video(path)
    if len(decoded) != len(frames) or decoded[0].shape != frames[0].shape or not isclose(
            decoded_fps, fps, abs_tol=0.01):
        raise ValueError(f"Export verification failed for {path}")


def example(row, reference, operation, toolbox, output, manifest):
    clean, target_fps = read_media(reference)
    frames, fps = read_media(manifest.parent / row["video"])
    indices = row["timing"]["retained_indices"]
    retained = [i for i in indices if i <= 16]
    if len(indices) != len(frames) or len(retained) < 2 or not isclose(
            (len(retained) - 1) / fps, retained[-1] / target_fps):
        raise ValueError(f"{row['id']}: inconsistent frame mapping")
    frames = frames[:len(retained)]
    gt = clean[:retained[-1] + 1]
    baseline = frames
    if operation == "low resolution":
        baseline = align_input("sr", frames, gt)[0]
    elif operation == "low frame rate":
        baseline = align_input("vfi", frames, gt, retained)[0]
    folder = output / operation.replace(" ", "-")
    folder.mkdir(exist_ok=True)
    export(folder / "input.mp4", frames, fps)
    export(folder / "reference.mp4", gt, target_fps)
    before = psnr(score_frames(baseline, gt))
    record = {"id": row["id"], "operation": operation, "severity": row["severity"],
              "source_id": row["source_id"], "input_frames": len(frames), "input_fps": fps,
              "reference_frames": len(gt), "retained_indices": retained,
              "input_psnr_db": before, "attempts": []}
    for tool in toolbox[TASKS[operation]]:
        print(f"{operation}: {tool.tool_name}", flush=True)
        started = perf_counter()
        try:
            restored, out_fps = tool.run(frames, fps=fps, return_fps=True)
            if len(restored) != len(gt) or not isclose(out_fps, target_fps, abs_tol=1e-5):
                raise ValueError(f"Unexpected output timeline: {len(restored)} frames at {out_fps} fps")
            if restored[0].shape != gt[0].shape:
                raise ValueError(f"Unexpected output shape: {restored[0].shape} vs {gt[0].shape}")
        except (RuntimeError, ValueError, OSError) as error:
            record["attempts"].append({"tool": tool.tool_name, "error": str(error)})
            print(f"{operation}: {tool.tool_name} failed: {error}", flush=True)
            continue
        after = psnr(score_frames(restored, gt))
        export(folder / "restored.mp4", restored, out_fps)
        record.update(status="scored", tool=tool.tool_name, output_psnr_db=after,
                      gain_db=after - before, seconds=perf_counter() - started)
        break
    else:
        record["status"] = "failed"
    write_record(folder / "result.json", record)
    return record


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--source", default="012")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--operations", nargs="+", choices=TASKS, default=list(TASKS))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    manifest = args.manifest.resolve()
    pairs = pair_rows(manifest)
    selected = {tuple(row["operations"]): (row, ref) for row, ref in pairs
                if row["source_id"] == args.source and row["severity"] == "medium"}
    cfg = yaml.safe_load((ROOT / "configs/baseline_p0.yaml").read_text())["toolbox"]
    for model in cfg["models"].values():
        model["device"] = args.device
    for name in cfg["image_tools"]["video_frame_interpolation"]:
        cfg["models"][name]["target_fps"] = 24
    toolbox = load_toolbox(cfg)
    args.output.mkdir(parents=True, exist_ok=True)
    for operation in args.operations:
        row, ref = selected[(operation,)]
        result = example(row, ref, operation, toolbox, args.output, manifest)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    records = [json.loads(result.read_text()) for result in sorted(args.output.glob("*/result.json"))]
    write_record(args.output / "summary.json", records)
    return int(any(row["status"] != "scored" for row in records))


if __name__ == "__main__":
    sys.exit(main())
