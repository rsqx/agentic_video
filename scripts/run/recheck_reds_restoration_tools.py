"""Recheck four weak REDS v2 demo tasks with fixed sources and score masks."""
from argparse import ArgumentParser
from collections import Counter
import json
from math import isclose
import os
from pathlib import Path
from statistics import fmean

from demo_reds_restoration_tools import (
    MANIFEST, ROOT, TASKS, align_input, cv2, load_toolbox, pair_rows, psnr,
    read_media, score_frames, write_record, yaml,
)


CANDIDATES = {
    "low resolution": ("vrt_sr", "rvrt_sr_bi_reds"),
    "compression": ("avernet",),
    "blur": ("vrt_deblur",),
    "low frame rate": ("gimmvfi_r_arb",),
}
SOURCES = ("012", "039", "095")
LEGACY_PACKAGES = "/data1/rrj/conda_envs/video-legacy/lib/python3.10/site-packages"
COMPAT_PYTHON = "/data1/rrj/conda_envs/video-demo/bin/python"


def compare(frames, restored, gt, indices):
    before = psnr(score_frames([frames[i] for i in indices], [gt[i] for i in indices]))
    after = psnr(score_frames([restored[i] for i in indices], [gt[i] for i in indices]))
    return {"input_db": before, "output_db": after, "gain_db": after - before}


def recheck(row, gt_path, operation, tool, end):
    raw, fps = read_media(MANIFEST.parent / row["video"])
    clean, clean_fps = read_media(gt_path)
    mapping = row["timing"]["retained_indices"]
    retained = [index for index in mapping if index < end]
    frames = raw[:len(retained)]
    gt = clean[:retained[-1] + 1]
    if (len(raw) != len(mapping) or not isclose(fps, row["fps"])
            or not isclose((len(frames) - 1) / fps, (len(gt) - 1) / clean_fps)):
        raise ValueError(f"{row['id']}: source timestamps disagree")
    baseline = frames
    if operation == "low resolution":
        baseline = align_input("sr", frames, gt)[0]
    elif operation == "low frame rate":
        baseline = align_input("vfi", frames, gt, retained)[0]
    old_path = os.environ.get("PYTHONPATH")
    if tool.tool_name == "avernet":
        os.environ["PYTHONPATH"] = LEGACY_PACKAGES
    try:
        restored, rate = tool.run(frames, fps=fps, return_fps=True)
    finally:
        if old_path is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = old_path
    if len(restored) != len(gt) or restored[0].shape != gt[0].shape or not isclose(rate, clean_fps):
        raise ValueError(f"{row['id']}/{tool.tool_name}: output and GT geometry disagree")
    all_frames = list(range(len(gt)))
    input_mse, output_mse = score_frames(baseline, gt), score_frames(restored, gt)
    before, after = psnr(input_mse), psnr(output_mse)
    result = {
        "input_shape": list(frames[0].shape), "gt_shape": list(gt[0].shape),
        "input_fps": fps, "output_fps": rate, "retained_indices": retained,
        "parameters": row["timing"]["operations"], "input_mse": input_mse, "output_mse": output_mse,
        "input_db": before, "output_db": after, "gain_db": after - before,
        "frames_up": sum(b < a for a, b in zip(input_mse, output_mse, strict=True)),
        "frames_down": sum(b > a for a, b in zip(input_mse, output_mse, strict=True)),
    }
    if operation == "low frame rate":
        missing = sorted(set(all_frames) - set(retained))
        result.update(synthesized_only=compare(baseline, restored, gt, missing),
                      retained_only=compare(baseline, restored, gt, retained),
                      anchors_match=all(cv2.norm(restored[i], frame, cv2.NORM_INF) == 0
                                        for i, frame in zip(retained, frames, strict=True)))
    if operation in {"low resolution", "compression", "blur"}:
        def luminance(frames):
            return [cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)[..., 0] for frame in frames]
        result["luma"] = compare(luminance(baseline), luminance(restored), luminance(gt), all_frames)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--operations", nargs="+", choices=CANDIDATES, default=list(CANDIDATES))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    pairs = {(row["source_id"], tuple(row["operations"])): (row, ref)
             for row, ref in pair_rows(MANIFEST) if row["severity"] == "medium"}
    config = yaml.safe_load((ROOT / "configs/baseline_p0.yaml").read_text())["toolbox"]
    config["models"]["avernet"]["python"] = COMPAT_PYTHON
    config["models"]["gimmvfi_r_arb"]["target_fps"] = 24
    toolbox = {tool.tool_name: tool for tools in load_toolbox(config).values() for tool in tools}
    args.output.mkdir(parents=True, exist_ok=True)
    work = [(source, task, model, 17) for task in args.operations for source in SOURCES
            for model in CANDIDATES[task]]
    if "low frame rate" in args.operations:
        work.append(("039", "low frame rate", "gimmvfi_r_arb", 64))
    for source, task, model, frames in work:
        name = f"{source}-{model}-{frames}"
        path = args.output / f"{name}.json"
        if path.is_file() and json.loads(path.read_text())["status"] == "scored":
            continue
        row, gt = pairs[source, (task,)]
        print(f"Running {name}", flush=True)
        result = dict(source=source, operation=task, model=model, requested_frames=frames, id=row["id"])
        try:
            result.update(recheck(row, gt, task, toolbox[model], frames), status="scored")
        except (OSError, RuntimeError, ValueError) as error:
            result.update(status="failed", error=str(error))
        write_record(path, result)
        print(json.dumps({k: v for k, v in result.items() if k not in ("input_mse", "output_mse")}),
              flush=True)
    records = [json.loads(path.read_text()) for path in sorted(args.output.glob("[0-9]*.json"))]
    aggregate = {}
    for model in sorted({row["model"] for row in records}):
        rows = [row for row in records if row["model"] == model and row["requested_frames"] == 17]
        scored = [row for row in rows if row["status"] == "scored"]
        aggregate[model] = {
            "statuses": dict(Counter(row["status"] for row in rows)),
            "mean_gain_db": fmean(row["gain_db"] for row in scored) if scored else None,
        }
    write_record(args.output / "summary.json", {"aggregate": aggregate, "cases": records})


if __name__ == "__main__":
    main()
