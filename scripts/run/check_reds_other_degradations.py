"""Run controlled follow-ups for the weak REDS v2 restoration examples."""
import argparse
import json
from math import isclose
import os
from pathlib import Path
from statistics import fmean

import numpy as np

from recheck_reds_restoration_tools import (
    COMPAT_PYTHON, LEGACY_PACKAGES, MANIFEST, ROOT, SOURCES, align_input, cv2,
    load_toolbox, pair_rows, psnr, read_media, score_frames, write_record, yaml,
)
from baseline.tools.local import LOCAL_REGISTRY


OPERATIONS = ("blur", "noise", "compression", "low frame rate", "haze")


def measured(frames, target):
    return psnr(score_frames(frames, target))


def match_motion_blur(gt, target_db):
    candidates = []
    for size in range(3, 24, 2):
        kernel = np.full((1, size), 1.0 / size, dtype=np.float32)
        frames = [cv2.filter2D(frame, -1, kernel) for frame in gt]
        db = measured(frames, gt)
        candidates.append((abs(db - target_db), size, frames))
    _, size, frames = min(candidates, key=lambda item: item[0])
    return size, frames


def restore(tool, frames, fps):
    previous = os.environ.get("PYTHONPATH")
    try:
        if tool.tool_name in ("avernet", "mapnet"):
            os.environ["PYTHONPATH"] = LEGACY_PACKAGES
        return tool.run(frames, fps=fps, return_fps=True)
    finally:
        if previous is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = previous


def score(tool, frames, fps, gt, gt_fps, retained=None):
    baseline = align_input("vfi", frames, gt, retained)[0] if retained is not None else frames
    restored, rate = restore(tool, frames, fps)
    if len(restored) != len(gt) or restored[0].shape != gt[0].shape or not isclose(rate, gt_fps):
        raise ValueError("Output does not match dense GT size, length and FPS")
    before = score_frames(baseline, gt)
    after = score_frames(restored, gt)
    result = dict(input_mse=before, output_mse=after, input_db=psnr(before),
                  output_db=psnr(after), gain_db=psnr(after) - psnr(before))
    if retained is not None:
        if any(not np.array_equal(restored[i], frame) for i, frame in zip(retained, frames, strict=True)):
            raise ValueError("VFI modified retained frames")
        mask = sorted(set(range(len(gt))) - set(retained))
        a, b = (psnr([values[i] for i in mask]) for values in (before, after))
        result.update(retained_indices=retained, synthesized_count=len(mask),
                      synthesized_input_db=a, synthesized_output_db=b, synthesized_gain_db=b - a)
    return result


def cases(operation, source, rows, config, tools):
    for severity in (("low", "medium", "high") if operation == "compression" else ("medium",)):
        row, reference = rows[source, operation, severity]
        frames, fps = read_media(MANIFEST.parent / row["video"])
        gt, target_fps = read_media(reference)
        limit = 33 if operation == "low frame rate" else 17
        indices = row["timing"]["retained_indices"]
        retained = [i for i in indices if i < limit]
        if (len(indices) != len(frames) or retained[0] != 0 or not isclose(fps, row["fps"])
                or not isclose((len(retained) - 1) / fps, retained[-1] / target_fps)):
            raise ValueError(f"{row['id']}: media and timestamps disagree")
        frames, gt = frames[:len(retained)], gt[:retained[-1] + 1]
        params = row["timing"]["operations"][0]
        common = {"source": source, "operation": operation, "sample": row["id"],
                  "severity": severity, "degradation": params, "gt_frames": len(gt)}
        if operation == "blur":
            name = "vrt_deblur"
            yield "original", common, tools[name], frames, fps, gt, target_fps, None
            size, synthetic = match_motion_blur(gt, measured(frames, gt))
            metadata = {**common, "degradation": {"variant": "horizontal_motion", "kernel_size": size}}
            yield "motion", metadata, tools[name], synthetic, fps, gt, target_fps, None
        elif operation == "noise":
            name = "vrt_denoise"
            for sigma in (10, 15):
                model = LOCAL_REGISTRY[name]({**config["models"][name], "sigma": sigma})
                yield f"sigma-{sigma}", {**common, "sigma_setting": sigma}, model, frames, fps, gt, target_fps, None
        elif operation == "haze":
            for name in ("mapnet", "dehazeformer"):
                yield name, common, tools[name], frames, fps, gt, target_fps, None
        else:
            name = "avernet" if operation == "compression" else "gimmvfi_r_arb"
            kept = retained if operation == "low frame rate" else None
            yield severity, common, tools[name], frames, fps, gt, target_fps, kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--operations", nargs="+", choices=OPERATIONS, default=OPERATIONS)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rows = {(r["source_id"], r["operations"][0], r["severity"]): (r, gt)
            for r, gt in pair_rows(MANIFEST) if len(r["operations"]) == 1}
    config = yaml.safe_load((ROOT / "configs/baseline_p0.yaml").read_text())["toolbox"]
    for name in ("avernet", "mapnet"):
        config["models"][name]["python"] = COMPAT_PYTHON
    config["models"]["gimmvfi_r_arb"]["target_fps"] = 24
    tools = {tool.tool_name: tool for group in load_toolbox(config).values() for tool in group}
    args.output.mkdir(parents=True, exist_ok=True)
    for operation in args.operations:
        for source in SOURCES:
            for variant, metadata, tool, frames, fps, gt, gt_fps, retained in cases(
                    operation, source, rows, config, tools):
                path = args.output / f"{operation.replace(' ', '-')}-{source}-{variant}.json"
                if path.is_file() and json.loads(path.read_text())["status"] == "scored":
                    continue
                record = {**metadata, "variant": variant, "tool": tool.tool_name}
                print(f"Running {path.stem}", flush=True)
                try:
                    record.update(score(tool, frames, fps, gt, gt_fps, retained), status="scored")
                except (OSError, RuntimeError, ValueError) as error:
                    record.update(status="failed", error=str(error))
                write_record(path, record)
                value = f"{record['gain_db']:+.4f} dB" if record["status"] == "scored" else record["error"]
                print(f"{path.stem}: {value}", flush=True)
    records = [json.loads(p.read_text()) for p in sorted(args.output.glob("*-*.json"))]
    summary = {}
    for key in sorted({(r["operation"], r["variant"]) for r in records}):
        group = [r for r in records if (r["operation"], r["variant"]) == key]
        scored = [r for r in group if r["status"] == "scored"]
        summary["/".join(key)] = {"scored": len(scored), "expected": len(group),
                                   "gain_db": fmean(r["gain_db"] for r in scored) if scored else None}
    write_record(args.output / "summary.json", {"means": summary, "cases": records})


if __name__ == "__main__":
    main()
