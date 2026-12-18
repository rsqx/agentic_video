"""Run paired REDS v2 checks for opt-in tool repairs."""
from argparse import ArgumentParser
from math import isclose
from pathlib import Path
from statistics import fmean

import numpy as np

from check_reds_sr_kernel import run_case, antialiased_x4
from recheck_reds_restoration_tools import (
    MANIFEST, ROOT, SOURCES, cv2, pair_rows, psnr, read_media,
    score_frames, write_record, yaml,
)
from baseline.tools.local import LOCAL_REGISTRY


TASKS = {"sr": "low resolution", "blur": "blur", "compression": "compression"}
FRAME_COUNT = 17


def score(frames, gt):
    mse = score_frames(frames, gt)
    residuals = [np.subtract(frame, ref, dtype=np.float32) for frame, ref in zip(frames, gt, strict=True)]
    temporal_mse = fmean(np.mean(np.square(b - a), dtype=np.float64)
                         for a, b in zip(residuals[:-1], residuals[1:], strict=True))
    return {"psnr_db": psnr(mse), "temporal_error_mse": temporal_mse, "frame_mse": mse}


def run_tool(tool, frames, gt, fps):
    restored, rate = tool.run(frames, fps=fps, return_fps=True)
    if (len(restored) != len(gt) or not isclose(rate, fps)
            or any(out.shape != ref.shape for out, ref in zip(restored, gt, strict=True))):
        raise ValueError("Tool output differs from the reference geometry")
    return restored


def variants(task, tools, frames, gt, fps, compression_strength):
    if task == "sr":
        tool = tools["rvrt_sr_bi_reds"]
        for kernel, low_res in (("original", frames), ("antialiased", antialiased_x4(gt))):
            for mode, count in (("repeat_tail", FRAME_COUNT), ("real_tail", FRAME_COUNT + 1)):
                yield f"{tool.tool_name}_{kernel}_{mode}", run_case(tool, low_res[:count], gt[:FRAME_COUNT], fps)
        return

    frames, gt = frames[:FRAME_COUNT], gt[:FRAME_COUNT]
    before = score(frames, gt)
    names = ("vrt_deblur", "drbnet") if task == "blur" else ("avernet",)
    for name in names:
        restored = run_tool(tools[name], frames, gt, fps)
        after = score(restored, gt)
        yield name, {"input": before, "restored": after, "rgb_gain_db": after["psnr_db"] - before["psnr_db"]}
        if name == "avernet" and compression_strength != 1:
            blended = [cv2.addWeighted(out, compression_strength, raw, 1 - compression_strength, 0)
                       for raw, out in zip(frames, restored, strict=True)]
            after = score(blended, gt)
            yield f"avernet_strength_{compression_strength:g}", {
                "input": before, "restored": after, "rgb_gain_db": after["psnr_db"] - before["psnr_db"],
            }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/reds_v2_tool_repairs.yaml")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES)
    parser.add_argument("--compression-strength", type=float, default=.5)
    args = parser.parse_args()
    if not 0 <= args.compression_strength <= 1:
        parser.error("--compression-strength must be in [0, 1]")
    cv2.setNumThreads(1)
    baseline = yaml.safe_load((ROOT / "configs/baseline_p0.yaml").read_text())["toolbox"]["models"]
    overrides = yaml.safe_load(args.config.read_text())
    tools = {name: LOCAL_REGISTRY[name]({**baseline[name], **overrides.get(name, {})})
             for name in ("rvrt_sr_bi_reds", "vrt_deblur", "drbnet", "avernet")}
    pairs = {(row["source_id"], row["operations"][0], row["severity"]): (row, ref)
             for row, ref in pair_rows(MANIFEST) if len(row["operations"]) == 1}
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for task in args.tasks:
        severities = ("low", "medium", "high") if task == "compression" else ("medium",)
        for source in args.sources:
            for severity in severities:
                row, ref = pairs[source, TASKS[task], severity]
                gt, fps = read_media(ref)
                frames, rate = read_media(MANIFEST.parent / row["video"])
                count = FRAME_COUNT + (task == "sr")
                if (len(gt) != len(frames) or len(gt) < count or not isclose(rate, fps)
                        or not isclose(rate, row["fps"])
                        or row["timing"]["retained_indices"] != list(range(len(gt)))):
                    raise ValueError(f"{row['id']}: media and reference are not aligned")
                print(f"Running {task} {source} {severity}", flush=True)
                for name, values in variants(task, tools, frames[:count], gt[:count], fps,
                                             args.compression_strength):
                    record = {"task": task, "source": source, "severity": severity, "variant": name,
                              "sample": row["id"], "degradation": row["timing"]["operations"][0],
                              "scored_frames": FRAME_COUNT, "fps": fps, **values}
                    records.append(record)
                    write_record(args.output / f"{task}-{source}-{severity}-{name}.json", record)
                    print(f"{source}/{severity}/{name}: {record['rgb_gain_db']:+.4f} dB", flush=True)
    means = {name: fmean(r["rgb_gain_db"] for r in records if r["variant"] == name)
             for name in sorted({r["variant"] for r in records})}
    write_record(args.output / "summary.json", {"means": means, "cases": records})
    print(json.dumps(means), flush=True)


if __name__ == "__main__":
    main()
