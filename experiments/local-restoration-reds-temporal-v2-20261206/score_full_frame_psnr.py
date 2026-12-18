"""Compute mean per-frame RGB PSNR on every lossless REDS temporal v2 frame."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import fmean

import numpy as np
from PIL import Image

from score_moavr import ABLATION, GROUPS, MANIFEST, inputs, read_jsonl, write_json

EPSILON = 1e-8
PIXEL_MAX_SQUARED = 255**2


def decode(data):
    with Image.open(BytesIO(data)) as image:
        return np.asarray(image.convert("RGB"))


def score_clip(job):
    case, outputs = job
    count = case["frame_count"]
    filenames = [f"{index:06d}.png" for index in range(count)]
    gt = MANIFEST.parent / case["gt"]
    for directory in (gt, *outputs.values()):
        if sorted(path.name for path in directory.glob("*.png")) != filenames:
            raise ValueError(f"{directory}: frame names do not match the manifest count")
    mses = {group: [] for group in GROUPS}
    for filename in filenames:
        reference_data = (gt / filename).read_bytes()
        reference = decode(reference_data)
        if reference.shape != (case["height"], case["width"], 3):
            raise ValueError(f"{gt / filename}: unexpected RGB shape")
        cache = {sha256(reference_data).digest(): 0.0}
        for group in GROUPS:
            path = outputs[group] / filename
            data = path.read_bytes()
            digest = sha256(data).digest()
            if digest not in cache:
                frame = decode(data)
                if frame.shape != reference.shape:
                    raise ValueError(f"{path}: RGB shape does not match the reference")
                delta = np.subtract(frame, reference, dtype=np.float32)
                np.square(delta, out=delta)
                cache[digest] = float(np.mean(delta, dtype=np.float64))
            mses[group].append(cache[digest])
    return case["id"], {"scenario": case["scenario"], "noise_model": case["noise_model"],
                        "mse_rgb_8bit": mses}


def summarize(results, protocol):
    case_psnr = {}
    case_matches = {}
    case_mses = {}
    for case_id, result in results.items():
        mse = np.array([result["mse_rgb_8bit"][group] for group in GROUPS])
        matches = mse == 0
        frame_psnr = -10 * np.log10(mse / PIXEL_MAX_SQUARED + EPSILON)
        case_psnr[case_id] = frame_psnr
        case_matches[case_id] = matches
        case_mses[case_id] = mse
        result["frame_mean_psnr"] = dict(zip(GROUPS, frame_psnr.mean(axis=1).tolist()))
        result["exact_gt_frames"] = dict(zip(GROUPS, matches.sum(axis=1).tolist()))

    previous = json.loads((ABLATION.parent / "moavr-reeval-20261207" / "summary.json").read_text())
    sampled_indices = previous["protocol"]["frame_indices_zero_based"]
    prior_sample_error = max(
        abs(clip[i, sampled_indices].mean() - previous["clip_means"][case_id][group]["psnr"])
        for case_id, clip in case_psnr.items() for i, group in enumerate(GROUPS)
    )
    previous_index = {
        group: {row["id"]: row["output_metrics"]["mse"]
                for row in read_jsonl(ABLATION / group / "results.jsonl")}
        for group in GROUPS
    }
    prior_pooled_mse_error = max(
        abs(clip[i].mean() - previous_index[group][case_id])
        for case_id, clip in case_mses.items() for i, group in enumerate(GROUPS)
    )
    if prior_sample_error > 1e-4 or prior_pooled_mse_error > 0.01:
        raise ValueError(f"Historical cross-check failed: {prior_sample_error}, {prior_pooled_mse_error}")

    group_results = {}
    for i, group in enumerate(GROUPS):
        good = [clip[i] for clip in case_psnr.values()]
        exact = [clip[i] for clip in case_matches.values()]
        group_results[group] = {
            "psnr_db": fmean(scores.mean() for scores in good),
            "exact_gt_frames": sum(np.count_nonzero(mask).item() for mask in exact),
            "exact_gt_clips": sum(bool(mask.all()) for mask in exact),
            "nonidentical_frame_mean_db": fmean(
                scores[~mask].mean() for scores, mask in zip(good, exact) if not mask.all()
            ),
        }

    def paired(before, after, case_ids):
        a, b = GROUPS.index(before), GROUPS.index(after)
        return {
            "clips": len(case_ids),
            "delta_psnr_db": fmean(
                (case_psnr[c][b] - case_psnr[c][a]).mean() for c in case_ids
            ),
            "frame_mse_changed": sum(
                np.count_nonzero(case_mses[c][b] != case_mses[c][a]).item() for c in case_ids
            ),
        }

    pairs = {}
    scenarios = sorted({result["scenario"] for result in results.values()})
    for before, after in protocol["pairs"]:
        pair = paired(before, after, list(results))
        pair["by_scenario"] = {
            scenario: paired(before, after, [
                case_id for case_id, result in results.items() if result["scenario"] == scenario
            ]) for scenario in scenarios
        }
        pairs[f"{before}->{after}"] = pair

    return {
        "protocol": {
            "method": "RGB PSNR per frame, mean within each clip, unweighted mean across clips",
            "frame_count_per_clip": 48,
            "crop_border": 0,
            "normalization": "8-bit RGB MSE / 255**2",
            "epsilon": EPSILON,
            "exact_gt_frame_psnr_db": 80,
            "manifest_sha256": protocol["manifest"]["sha256"],
            "source": str(ABLATION),
        },
        "checks": {
            "clips_per_group": len(results),
            "frame_scores": sum(len(scores) for r in results.values() for scores in r["mse_rgb_8bit"].values()),
            "max_abs_error_vs_six_frame_run_db": prior_sample_error,
            "max_abs_error_vs_original_pooled_mse": prior_pooled_mse_error,
        },
        "groups": group_results,
        "pairs": pairs,
        "cases": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    protocol, jobs = inputs()
    if any(case["frame_count"] != 48 for case, _ in jobs):
        raise ValueError("Expected 48 frames per clip")
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        results = {}
        for case_id, result in executor.map(score_clip, jobs):
            results[case_id] = result
            if len(results) % 10 == 0 or len(results) == len(jobs):
                print(f"{len(results)}/{len(jobs)} clips verified and scored", flush=True)
    data = summarize(results, protocol)
    write_json(args.output, data)
    print(data["checks"], flush=True)
    for group, values in data["groups"].items():
        print(group, values, flush=True)
    for pair, values in data["pairs"].items():
        print(pair, values["delta_psnr_db"], flush=True)


if __name__ == "__main__":
    main()
