"""Re-score the REDS temporal-v2 ablation PNG outputs with PyIQA."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from importlib.metadata import version
import io
import json
from math import isfinite
from pathlib import Path
from statistics import fmean

GROUPS = "ABCDEFGHIJ"
METRICS = ("psnr", "ssim", "lpips", "maniqa", "clipiqa", "musiq")
FRAME_INDICES = (4, 12, 20, 28, 36, 44)
MANIFEST = Path("data/benchmark/local-restoration-reds-temporal-v2/manifest.jsonl")
ABLATION = Path(__file__).resolve().parent / "ablation"
MODELS = {}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def inputs():
    protocol = json.loads((ABLATION / "protocol.json").read_text())
    if sha256(MANIFEST.read_bytes()).hexdigest() != protocol["manifest"]["sha256"]:
        raise ValueError("The REDS manifest differs from the original ablation manifest")
    cases = {row["id"]: row for row in read_jsonl(MANIFEST) if row["split"] == "test"}
    if len(cases) != protocol["test_cases"]:
        raise ValueError("Wrong number of test cases")
    outputs = {}
    for group in GROUPS:
        rows = read_jsonl(ABLATION / group / "results.jsonl")
        if len(rows) != len(cases) or {row["id"] for row in rows} != cases.keys():
            raise ValueError(f"{group}: case coverage does not match the test manifest")
        for row in rows:
            case_id = row["id"]
            reference = (MANIFEST.parent / cases[case_id]["gt"]).resolve()
            if row["status"] != "complete" or Path(row["gt"]).resolve() != reference:
                raise ValueError(f"{group}/{case_id}: incomplete case or reference mismatch")
            summary = json.loads(Path(row["summary"]).read_text())
            outputs.setdefault(case_id, {})[group] = Path(summary["lossless_output"])
    jobs = [(cases[case_id], outputs[case_id]) for case_id in sorted(cases)]
    return protocol, jobs


def init_worker(threads):
    import torch
    import pyiqa

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    for metric in METRICS:
        MODELS[metric] = pyiqa.create_metric(metric, device="cpu")


def image_tensor(data):
    from PIL import Image
    from torchvision.transforms.functional import to_tensor

    with Image.open(io.BytesIO(data)) as image:
        return to_tensor(image.convert("RGB")).unsqueeze(0)


def score_case(case, outputs):
    import torch

    case_id = case["id"]
    reference = MANIFEST.parent / case["gt"]
    gt_files = sorted(reference.glob("*.png"))
    gt_names = [path.name for path in gt_files]
    if len(gt_names) != case["frame_count"]:
        raise ValueError(f"{case_id}: wrong reference frame count")
    group_files = {g: sorted(outputs[g].glob("*.png")) for g in GROUPS}
    for g, files in group_files.items():
        if [path.name for path in files] != gt_names:
            raise ValueError(f"{g}/{case_id}: output frame names differ from GT")
    result = {
        "case": case_id,
        "scenario": case["scenario"],
        "noise_model": case.get("noise_model"),
        "frames": {},
        "forwarded_frames": 0,
    }
    with torch.inference_mode():
        for index in FRAME_INDICES:
            gt = image_tensor(gt_files[index].read_bytes())
            cached = {}
            frame = {"gt": gt_names[index], "outputs": {}}
            for group in GROUPS:
                path = group_files[group][index]
                data = path.read_bytes()
                digest = sha256(data).hexdigest()
                if digest not in cached:
                    image = image_tensor(data)
                    if image.shape != gt.shape:
                        raise ValueError(f"{path}: shape differs from {gt_files[index]}")
                    scores = {}
                    for name, model in MODELS.items():
                        score = model(image, gt) if model.metric_mode == "FR" else model(image)
                        scores[name] = float(score.item())
                    if not all(isfinite(value) for value in scores.values()):
                        raise ValueError(f"{path}: non-finite metric score")
                    cached[digest] = scores, sha256(image.numpy().tobytes()).hexdigest()
                scores, pixel_digest = cached[digest]
                frame["outputs"][group] = {
                    "file": path.name, "pixel_sha256": pixel_digest, "scores": scores,
                }
            result["frames"][str(index)] = frame
            result["forwarded_frames"] += len(cached)
    return result


def verify_case(result, case):
    if result["case"] != case["id"] or set(result["frames"]) != set(map(str, FRAME_INDICES)):
        raise ValueError(f"{case['id']}: cached frame coverage mismatch")
    for frame in result["frames"].values():
        if set(frame["outputs"]) != set(GROUPS):
            raise ValueError(f"{case['id']}: cached group coverage mismatch")
        for output in frame["outputs"].values():
            scores = output["scores"]
            if set(scores) != set(METRICS) or not all(isfinite(v) for v in scores.values()):
                raise ValueError(f"{case['id']}: incomplete cached scores")


def differences(rows, averages, old, new):
    selected = [row["case"] for row in rows]
    changed_frames = sum(
        frame["outputs"][old]["pixel_sha256"] != frame["outputs"][new]["pixel_sha256"]
        for row in rows for frame in row["frames"].values()
    )
    return {
        "cases": len(selected),
        "changed_sampled_frames": changed_frames,
        "metrics": {
            metric: fmean(averages[c][new][metric] - averages[c][old][metric] for c in selected)
            for metric in METRICS
        },
    }


def summarize(results, protocol, metadata):
    averages = {
        row["case"]: {
            g: {m: fmean(frame["outputs"][g]["scores"][m] for frame in row["frames"].values())
                for m in METRICS}
            for g in GROUPS
        }
        for row in results
    }
    cohorts = {}
    for row in results:
        cohorts.setdefault(row["noise_model"] or "none", []).append(row)
    pairs = {
        f"{old}->{new}": {
            "all": differences(results, averages, old, new),
            "by_noise_model": {
                cohort: differences(rows, averages, old, new) for cohort, rows in cohorts.items()
            },
        }
        for old, new in protocol["pairs"]
    }
    return {
        "protocol": metadata,
        "clips_per_group": len(results),
        "frames_per_group": len(results) * len(FRAME_INDICES),
        "forwarded_frames": sum(row["forwarded_frames"] for row in results),
        "groups": {
            g: {m: fmean(row[g][m] for row in averages.values()) for m in METRICS}
            for g in GROUPS
        },
        "pairs": pairs,
        "clip_means": averages,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    protocol, jobs = inputs()
    cases_dir = args.output / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "metrics": METRICS,
        "model_settings": "PyIQA defaults; RGB PSNR, Y SSIM, AlexNet LPIPS, "
                          "KonIQ MANIQA (20 uniform crops), RN50 CLIP-IQA, KonIQ MUSIQ",
        "frame_indices_zero_based": FRAME_INDICES,
        "aggregate": "Mean across sampled frames per clip, then unweighted mean across clips",
        "versions": {package: version(package) for package in ("pyiqa", "torch", "timm")},
        "manifest_sha256": protocol["manifest"]["sha256"],
        "source": str(ABLATION),
        "source_run": {"mode": protocol["mode"], "router": protocol["router"]},
        "run_index_sha256": {
            g: sha256((ABLATION / g / "results.jsonl").read_bytes()).hexdigest()
            for g in GROUPS
        },
        "scorer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    metadata_path = args.output / "protocol.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != json.loads(json.dumps(metadata)):
        raise ValueError("Output directory belongs to a different evaluation protocol")
    write_json(metadata_path, metadata)
    results = {}
    pending = []
    for case, outputs in jobs:
        case_id = case["id"]
        saved = cases_dir / f"{case_id}.json"
        if saved.exists():
            result = json.loads(saved.read_text())
            verify_case(result, case)
            results[case_id] = result
        else:
            pending.append((case, outputs))
    print(f"Scoring {len(pending)} of {len(jobs)} clips across {len(GROUPS)} groups", flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=init_worker,
                                 initargs=(args.threads,)) as executor:
            futures = {executor.submit(score_case, case, outputs): case for case, outputs in pending}
            for future in as_completed(futures):
                case = futures[future]
                case_id = case["id"]
                result = future.result()
                verify_case(result, case)
                write_json(cases_dir / f"{case_id}.json", result)
                results[case_id] = result
                print(f"{len(results)}/{len(jobs)} {case_id} ({result['forwarded_frames']} forwards per metric)", flush=True)
    write_json(args.output / "summary.json", summarize(
        [results[case["id"]] for case, _ in jobs], protocol, metadata
    ))
    print(f"Verified and saved {args.output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
