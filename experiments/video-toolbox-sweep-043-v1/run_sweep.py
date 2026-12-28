#!/usr/bin/env python3
"""One-clip, single-degradation benchmark for all configured video restoration tools."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
# Model workers resolve their upstream utils package from their own repository.
# The parent imports ROOT/src through sys.path, never via inherited PYTHONPATH.
os.environ.pop("PYTHONPATH", None)

SOURCE = Path("/data0/rrj/datasets/REDS/train_sharp/043")
SUITE = Path("/data0/rrj/datasets/agentic-video-identifier-reds-v4/identifier-test-v1/single.jsonl")
TOOL_CONFIG = ROOT / "configs/ablations/innovation1/A_paper_strict.yaml"
BASELINE_CONFIG = ROOT / "configs/baseline_p0.yaml"
OUT = Path(__file__).resolve().parent
FRAMES = 25
FPS = 24.0
SEVERITY = "medium"
SEED_ROW_PREFIX = "043-v4-id-"

# These are temporal/video models. DehazeFormer is omitted because it is a
# frame-wise image model even though it is also registered in video_dehazing.
VIDEO_SWEEP_MODEL_ALLOWLIST = {
    name.strip() for name in os.environ.get("VIDEO_SWEEP_MODEL_ALLOWLIST", "").split(",")
    if name.strip()
}
VIDEO_SWEEP_ALLOW_SHARED = os.environ.get("VIDEO_SWEEP_ALLOW_SHARED", "").lower() in {"1","true","yes"}
VIDEO_SWEEP_MIN_FREE_MIB = int(os.environ.get("VIDEO_SWEEP_MIN_FREE_MIB", "9000"))

VIDEO_CASES = {
    "noise": ("noise", ["vrt_denoise", "rvrt_denoise_davis"]),
    "compression": ("compression", ["avernet"]),
    "blur": ("blur", ["vrt_deblur", "rvrt_deblur_dvd", "rvrt_deblur_gopro",
                       "dstnet_gopro", "dstnet_gopro_large", "dstnet_dvd", "dstnet_bsd"]),
    "dark": ("dark", ["fastllve"]),
    "low_resolution": ("low resolution", ["vrt_sr", "rvrt_sr_bi_reds",
                        "rvrt_sr_bi_vimeo", "rvrt_sr_bd_vimeo", "basicvsrpp"]),
    "low_frame_rate": ("low frame rate", ["gimmvfi_r_arb", "gimmvfi_f_arb"]),
    "rain": ("rain", ["s2vd_nturain", "rainmamba_lwdds", "rainmamba_vidss", "rainmamba_vrds"]),
    "haze": ("haze", ["mapnet"]),
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(_json_safe(payload), indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def load_manifest_rows():
    rows = [json.loads(line) for line in SUITE.read_text().splitlines() if line.strip()]
    result = {}
    for case, (operation, _) in VIDEO_CASES.items():
        matches = [row for row in rows if row.get("source_id") == "043"
                   and row.get("operations") == [operation]
                   and row.get("labels", {}).get(operation) == SEVERITY]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one REDS-043 {operation}/{SEVERITY} recipe, got {len(matches)}")
        result[case] = matches[0]
    return result


def prepare():
    import cv2
    import numpy as np
    from baseline.data.degradations import synthesize_video
    from baseline.media import write_frames
    from baseline.video_io import write_video

    rows = load_manifest_rows()
    source_frames = []
    for index in range(FRAMES):
        frame = cv2.imread(str(SOURCE / f"{index:08d}.png"))
        if frame is None or frame.shape != (720, 1280, 3):
            raise RuntimeError(f"Invalid source frame {index}")
        source_frames.append(frame)
    source_hash = hashlib.sha256(b"".join((SOURCE / f"{i:08d}.png").read_bytes()
                                          for i in range(FRAMES))).hexdigest()
    gt_frames_dir = OUT / "gt" / "frames"
    if not gt_frames_dir.exists():
        write_frames(gt_frames_dir, source_frames, FPS)
    gt_video = OUT / "gt" / "reds043-gt-25f-720p.mp4"
    if not gt_video.exists():
        write_video(gt_video, source_frames, FPS)

    recipes = {}
    for case, row in rows.items():
        operation = row["operations"][0]
        degraded, degraded_fps, timing = synthesize_video(
            source_frames, FPS, [operation], SEVERITY,
            row["operation_seeds"][operation], recipe="white-v2")
        folder = OUT / "inputs" / case
        frame_dir = folder / "frames"
        if not frame_dir.exists():
            write_frames(frame_dir, degraded, degraded_fps)
        video = folder / f"reds043-{case}-{SEVERITY}.mp4"
        if not video.exists():
            write_video(video, degraded, degraded_fps)
        recipes[case] = {
            "operation": operation, "severity": SEVERITY, "seed": row["operation_seeds"][operation],
            "recipe": "white-v2", "fps": degraded_fps, "frame_count": len(degraded),
            "shape": list(degraded[0].shape), "retained_indices": timing["retained_indices"],
            "source_id": "043", "source_frames": FRAMES, "source_fps": FPS,
            "source_sha256_first_25_frames": source_hash,
            "gt_frames": (timing["retained_indices"][-1] + 1
                          if operation == "low frame rate" else FRAMES),
            "input_frames_dir": str(frame_dir.resolve()), "input_video": str(video.resolve()),
        }
    if VIDEO_SWEEP_MODEL_ALLOWLIST:
        for case, (operation, names) in list(VIDEO_CASES.items()):
            VIDEO_CASES[case] = (operation, [name for name in names
                                              if name in VIDEO_SWEEP_MODEL_ALLOWLIST])
        VIDEO_CASES = {case: value for case, value in VIDEO_CASES.items() if value[1]}
    protocol = {
        "suite": "video-toolbox-sweep-043-v1",
        "source": str(SOURCE), "source_id": "043", "source_shape": [720, 1280, 3],
        "source_frames_used": FRAMES, "source_fps": FPS,
        "recipe": "V4 white-v2 from identifier-test-v1/single.jsonl",
        "severity": SEVERITY, "cases": recipes,
        "models": {case: names for case, (_, names) in VIDEO_CASES.items()},
        "model_allowlist": sorted(VIDEO_SWEEP_MODEL_ALLOWLIST),
        "model_count": sum(len(names) for _, names in VIDEO_CASES.values()),
        "exclusions": ["all frame-wise image restoration models",
                       "dehazeformer is frame-wise and was excluded",
                       "FastLLVE is included because it consumes a video tensor despite its toolbox category name"],
        "metrics": ["PSNR", "SSIM"],
        "optional_metrics": ["LPIPS", "MANIQA", "CLIP-IQA", "MUSIQ"],
        "metric_note": "PSNR/SSIM are computed locally. Optional pyiqa metrics are skipped to avoid unapproved weight downloads.",
    }
    write_json(OUT / "protocol.json", protocol)
    print(json.dumps({"prepared": True, "model_count": protocol["model_count"],
                      "cases": {k: (v["frame_count"], v["fps"], v["shape"])
                                for k, v in recipes.items()}}, indent=2))


def load_configs():
    import yaml
    primary = yaml.safe_load(TOOL_CONFIG.read_text())["toolbox"]
    all_names = {name for names in yaml.safe_load(BASELINE_CONFIG.read_text())["toolbox"]["image_tools"].values()
                 for name in names}
    configs = {}
    for name in all_names:
        if name not in primary["models"]:
            raise RuntimeError(f"No model configuration for {name} in current A config: {name}")
        configs[name] = dict(primary["models"][name])
    configs["gimmvfi_r_arb"]["target_fps"] = 24
    configs["gimmvfi_f_arb"]["target_fps"] = 24
    return configs


def frame_metrics(frames, reference):
    import numpy as np
    import cv2
    if len(frames) != len(reference) or frames[0].shape != reference[0].shape:
        raise ValueError(f"Strict metric alignment failed: {len(frames)} vs {len(reference)} frames")
    psnr, ssim = [], []
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    for image, target in zip(frames, reference, strict=True):
        x, y = image.astype(np.float64), target.astype(np.float64)
        mse = float(np.mean((x - y) ** 2))
        psnr.append(10 * math.log10(255 ** 2 / mse) if mse else float("inf"))
        means_x = cv2.GaussianBlur(x, (11, 11), 1.5)
        means_y = cv2.GaussianBlur(y, (11, 11), 1.5)
        var_x = cv2.GaussianBlur(x * x, (11, 11), 1.5) - means_x * means_x
        var_y = cv2.GaussianBlur(y * y, (11, 11), 1.5) - means_y * means_y
        cov = cv2.GaussianBlur(x * y, (11, 11), 1.5) - means_x * means_y
        score = ((2 * means_x * means_y + c1) * (2 * cov + c2) /
                 ((means_x * means_x + means_y * means_y + c1) * (var_x + var_y + c2)))
        ssim.append(float(np.mean(score)))
    finite = [value for value in psnr if math.isfinite(value)]
    return {"psnr": (float(np.mean(finite)) if len(finite) == len(psnr) else None),
            "psnr_perfect": len(finite) != len(psnr),
            "ssim": float(np.mean(ssim)), "frame_count": len(frames),
            "psnr_frame_std": (float(np.std(psnr)) if len(finite) == len(psnr) else None),
            "ssim_frame_std": float(np.std(ssim))}


def optional_metrics(frames, reference):
    # Optional pyiqa metrics can trigger external checkpoint downloads on first
    # use. Keep this experiment self-contained and report why they are omitted.
    return {"lpips": None, "maniqa": None, "clipiqa": None, "musiq": None}, (
        "skipped: optional pyiqa weights are not verified locally; no downloads")


def input_and_gt(case):
    import json
    from baseline.media import read_media
    protocol = json.loads((OUT / "protocol.json").read_text())
    row = protocol["cases"][case]
    degraded, fps = read_media(row["input_frames_dir"])
    gt, gt_fps = read_media(OUT / "gt" / "frames")
    op = row["operation"]
    if op == "low frame rate":
        # Keep only GT through the input's final retained index.
        gt = gt[:row["retained_indices"][-1] + 1]
    # Keep the degraded source geometry here. The caller performs one explicit
    # alignment for baseline metrics, avoiding a second alignment of an already
    # densified low-FPS sequence.
    if fps > 0 and op not in ("low frame rate",) and gt_fps != FPS:
        raise RuntimeError("Unexpected GT fps")
    return degraded, fps, gt, FPS, row


def child_state(stage, **payload):
    path = os.environ.get("VIDEO_SWEEP_CHILD_STATE")
    if path:
        write_json(Path(path), {"pid": os.getpid(), "stage": stage, "time": time.time(), **payload})


def wait_for_card(*, max_used_mib=5000):
    uuid = os.environ.get("INNOV1_GPU_UUID")
    if not uuid:
        child_state("running", gpu=None)
        return
    query = "memory.free" if VIDEO_SWEEP_ALLOW_SHARED else "memory.used"
    while True:
        child_state("waiting_gpu", gpu=uuid, threshold_mib=(
            VIDEO_SWEEP_MIN_FREE_MIB if VIDEO_SWEEP_ALLOW_SHARED else max_used_mib))
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "-i", uuid, "--query-gpu="+query,
                 "--format=csv,noheader,nounits"], text=True, timeout=15).strip()
            value = int(output.split()[0])
            ready = (value >= VIDEO_SWEEP_MIN_FREE_MIB if VIDEO_SWEEP_ALLOW_SHARED
                     else value < max_used_mib)
            if ready:
                child_state("running", gpu=uuid, memory_free_mib=value if VIDEO_SWEEP_ALLOW_SHARED else None,
                            memory_used_mib=value if not VIDEO_SWEEP_ALLOW_SHARED else None)
                return
        except (OSError, ValueError, subprocess.SubprocessError):
            value = 0 if VIDEO_SWEEP_ALLOW_SHARED else max_used_mib
        relation = "free>=" if VIDEO_SWEEP_ALLOW_SHARED else "used<"
        print(f"waiting for GPU5 lease: {query}={value} MiB {relation}"
              f"{VIDEO_SWEEP_MIN_FREE_MIB if VIDEO_SWEEP_ALLOW_SHARED else max_used_mib} MiB",
              flush=True)
        time.sleep(20)


def run():
    from baseline.media import read_media
    from baseline.video_io import write_video
    from baseline.tools.local import LOCAL_REGISTRY
    configs = load_configs()
    protocol = json.loads((OUT / "protocol.json").read_text())
    summary = []
    active_cases = VIDEO_CASES
    if VIDEO_SWEEP_MODEL_ALLOWLIST:
        active_cases = {case: (op, [name for name in names
                                    if name in VIDEO_SWEEP_MODEL_ALLOWLIST])
                        for case, (op, names) in VIDEO_CASES.items()}
        active_cases = {case: value for case, value in active_cases.items() if value[1]}
    for case, (_, model_names) in active_cases.items():
        raw_input, input_fps, gt, _, row = input_and_gt(case)
        aligned_input = raw_input
        if case == "low_resolution":
            aligned_input, _, _ = __import__(
                "baseline.benchmark.geometry_scoring", fromlist=["align_input"]).align_input("sr", raw_input, gt)
        elif case == "low_frame_rate":
            aligned_input, _, _ = __import__(
                "baseline.benchmark.geometry_scoring", fromlist=["align_input"]).align_input(
                    "vfi", raw_input, gt, row["retained_indices"])
        case_dir = OUT / "results" / case
        case_dir.mkdir(parents=True, exist_ok=True)
        input_metrics = frame_metrics(aligned_input, gt)
        for name in model_names:
            record_path = case_dir / f"{name}.json"
            if record_path.exists():
                previous = json.loads(record_path.read_text())
                if previous.get("status") == "complete":
                    summary.append(previous)
                    continue
            wait_for_card()
            tool_cfg = dict(configs[name])
            if name in ("gimmvfi_r_arb", "gimmvfi_f_arb"):
                tool_cfg["target_fps"] = FPS
            started = time.monotonic()
            video = case_dir / f"{name}.mp4"
            frames_dir = case_dir / f"{name}_frames"
            # Results without a complete JSON record can only be remnants of an
            # interrupted attempt. Remove those exact per-model artifacts.
            if not record_path.exists():
                if video.exists(): video.unlink()
                if frames_dir.exists():
                    import shutil
                    shutil.rmtree(frames_dir)
            base = {"case": case, "operation": row["operation"], "model": name,
                    "input_psnr": input_metrics["psnr"], "input_ssim": input_metrics["ssim"],
                    "input_fps": input_fps, "input_frames": len(raw_input),
                    "gt_frames": len(gt), "gt_shape": list(gt[0].shape),
                    "model_config_sha256": hashlib.sha256(
                        json.dumps(tool_cfg, sort_keys=True, default=str).encode()).hexdigest()}
            try:
                available = LOCAL_REGISTRY[name](tool_cfg).availability()
                if available["status"] == "unavailable":
                    raise FileNotFoundError(available["reason"])
                tool = LOCAL_REGISTRY[name](tool_cfg)
                outputs, output_fps = tool.run(raw_input, fps=input_fps, return_fps=True)
                if case == "low_resolution" and outputs[0].shape != gt[0].shape:
                    import cv2
                    outputs = [cv2.resize(frame, (gt[0].shape[1], gt[0].shape[0]),
                                          interpolation=cv2.INTER_CUBIC) for frame in outputs]
                    geometry_alignment = "bicubic_to_720p"
                else:
                    geometry_alignment = "strict"
                if len(outputs) != len(gt) or outputs[0].shape != gt[0].shape:
                    raise ValueError(f"Output/GT mismatch frames={len(outputs)}/{len(gt)}, "
                                     f"shape={outputs[0].shape}/{gt[0].shape}, fps={output_fps}")
                if abs(output_fps - FPS) > 1e-5:
                    raise ValueError(f"Output FPS {output_fps} != GT fps {FPS}")
                if not frames_dir.exists():
                    from baseline.media import write_frames
                    write_frames(frames_dir, outputs, output_fps)
                if not video.exists():
                    write_video(video, outputs, output_fps)
                metrics = frame_metrics(outputs, gt)
                extra, metric_error = optional_metrics(outputs, gt)
                base.update(status="complete", output_video=str(video.resolve()),
                            output_frames=str(frames_dir.resolve()),
                            output_fps=output_fps, output_count=len(outputs),
                            output_alignment=geometry_alignment, metrics=metrics,
                            optional_metrics=extra, optional_metric_error=metric_error)
            except Exception as error:
                base.update(status="error", error_type=type(error).__name__, error=str(error),
                            traceback=traceback.format_exc()[-6000:])
            base["seconds"] = time.monotonic() - started
            write_json(record_path, base)
            summary.append(base)
            print(case, name, base["status"], base.get("metrics", {}).get("psnr"),
                  base.get("seconds"), flush=True)
    write_json(OUT / "results.json", {"results": summary})
    with (OUT / "summary.csv").open("w", newline="") as stream:
        fields = ["case", "model", "status", "input_psnr", "input_ssim",
                  "psnr", "ssim", "lpips", "maniqa", "clipiqa", "musiq", "seconds",
                  "output_video", "error"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in summary:
            metrics, optional = row.get("metrics", {}), row.get("optional_metrics", {})
            writer.writerow({"case": row["case"], "model": row["model"], "status": row["status"],
                             "input_psnr": row.get("input_psnr"), "input_ssim": row.get("input_ssim"),
                             "psnr": metrics.get("psnr"), "ssim": metrics.get("ssim"),
                             **optional, "seconds": row.get("seconds"),
                             "output_video": row.get("output_video"), "error": row.get("error")})
    good = [r for r in summary if r.get("status") == "complete"]
    grouped = {}
    for case, (_, names) in VIDEO_CASES.items():
        rows = [r for r in good if r["case"] == case]
        grouped[case] = {"expected": len(names), "complete": len(rows),
                         "best_psnr_model": (max(rows, key=lambda r:r["metrics"]["psnr"])["model"]
                                             if rows else None),
                         "best_psnr": (max(r["metrics"]["psnr"] for r in rows) if rows else None),
                         "input_psnr": rows[0]["input_psnr"] if rows else None,
                         "mean_psnr_gain": (statistics.mean(r["metrics"]["psnr"]-r["input_psnr"]
                                                            for r in rows) if rows else None)}
    write_json(OUT / "summary.json", {"model_count": len(summary), "complete": len(good),
                                      "failed": len(summary)-len(good), "by_degradation": grouped})
    child_state("finished", completed=len(good), total=len(summary))
    print("Summary:", json.dumps(grouped, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--run-only", action="store_true")
    args = parser.parse_args()
    if not args.run_only:
        prepare()
    if not args.prepare_only:
        run()


if __name__ == "__main__":
    main()
