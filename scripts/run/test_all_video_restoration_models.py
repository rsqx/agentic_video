#!/usr/bin/env python3
"""Benchmark every registered video restoration tool on matched synthetic clips.

The script intentionally keeps each model in the project's isolated LocalTool
worker. It generates one single-degradation clip per active ``video_*`` task,
tries every configured checkpoint, saves the restored video and frames, and
records PSNR, SSIM, wall time, and peak CUDA memory reported by the worker.

GPU policy is conservative by default. A worker starts only when one GPU has no
compute applications, zero utilization, and at least 24 GiB free. Use
``--allow-shared`` only for a deliberate shared-GPU run.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.pop("PYTHONPATH", None)

VIDEO_TASKS = {
    "video_decompression": "compression",
    "video_denoising": "noise",
    "video_deblurring": "blur",
    "video_super_resolution": "low resolution",
    "video_dehazing": "haze",
    "video_deraining": "rain",
    "video_frame_interpolation": "low frame rate",
    "low_light_enhancement": "dark",
}
DEGRADATION_TO_TASK = {value: key for key, value in VIDEO_TASKS.items()}
EXTRA_VIDEO_MODELS = {
    # These are video-capable and registered under an image task, or registered
    # but intentionally absent from the active candidate list.
    "realbasicvsr": "video_super_resolution",
    "vimpnet": "video_deraining",
}
EXTRA_CHECKPOINTS = {
    # The repository keeps the three official FastLLVE domain checkpoints as
    # siblings, while baseline_p0.yaml selects only indoor.pth.
    "fastllve": [
        "/data0/rrj/checkpoints/fastllve/indoor.pth",
        "/data0/rrj/checkpoints/fastllve/outdoor.pth",
        "/data0/rrj/checkpoints/fastllve/smid.pth",
    ],
}

# Memory tiers: measured or estimated GPU demand per model on a 25-frame 720p
# clip.  "light" models run on a shared card with >=12 GiB free; "heavy" models
# need a mostly-empty card (>=24 GiB free, and preferably no other compute).
# Evidence: VRT tiles use 2.1/3.8/6.2/9.2 GiB at tile 64/96/128/160 (worker.py
# defaults to [40,64,64]); GIMM-VFI peaked at ~10.7 GiB in the sweep; FastLLVE
# is estimated at 15-22 GiB (its 3D conv holds full-resolution activations);
# BasicVSR++/RealBasicVSR/RVRT/ViMP-Net are whole-clip models; the small
# image-style models (MirNet/RQ-LLIE/AverNet/MAPNet/DehazeFormer/S2VD/DSTNet)
# fit in ~4-8 GiB.
MEMORY_TIERS = {
    "light": {
        "mirnet", "rqllie_lolv1", "rqllie_lolv2_real", "rqllie_lolv2_syn",
        "avernet", "mapnet", "dehazeformer", "s2vd_nturain",
        "rainmamba_lwdds", "rainmamba_vidss", "rainmamba_vrds",
        "dstnet_gopro", "dstnet_gopro_large", "dstnet_dvd", "dstnet_bsd",
    },
    "heavy": {
        "vrt_denoise", "vrt_deblur", "vrt_sr",
        "rvrt_denoise_davis", "rvrt_deblur_dvd", "rvrt_deblur_gopro",
        "rvrt_sr_bi_reds", "rvrt_sr_bi_vimeo", "rvrt_sr_bd_vimeo",
        "basicvsrpp", "realbasicvsr", "fastllve", "vimpnet",
        "gimmvfi_r_arb", "gimmvfi_f_arb",
    },
}
DEFAULT_LIGHT_MIN_FREE_MIB = 12288
DEFAULT_HEAVY_MIN_FREE_MIB = 24576


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline_p0.yaml")
    parser.add_argument("--source", default="/data0/rrj/datasets/REDS/train_sharp/043")
    parser.add_argument("--output", default="experiments/all-video-restoration-v1")
    parser.add_argument("--frames", type=int, default=25)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--severity", choices=("low", "medium", "high"), default="medium")
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--min-free-mib", type=int, default=None,
                        help="Override the memory tier threshold (default: per-model tier)")
    parser.add_argument("--poll-seconds", type=float, default=30)
    parser.add_argument("--idle-confirmations", type=int, default=2,
                        help="Consecutive idle observations required before leasing")
    parser.add_argument("--max-wait-seconds", type=float, default=None,
                        help="Give up after this long; default waits forever")
    parser.add_argument("--allow-shared", action="store_true")
    parser.add_argument("--shared-max-utilization", type=float, default=50.0,
                        help="With --allow-shared, refuse cards above this utilization")
    parser.add_argument("--no-recheck", action="store_true",
                        help="Skip the between-model lease recheck")
    parser.add_argument("--models", nargs="*", help="optional model-name filter")
    parser.add_argument("--tasks", nargs="*", help="optional video task filter")
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--tier", choices=("all", "light", "heavy"), default="all",
                        help="Model memory tier to run. 'all' runs light models first, "
                             "then re-leases a larger card for heavy models")
    parser.add_argument("--light-allow-shared", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Light tier may share a card with other processes when "
                             "free memory and utilization thresholds are met")
    return parser.parse_args()


def model_tier(name):
    """Return 'light' or 'heavy' for a model name."""
    if name in MEMORY_TIERS["heavy"]:
        return "heavy"
    return "light"


def tier_min_free_mib(tier, override=None):
    if override is not None:
        return override
    return DEFAULT_HEAVY_MIN_FREE_MIB if tier == "heavy" else DEFAULT_LIGHT_MIN_FREE_MIB


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def acquire_gpu(args, output, *, tier="all", min_free_mib=None, allow_shared=None):
    """Lease one card with the shared stronger waiter (lock + state + recheck).

    When launched by ``scripts/gpu/wait_for_gpu_lease.py``, the parent already
    holds the workspace lock and passes the UUID in ``LEASED_GPU_UUID``; this
    process adopts that lease instead of trying to lock the same card again.
    """
    from baseline.gpu_lease import GpuLease, LeaseCriteria
    if min_free_mib is None:
        min_free_mib = tier_min_free_mib(tier if tier in ("light", "heavy") else "heavy",
                                         args.min_free_mib)
    if allow_shared is None:
        allow_shared = args.allow_shared or (tier == "light" and args.light_allow_shared)
    criteria = LeaseCriteria(
        min_free_mib=min_free_mib,
        allow_shared=allow_shared,
        shared_max_utilization=args.shared_max_utilization,
        gpu=str(args.gpu) if args.gpu is not None else None,
        idle_confirmations=args.idle_confirmations,
        poll_seconds=args.poll_seconds,
    )
    lease = GpuLease(
        criteria,
        name=f"test-all-video-restoration-{tier}",
        state_path=Path(output) / "gpu-waiter-state.json",
        log_path=Path(output) / "gpu-waiter.log",
    )
    adopted = os.environ.pop("LEASED_GPU_UUID", "").strip()
    if adopted:
        acquired = lease.adopt(adopted)
        return lease, acquired
    acquired = lease.acquire(no_wait=args.no_wait, max_wait_seconds=args.max_wait_seconds)
    return lease, acquired


def split_tiers(tasks, tier_filter="all"):
    """Split ``{task: [model, ...]}`` into light/heavy tiers, preserving order."""
    tiers = {}
    for task, names in tasks.items():
        for name in names:
            tier = model_tier(name)
            if tier_filter != "all" and tier != tier_filter:
                continue
            tiers.setdefault(tier, {}).setdefault(task, []).append(name)
    ordered = {}
    for tier in ("light", "heavy"):
        if tier in tiers:
            ordered[tier] = tiers[tier]
    return ordered


def load_frames(path, count):
    import cv2
    frames = []
    for index in range(count):
        frame = cv2.imread(str(Path(path) / f"{index:08d}.png"))
        if frame is None:
            raise FileNotFoundError(Path(path) / f"{index:08d}.png")
        frames.append(frame)
    return frames


def make_cases(source, frames, fps, severity, seed):
    from baseline.data.degradations import synthesize_video
    import hashlib
    cases = {}
    for operation in sorted(set(VIDEO_TASKS.values())):
        operation_seed = seed + int.from_bytes(
            hashlib.sha256(operation.encode()).digest()[:4], "big") % 100000
        degraded, output_fps, timing = synthesize_video(
            source, fps, [operation], severity, operation_seed,
            recipe="white-v2")
        cases[operation] = {"frames": degraded, "fps": output_fps,
                            "timing": timing, "seed": operation_seed}
    return cases


def frame_metrics(frames, reference):
    import cv2
    import numpy as np
    if len(frames) != len(reference) or frames[0].shape != reference[0].shape:
        raise ValueError(f"strict output/reference mismatch {len(frames)} vs {len(reference)}")
    psnr, ssim = [], []
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    for image, target in zip(frames, reference, strict=True):
        x, y = image.astype(np.float64), target.astype(np.float64)
        mse = float(np.mean((x - y) ** 2))
        psnr.append(10 * math.log10(255 ** 2 / mse) if mse else float("inf"))
        mx = cv2.GaussianBlur(x, (11, 11), 1.5)
        my = cv2.GaussianBlur(y, (11, 11), 1.5)
        vx = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mx * mx
        vy = cv2.GaussianBlur(y * y, (11, 11), 1.5) - my * my
        cov = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mx * my
        score = ((2 * mx * my + c1) * (2 * cov + c2) /
                 ((mx * mx + my * my + c1) * (vx + vy + c2)))
        ssim.append(float(score.mean()))
    return {"psnr": float(sum(psnr) / len(psnr)), "ssim": float(sum(ssim) / len(ssim)),
            "psnr_frame_std": float(np.std(psnr)), "ssim_frame_std": float(np.std(ssim)),
            "frame_count": len(frames)}


def resolve_weights(name, cfg):
    """Return configured checkpoint plus optional explicit sibling checkpoints."""
    checkpoint = cfg.get("checkpoint")
    if not checkpoint:
        return []
    weights = [str(checkpoint)]
    for value in cfg.get("checkpoints", []) or []:
        if str(value) not in weights:
            weights.append(str(value))
    for value in EXTRA_CHECKPOINTS.get(name, []):
        if str(value) not in weights and Path(value).is_file():
            weights.append(str(value))
    return weights


class GPUMemorySampler:
    """Poll total used memory while one isolated worker is active."""

    def __init__(self, gpu_index):
        self.gpu_index = gpu_index
        self._stop = threading.Event()
        self._thread = None
        self.samples = []

    def _poll(self):
        while not self._stop.is_set():
            try:
                value = subprocess.check_output(
                    ["nvidia-smi", "-i", str(self.gpu_index),
                     "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True, timeout=5).strip()
                if value:
                    self.samples.append((time.monotonic(), int(value.split()[0])))
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
            self._stop.wait(0.05)

    def __enter__(self):
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def result(self):
        values = [value for _, value in self.samples]
        if not values:
            return {"peak_used_mib": None, "baseline_used_mib": None,
                    "peak_delta_mib": None, "samples": 0}
        baseline = values[0]
        peak = max(values)
        return {"peak_used_mib": peak, "baseline_used_mib": baseline,
                "peak_delta_mib": peak - baseline, "samples": len(values)}


def main():
    import yaml
    from baseline.media import write_frames
    from baseline.tools.local import LOCAL_REGISTRY
    from baseline.video_io import write_video

    args = parse_args()
    if args.frames < 5:
        raise ValueError("--frames must be at least 5 because the high low-frame-rate proxy drops frames")
    config = yaml.safe_load(Path(args.config).read_text())
    toolbox = config["toolbox"]
    image_tools = toolbox.get("image_tools", {})
    models = toolbox.get("models", {})
    tasks = {task: names for task, names in image_tools.items()
             if task in VIDEO_TASKS and (not args.tasks or task in args.tasks)}
    # Include video-capable models that are registered outside the active
    # video_* candidate lists, such as RealBasicVSR and ViMP-Net.
    for name, task in EXTRA_VIDEO_MODELS.items():
        if name in models and (not args.tasks or task in args.tasks):
            tasks.setdefault(task, [])
            if name not in tasks[task]:
                tasks[task].append(name)
    if args.models:
        tasks = {task: [name for name in names if name in args.models]
                 for task, names in tasks.items()}
    tasks = {task: names for task, names in tasks.items() if names}
    if not tasks:
        raise ValueError("No registered video tasks matched the filters")

    source = load_frames(args.source, args.frames)
    from baseline.video_io import validate_frames
    validate_frames(source, expected_count=args.frames)
    cases = make_cases(source, args.frames, args.fps, args.severity, args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    # Keep the exact generated inputs and clean references next to all outputs.
    write_frames(output / "ground_truth" / "frames", source, args.fps)
    write_video(output / "ground_truth" / "reference.mp4", source, args.fps)
    for operation, case in cases.items():
        write_frames(output / "inputs" / operation / "frames", case["frames"], case["fps"])
        write_video(output / "inputs" / operation / "degraded.mp4", case["frames"], case["fps"])

    tiers = split_tiers(tasks, args.tier)
    if not tiers:
        raise ValueError(f"No models matched --tier={args.tier}")
    adopted = bool(os.environ.get("LEASED_GPU_UUID", "").strip())
    if adopted and len(tiers) > 1:
        raise ValueError("When launched by wait_for_gpu_lease.py, pass --tier light or "
                         "--tier heavy; one lease covers one tier")
    reference = source
    protocol = {"config": str(Path(args.config).resolve()), "source": str(Path(args.source).resolve()),
                "frames": args.frames, "fps": args.fps, "severity": args.severity,
                "seed": args.seed, "tier_filter": args.tier,
                "tiers": {tier: {task: names for task, names in t.items()}
                          for tier, t in tiers.items()},
                "tasks": tasks, "operations": VIDEO_TASKS}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")

    rows = []
    lease_events = []
    lease = None
    try:
        for tier, tier_tasks in tiers.items():
            try:
                lease, acquired = acquire_gpu(args, output, tier=tier)
            except Exception as error:
                from baseline.gpu_lease import LeaseError
                if isinstance(error, LeaseError):
                    print(json.dumps({"stage": "no_gpu", "tier": tier,
                                      "error": str(error)}), flush=True)
                    break
                raise
            gpu = acquired.as_dict()
            gpu["uuid"] = acquired.uuid
            os.environ["CUDA_VISIBLE_DEVICES"] = acquired.uuid
            print(json.dumps({"stage": "gpu_acquired", "tier": tier, **gpu}), flush=True)
            for task, names in tier_tasks.items():
                operation = VIDEO_TASKS[task]
                case = cases[operation]
                if operation == "low frame rate":
                    # Interpolation restores the original timeline up to the last
                    # retained endpoint. Only an incomplete tail is discarded.
                    retained = case["timing"]["retained_indices"]
                    reference_case = source[:retained[-1] + 1]
                else:
                    reference_case = reference
                for name in names:
                    for checkpoint in resolve_weights(name, models[name]):
                        if not args.no_recheck:
                            from baseline.gpu_lease import process_tree_pids
                            ok, detail = lease.recheck(process_tree_pids(os.getpid()))
                            if not ok:
                                lease_events.append({"model": name, "checkpoint": checkpoint,
                                                     "recheck_ok": False, "detail": detail,
                                                     "time": time.strftime("%F %T")})
                                print(json.dumps({"stage": "lease_lost", "model": name,
                                                  "detail": detail}), flush=True)
                                if lease.adopted:
                                    # The parent waiter owns the lock; exit non-zero so
                                    # it releases and re-acquires a card for a retry.
                                    raise RuntimeError(
                                        f"adopted GPU lease lost before {name}: {detail}")
                                lease.release(reason="lost")
                                lease, acquired = acquire_gpu(args, output, tier=tier)
                                os.environ["CUDA_VISIBLE_DEVICES"] = acquired.uuid
                                lease_events.append({"model": name, "checkpoint": checkpoint,
                                                     "recheck_ok": True,
                                                     "reacquired_gpu": acquired.index,
                                                     "time": time.strftime("%F %T")})
                        started = time.monotonic()
                        row = {"task": task, "operation": operation, "model": name,
                               "checkpoint": checkpoint, "tier": tier, "status": "error"}
                        try:
                            tool_cfg = {**models[name], "checkpoint": checkpoint}
                            if name.startswith("gimmvfi_"):
                                tool_cfg["target_fps"] = args.fps
                            tool = LOCAL_REGISTRY[name](tool_cfg)
                            available = tool.availability()
                            if available["status"] == "unavailable":
                                raise FileNotFoundError(available["reason"])
                            inference_started = time.monotonic()
                            with GPUMemorySampler(acquired.index) as sampler:
                                outputs, output_fps = tool.run(
                                    case["frames"], fps=case["fps"], return_fps=True)
                            row["processing_seconds"] = time.monotonic() - inference_started
                            row["gpu_memory"] = sampler.result()
                            row["peak_gpu_memory_mib"] = row["gpu_memory"]["peak_used_mib"]
                            row["peak_gpu_memory_delta_mib"] = row["gpu_memory"]["peak_delta_mib"]
                            row["output_fps"] = output_fps
                            safe = name + "__" + Path(checkpoint).stem
                            frame_dir = output / task / safe / "frames"
                            video_path = output / task / safe / "restored.mp4"
                            write_frames(frame_dir, outputs, output_fps)
                            write_video(video_path, outputs, output_fps)
                            row["output_video"] = str(video_path.resolve())
                            row["output_frames"] = str(frame_dir.resolve())
                            row["checkpoint_sha256"] = sha256(checkpoint)
                            if not math.isclose(output_fps, args.fps):
                                raise ValueError(f"Expected {args.fps} FPS, got {output_fps}")
                            if operation == "low frame rate":
                                # Copied endpoints are exact matches with infinite PSNR.
                                # Score only reconstructed frames, at their GT indices.
                                missing = sorted(set(range(len(reference_case))) - set(retained))
                                if len(outputs) != len(reference_case) or not missing:
                                    raise ValueError("Invalid interpolated timeline")
                                row["scored_indices"] = missing
                                row["metrics"] = frame_metrics(
                                    [outputs[i] for i in missing], [reference_case[i] for i in missing])
                            else:
                                row["metrics"] = frame_metrics(outputs, reference_case)
                            row["status"] = "complete"
                        except Exception as error:
                            row["error_type"] = type(error).__name__
                            row["error"] = str(error)
                            row["traceback"] = traceback.format_exc(limit=8)
                        row["seconds"] = time.monotonic() - started
                        record = output / task / f"{name}__{Path(checkpoint).stem}.json"
                        record.parent.mkdir(parents=True, exist_ok=True)
                        record.write_text(json.dumps(row, indent=2, default=str) + "\n")
                        rows.append(row)
                        print(json.dumps({"stage": "complete", **row}, default=str), flush=True)
            lease.finish("tier_done", tier=tier, rows=len(rows), lease_events=lease_events)
            lease = None
    finally:
        if lease is not None:
            lease.finish("finished" if rows else "aborted", rows=len(rows),
                         lease_events=lease_events)
    (output / "results.json").write_text(json.dumps(rows, indent=2, default=str) + "\n")
    with (output / "summary.csv").open("w", newline="") as stream:
        fields = ["task", "operation", "model", "checkpoint", "status", "psnr", "ssim",
                  "processing_seconds", "seconds", "peak_gpu_memory_mib", "peak_gpu_memory_delta_mib",
                  "output_video", "error"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            values = {**row, **row.get("metrics", {})}
            writer.writerow(values)


if __name__ == "__main__":
    main()
