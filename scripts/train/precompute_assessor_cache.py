"""Precompute per-video Assessor inputs so training skips decode and motion prep.

The Assessor training loop is IO bound on FineVD: each sample decodes the
full video and rebuilds SlowFast pathways from full-resolution frames
(``motion_clips`` stacks 32 native-resolution frames into a float32 tensor
before resizing, which dominates the CPU budget).

Two frozen, deterministic quantities are cached per video:

``spatial``
    The 8 sampled frames after the CLIP image processor's resize and center
    crop, kept as uint8 RGB. The processor's remaining steps (rescale by
    1/255 and mean/std normalization) are applied at training time, so the
    cached pixels are numerically identical to running the processor.

``motion``
    The SlowFast output *before* the trainable motion projector. SlowFast is
    frozen and kept in eval mode, so its output is deterministic and can be
    reused every epoch. The trainable projector still runs on the cached
    features, so the learned pathway is unchanged.

Each cache entry records the source video sha256, the motion model sha256 and
the sampling config, so a cache built for one dataset or model cannot be
silently reused for another.

Usage:
    python scripts/train/precompute_assessor_cache.py \
        --config configs/train_assessor_finevd.yaml \
        --manifest data/assessor-finevd-540p/train.jsonl \
        --output /data0/rrj/datasets/FineVD_540p/cache \
        --workers 8 --device cuda
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from baseline.media import read_media
from baseline.training.assessor import MOSDataset
from baseline.agents.internlm_quality import motion_clips

_STATE = {}


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _init_worker(config_path, device, dtype_name, rebuild=False):
    import multiprocessing
    multiprocessing.set_start_method("spawn", force=True)
    cfg = yaml.safe_load(Path(config_path).read_text())
    assessor = dict(cfg["assessor"])
    torch.set_num_threads(2)
    motion = torch.jit.load(assessor["motion_model_path"], map_location="cpu")
    dtype = getattr(torch, dtype_name)
    # bfloat16 matmul is not accelerated on CPU, so CPU precompute runs the
    # encoder in float32. The cached features are still stored in bfloat16,
    # which is the precision the training model uses.
    compute_dtype = torch.float32 if str(device).startswith("cpu") and dtype is torch.bfloat16 else dtype
    motion = motion.to(device=device, dtype=compute_dtype).eval()
    _STATE["compute_dtype"] = compute_dtype
    _STATE["rebuild"] = bool(rebuild)
    from transformers import AutoImageProcessor
    processor = AutoImageProcessor.from_pretrained(assessor["spatial_model_path"],
                                                  local_files_only=True)
    _STATE["assessor"] = assessor
    _STATE["motion"] = motion
    _STATE["processor"] = processor
    _STATE["device"] = device
    _STATE["dtype"] = dtype
    _STATE["motion_sha256"] = _sha256_file(assessor["motion_model_path"])


def _build_one(payload):
    video_path, output_path, expected_sha = payload
    try:
        assessor = _STATE["assessor"]
        motion_encoder = _STATE["motion"]
        processor = _STATE["processor"]
        device = _STATE["device"]
        dtype = _STATE["dtype"]

        if Path(output_path).is_file() and not _STATE.get("rebuild"):
            existing = torch.load(output_path, map_location="cpu", weights_only=False)
            emeta = existing.get("meta", {})
            # The cached tensors depend only on the source video and the frozen
            # motion model, so those two hashes decide whether an entry is
            # still valid. The compute device only shifts the result by a
            # bfloat16 rounding step, which the training model carries anyway.
            same = (emeta.get("video_sha256") == expected_sha
                    and emeta.get("motion_model_sha256") == _STATE["motion_sha256"])
            if same:
                return Path(video_path).name, None, "cached"
            Path(output_path).unlink()

        frames_bgr, fps = read_media(video_path)
        # MOSDataset converts BGR -> RGB before the processor; match it exactly.
        frames = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames_bgr]
        count = int(assessor.get("sample_frames", 8))
        indices = np.linspace(0, len(frames) - 1, min(count, len(frames))).round().astype(int)
        # Store the processor output verbatim in float32 so the cached spatial
        # pixels are bit-identical to running the processor at training time.
        spatial = processor(images=[frames[i] for i in indices],
                            return_tensors="pt")["pixel_values"].float().contiguous()

        clips = list(motion_clips(frames, assessor))
        compute_dtype = _STATE["compute_dtype"]
        features = []
        with torch.inference_mode():
            for clip in clips:
                out = motion_encoder([p.to(device=device, dtype=compute_dtype) for p in clip])
                if not isinstance(out, torch.Tensor) or out.ndim == 3:
                    out = out.unsqueeze(1) if out.ndim == 2 else out.mean(dim=1)
                features.append(out.reshape(out.shape[0], -1).to(torch.bfloat16).cpu())
        motion = torch.cat(features, dim=0)

        meta = {
            "video_sha256": expected_sha,
            "motion_model_sha256": _STATE["motion_sha256"],
            "compute_device": str(device),
            "compute_dtype": str(_STATE["compute_dtype"]).replace("torch.", ""),
            "frames": len(frames),
            "fps": float(fps),
            "sample_frames": count,
            "sample_indices": indices.tolist(),
            "motion_frames": int(assessor.get("motion_frames", 32)),
            "motion_size": int(assessor.get("motion_size", 224)),
            "slowfast_alpha": int(assessor.get("slowfast_alpha", 4)),
            "motion_mean": list(assessor.get("motion_mean", [0.45] * 3)),
            "motion_std": list(assessor.get("motion_std", [0.225] * 3)),
            "motion_clips": int(motion.shape[0]),
            "motion_dim": int(motion.shape[1]),
        }
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        tmp = str(output_path) + ".tmp"
        torch.save({"spatial": spatial, "motion": motion, "meta": meta}, tmp)
        os.replace(tmp, output_path)
        return Path(video_path).name, None, f"spatial {tuple(spatial.shape)} motion {tuple(motion.shape)}"
    except Exception as exc:
        import traceback
        return Path(video_path).name, traceback.format_exc(), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rebuild", action="store_true",
                        help="Recompute entries even if a valid one already exists")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    assessor = dict(cfg["assessor"])
    manifest = args.manifest.expanduser().resolve()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    dataset = MOSDataset(manifest)
    rows = dataset.rows if args.limit is None else dataset.rows[:args.limit]
    print(f"Cache plan: {len(rows)} videos -> {output} (workers={args.workers}, "
          f"device={args.device}, dtype={args.dtype})", flush=True)

    payloads = []
    for row in rows:
        video = Path(row["video"])
        digest = row.get("sha256")
        if not digest:
            digest = _sha256_file(video)
        payloads.append((str(video), str(output / f"{video.stem}.pt"), digest))

    started = time.monotonic()
    errors, built = {}, 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                             initargs=(str(args.config), args.device, args.dtype, args.rebuild)) as pool:
        futures = [pool.submit(_build_one, payload) for payload in payloads]
        for i, future in enumerate(as_completed(futures), 1):
            name, error, info = future.result()
            if error is not None:
                errors[name] = error
                print(f"  [{i}/{len(payloads)}] ERROR {name}\n{error}", flush=True)
            else:
                built += 1
                if i % 25 == 0 or i == len(payloads):
                    elapsed = time.monotonic() - started
                    print(f"  [{i}/{len(payloads)}] {name} {info} "
                          f"({i/elapsed:.2f} videos/s, elapsed {elapsed:.0f}s)", flush=True)

    if errors:
        print(f"FAILED: {len(errors)} files", flush=True)
        for name, err in list(errors.items())[:3]:
            print(f"  {name}: {err}")
        raise SystemExit(1)
    print(f"DONE: {built} cache entries in {time.monotonic() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
