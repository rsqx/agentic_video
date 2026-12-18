"""Stage-level timing for the Assessor training loop.

Isolates the cost of each stage in ``sample_forward`` so the dominant
bottleneck can be identified before optimizing. Stages measured:

* ``decode``      - full-video RGB decode (read_media)
* ``spatial``     - CLIP processor on the sampled frames
* ``motion_prep`` - motion_clips(): stack full-resolution frames, resize,
                     normalize (CPU, pure PyTorch)
* ``motion_fwd``  - frozen SlowFast forward on the prepared pathways
* ``lm_fwd``      - InternLM forward + backward through the full model

Usage:
    python scripts/benchmark_assessor_stages.py --config configs/train_assessor_finevd.yaml \
        --manifest data/assessor-finevd-540p/train.jsonl --samples 8
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from baseline.media import read_media
from baseline.training.assessor import MOSDataset, configure_trainable, sample_forward
from baseline.agents.internlm_quality import LocalInternLMBackend, motion_clips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--skip-model", action="store_true",
                        help="Only time CPU stages (decode/spatial/motion_prep)")
    args = parser.parse_args()

    import yaml
    cfg = yaml.safe_load(args.config.read_text())
    assessor = dict(cfg["assessor"])
    options = dict(cfg["training"])
    dataset = MOSDataset(args.manifest.expanduser().resolve())

    totals = {}
    frames_cache = []
    for index in range(min(args.samples, len(dataset))):
        row = dataset.rows[index]
        started = time.monotonic()
        frames, fps = read_media(row["video"])
        decode = time.monotonic() - started
        frames_cache.append(frames)

        # Spatial: sampled frames through the CLIP processor.
        started = time.monotonic()
        pixels = None
        if not args.skip_model:
            from transformers import CLIPImageProcessor
            processor = CLIPImageProcessor.from_pretrained(assessor["spatial_model_path"])
            count = assessor.get("sample_frames", 8)
            indices = np.linspace(0, len(frames) - 1, min(count, len(frames))).round().astype(int)
            pixels = processor(images=[frames[i] for i in indices], return_tensors="pt")["pixel_values"]
        spatial = time.monotonic() - started

        # Motion: build pathways (CPU) from the full video.
        started = time.monotonic()
        clips = list(motion_clips(frames, assessor))
        motion_prep = time.monotonic() - started

        totals.setdefault("decode", []).append(decode)
        totals.setdefault("spatial", []).append(spatial)
        totals.setdefault("motion_prep", []).append(motion_prep)
        totals.setdefault("frames", []).append(len(frames))
        totals.setdefault("clips", []).append(len(clips))
        if index == 0:
            print(f"  sample0: {len(frames)} frames, {len(clips)} motion clips, "
                  f"pixels={tuple(pixels.shape) if pixels is not None else 'skipped'}", flush=True)

    if args.skip_model:
        report(totals)
        return

    # Model stages.
    runtime = LocalInternLMBackend(assessor, training=True)
    model = runtime.model
    configure_trainable(model, options)
    device = next(model.quality_head.parameters()).device
    dtype = next(model.spatial_projector.parameters()).dtype

    motion_fwd, lm_fwd = [], []
    for frames in frames_cache:
        clips = list(motion_clips(frames, assessor))
        started = time.monotonic()
        with torch.inference_mode():
            for clip in clips:
                model.encode_motion([p.to(device=device, dtype=dtype) for p in clip])
        motion_fwd.append(time.monotonic() - started)

        sample = {"frames": frames, "mos": 50.0, "focus": None}
        started = time.monotonic()
        result = sample_forward(model, runtime.tokenizer, runtime.processor, sample, assessor)
        result["loss"].backward()
        lm_fwd.append(time.monotonic() - started)
        model.zero_grad(set_to_none=True)

    totals["motion_fwd"] = motion_fwd
    totals["lm_fwd"] = lm_fwd
    report(totals)


def report(totals):
    print()
    print(f"{'stage':<14}{'total(s)':>12}{'mean(s)':>12}{'share':>10}")
    print("-" * 48)
    computed = {k: sum(v) for k, v in totals.items()
                if k not in ("frames", "clips") and isinstance(v, list) and v and isinstance(v[0], (int, float))}
    grand = sum(computed.values()) or 1.0
    for key, value in computed.items():
        mean = value / len(totals[key])
        print(f"{key:<14}{value:>12.2f}{mean:>12.3f}{100*value/grand:>9.1f}%")
    print("-" * 48)
    print(f"{'TOTAL':<14}{grand:>12.2f}")
    if "frames" in totals:
        print(f"  frames/video: mean={np.mean(totals['frames']):.0f}")
        print(f"  motion clips/video: mean={np.mean(totals['clips']):.1f}")


if __name__ == "__main__":
    main()
