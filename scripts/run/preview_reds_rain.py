"""Build a standalone paired preview of three rain synthesis recipes."""
from argparse import ArgumentParser
from math import isclose
from pathlib import Path

import numpy as np

from baseline.data.degradations import rain_kernel, synthesize
from baseline.media import write_frames
from compare_reds_derainers import LOCAL_REGISTRY, MANIFEST, ROOT, cv2, pair_rows
from compare_reds_derainers import psnr, read_media, render, score_frames, write_record, yaml
from demo_reds_restoration_tools import export


def blend(frame, opacity):
    srgb = frame.astype(np.float32) / 255
    linear = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    # White rain in linear light, with headroom for the underlying texture.
    mixed = linear + (1 - linear) * opacity[:, :, None]
    srgb = np.where(mixed <= .0031308, 12.92 * mixed, 1.055 * mixed ** (1 / 2.4) - .055)
    return np.rint(srgb * 255).astype(np.uint8)


def layered_alpha(shape, seed, count):
    height, width = shape
    rng = np.random.default_rng(seed)
    layers = []
    # Length, angle from vertical, streak count, speed, and peak opacity.
    for length, angle, density, speed, opacity in (
        (7, 8, .0022, 2.0, .22), (13, 12, .0018, 3.8, .34), (21, 16, .0008, 6.0, .49)
    ):
        n = max(1, round(height * width * density))
        x, y = rng.uniform(0, width, n), rng.uniform(0, height, n)
        vy = speed * rng.uniform(.8, 1.2, n)
        vx = vy * np.tan(np.deg2rad(angle + rng.uniform(-3, 3, n)))
        strength = opacity * rng.uniform(.65, 1, n)
        kernel = rain_kernel(length, angle)
        layers.append((x, y, vx, vy, strength, kernel / kernel.max()))
    for _ in range(count):
        remaining = np.ones(shape, np.float32)
        for x, y, vx, vy, strength, kernel in layers:
            # Keep tracks continuous until they leave the image, then respawn.
            impulse = np.zeros(shape, np.float32)
            xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
            visible = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
            np.maximum.at(impulse, (yi[visible], xi[visible]), strength[visible])
            alpha = cv2.filter2D(impulse, -1, kernel, borderType=cv2.BORDER_CONSTANT)
            remaining *= 1 - np.clip(alpha, 0, .65)
            x += vx
            y += vy
            expired = (x >= width + 12) | (y >= height + 12)
            x[expired] = rng.uniform(0, width, expired.sum())
            y[expired] = -rng.uniform(1, 12, expired.sum())
        yield 1 - remaining


def measure(gt, raw, restored):
    delta = np.asarray(raw, dtype=np.int16) - gt
    mask = np.any(delta != 0, axis=-1)
    saturated = np.any((np.asarray(raw) == 255) & (delta > 0), axis=-1)
    result = {
        "coverage_pct": 100 * float(mask.mean()),
        "new_saturation_in_rain_pct": 100 * float(saturated[mask].mean()),
        "input_psnr_db": psnr(score_frames(raw, gt)),
        "input_rain_mae": float(np.abs(delta[mask]).mean()),
    }
    if restored is not None:
        residual = np.asarray(restored, dtype=np.int16) - gt
        result.update(output_psnr_db=psnr(score_frames(restored, gt)),
                      output_rain_mae=float(np.abs(residual[mask]).mean()),
                      output_background_mae=float(np.abs(residual[~mask]).mean()))
        result["gain_db"] = result["output_psnr_db"] - result["input_psnr_db"]
    return result, mask


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source", default="012", help="REDS v2 test source ID")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    sample = next(((row, ref) for row, ref in pair_rows(MANIFEST)
                   if row["source_id"] == args.source and row["severity"] == "medium"
                   and row["operations"] == ["rain"]), None)
    if sample is None:
        parser.error(f"No medium rain test sample for source {args.source}")
    row, reference = sample
    gt, fps = read_media(reference)
    old, rate = read_media(MANIFEST.parent / row["video"])
    if len(gt) != len(old) or not isclose(fps, rate):
        raise ValueError("Rain input and reference have different timelines")
    gt, old = gt[:17], old[:17]
    seed = row["seed"]
    if not all(np.array_equal(a, b) for a, b in zip(synthesize(gt, ["rain"], "medium", seed), old, strict=True)):
        raise ValueError("The legacy rain recipe did not reproduce the frozen sample")
    # A black reference recovers the legacy rain layer before background clipping.
    layer = synthesize([np.zeros_like(frame) for frame in gt], ["rain"], "medium", seed)
    alpha = [blend(frame, .75 * (rain[:, :, 0].astype(np.float32) / 255))
             for frame, rain in zip(gt, layer, strict=True)]
    layered = [blend(frame, opacity)
               for frame, opacity in zip(gt, layered_alpha(gt[0].shape[:2], seed, len(gt)), strict=True)]
    config = yaml.safe_load((ROOT / "configs/baseline_p0.yaml").read_text())["toolbox"]["models"]["s2vd_nturain"]
    tool = LOCAL_REGISTRY["s2vd_nturain"]({**config, "device": args.device})
    args.output.mkdir(parents=True, exist_ok=False)
    write_frames(args.output / "reference", gt, fps)
    records = {}
    entries = []
    failed = False
    frame_index = 7
    for name, title, raw in (("legacy", "旧配方", old), ("alpha", "半透明", alpha),
                             ("layered", "多层运动", layered)):
        print(f"Running {name}", flush=True)
        folder = args.output / name
        write_frames(folder / "input", raw, fps)
        export(folder / "input.mp4", raw, fps)
        restored = None
        try:
            restored, rate = tool.run(raw, fps=fps, return_fps=True)
            if len(restored) != len(gt) or not isclose(fps, rate) or restored[0].shape != gt[0].shape:
                raise ValueError("Unexpected restoration geometry")
            write_frames(folder / "restored", restored, fps)
            export(folder / "restored.mp4", restored, fps)
        except (OSError, RuntimeError, ValueError) as error:
            failed = True
            restored = None
            print(error, flush=True)
        result, mask = measure(np.asarray(gt, dtype=np.int16), raw, restored)
        write_frames(folder / "mask", [cv2.cvtColor(m.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
                                       for m in mask], fps)
        records[name] = result
        entries.extend([(f"{title} · 干净参考", gt[frame_index]),
                        (f"{title} · 带雨输入", raw[frame_index]),
                        (f"{title} · S2VD" if restored is not None else f"{title} · 雨区掩码",
                         restored[frame_index] if restored is not None
                         else cv2.cvtColor(mask[frame_index].astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR))])
        print(result, flush=True)
    render(entries, args.output / "comparison.png")
    write_record(args.output / "summary.json", {"sample": row["id"], "seed": seed, "fps": fps,
                                                "frames": len(gt), "frame_index": frame_index,
                                                "tool": tool.tool_name, "variants": records})
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
