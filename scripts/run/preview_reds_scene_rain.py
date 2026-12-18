"""Compare white and scene-lit rain on the same REDS v2 particle tracks."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from preview_reds_rain import MANIFEST, cv2, export, layered_alpha, pair_rows, read_media
from preview_reds_rain import render, write_frames, write_record


def to_linear(frames):
    srgb = np.asarray(frames, dtype=np.float32) / 255
    return np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)


def composite(background, opacity, light):
    mixed = background + opacity[..., None] * (light - background)
    srgb = np.where(mixed <= .0031308, 12.92 * mixed, 1.055 * mixed ** (1 / 2.4) - .055)
    return np.rint(np.clip(srgb, 0, 1) * 255).astype(np.uint8)


def fit_strength(background, opacity, light, clean, target, max_scale):
    # Fit one scale per clip to avoid changing opacity from frame to frame.
    active = opacity > 0
    low, high = 0., max_scale
    for _ in range(16):
        scale = (low + high) / 2
        rendered = composite(background, opacity * scale, light)
        mae = np.abs(rendered.astype(np.int16) - clean).mean()
        if mae < target:
            low = scale
        else:
            high = scale
    return (low + high) / 2


def preview(row, reference, output):
    frames, fps = read_media(reference)
    frames = np.asarray(frames[:17])
    background = to_linear(frames)
    opacity = np.stack(list(layered_alpha(frames.shape[1:3], row["seed"], len(frames))))
    opacity[opacity < 1e-5] = 0
    mask = opacity > 0
    # Broad neighborhoods estimate the light seen by a rain streak. A shared
    # scene color reduces the influence of foreground texture on that estimate.
    surroundings = np.stack([cv2.GaussianBlur(frame, (0, 0), 24) for frame in background])
    scene_color = surroundings.mean(axis=(0, 1, 2))
    light = .75 * surroundings + .25 * scene_color
    clean = frames[mask].astype(np.int16)
    rain_alpha = opacity[mask]
    max_scene_scale = .90 / float(rain_alpha.max())
    white_default = composite(background[mask], rain_alpha, 1.)
    scene_max = composite(background[mask], rain_alpha * max_scene_scale, light[mask])
    white_mae = float(np.abs(white_default.astype(np.int16) - clean).mean())
    target_mae = min(white_mae, .98 * float(np.abs(scene_max.astype(np.int16) - clean).mean()))
    output.mkdir(parents=True, exist_ok=False)
    write_frames(output / "reference", list(frames), fps)
    write_frames(output / "mask", [cv2.cvtColor(frame.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
                                   for frame in mask], fps)
    frame_index = 7
    entries = [("干净参考", frames[frame_index])]
    results = {}
    for name, title, lighting, limit in (
        ("white", "白色雨丝", 1., 1.),
        ("scene", "场景光照雨丝", light, max_scene_scale),
    ):
        samples = lighting[mask] if isinstance(lighting, np.ndarray) else lighting
        scale = fit_strength(background[mask], rain_alpha, samples, clean, target_mae, limit)
        rainy = composite(background, opacity * scale, lighting)
        if not np.array_equal(rainy[~mask], frames[~mask]):
            raise ValueError("Synthesis modified pixels outside the rain mask")
        delta = rainy[mask].astype(np.int16) - clean
        luminance_delta = delta @ np.array([.0722, .7152, .2126])
        results[name] = {
            "opacity_scale": scale,
            "rain_mae": float(np.abs(delta).mean()),
            "brighter_pct": 100 * float((luminance_delta >= 1).mean()),
            "darker_pct": 100 * float((luminance_delta <= -1).mean()),
        }
        folder = output / name
        write_frames(folder / "input", list(rainy), fps)
        export(folder / "input.mp4", rainy, fps)
        entries.append((title, rainy[frame_index]))
    if abs(results["white"]["rain_mae"] - results["scene"]["rain_mae"]) > .5:
        raise ValueError("Rain intensity calibration failed")
    render(entries, output / "comparison.png")
    write_record(output / "summary.json", {
        "sample": row["id"], "seed": row["seed"], "frames": len(frames), "fps": fps,
        "frame_index": frame_index, "shared_mask_coverage_pct": 100 * float(mask.mean()),
        "original_white_rain_mae": white_mae, "target_rain_mae": target_mae, "variants": results,
    })
    print(row["source_id"], results, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", default=["039", "095", "107"])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    pairs = {row["source_id"]: (row, ref) for row, ref in pair_rows(MANIFEST)
             if row["operations"] == ["rain"] and row["severity"] == "medium"}
    for source in args.sources:
        preview(*pairs[source], args.output / source)


if __name__ == "__main__":
    main()
