"""Compare local derainers on the REDS v2 rain example used in the frame demos."""
from argparse import ArgumentParser
from math import isclose
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont

from export_reds_sample_frames import (
    END, FONT, FRAME, LOCAL_REGISTRY, MANIFEST, ROOT, cv2, pair_rows, psnr,
    read_media, score_frames, write_record, yaml,
)


MODELS = {
    "s2vd_nturain": "S2VD",
    "restormer_derain": "Restormer",
    "rainmamba_lwdds": "RainMamba · LWDDS",
    "rainmamba_vidss": "RainMamba · VIDSS",
    "rainmamba_vrds": "RainMamba · VRDS",
}


def render(entries, path):
    height, width = entries[0][1].shape[:2]
    columns, gap, label_height = 3, 14, 41
    rows = (len(entries) + columns - 1) // columns
    image = Image.new("RGB", (columns * (width + gap) + gap, rows * (height + label_height + gap) + gap),
                      "#161b22")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(FONT, 20, index=2)
    for index, (label, frame) in enumerate(entries):
        row, column = divmod(index, columns)
        x = gap + column * (width + gap)
        y = gap + row * (height + label_height + gap)
        draw.text((x, y + 4), label, font=font, fill="#f0f6fc")
        image.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), (x, y + label_height))
    image.save(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--rainmamba-compat", action="store_true",
                        help="Use video-demo Python 3.10 with the original RainMamba packages")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    definitions = yaml.safe_load((ROOT / "configs/baseline_p0.yaml").read_text())["toolbox"]["models"]
    row, reference = next((row, ref) for row, ref in pair_rows(MANIFEST)
                          if row["source_id"] == "012" and row["severity"] == "medium"
                          and row["operations"] == ["rain"])
    gt, gt_fps = read_media(reference)
    rainy, fps = read_media(MANIFEST.parent / row["video"])
    if (len(gt) != len(rainy) or len(gt) <= END or not isclose(fps, gt_fps)
            or row["timing"]["retained_indices"][:END + 1] != list(range(END + 1))):
        raise ValueError("Rain and reference clips have different timelines")
    gt, rainy = gt[:END + 1], rainy[:END + 1]
    input_mse = score_frames(rainy, gt)
    input_db, frame_input_db = psnr(input_mse), psnr([input_mse[FRAME]])
    entries = [("干净参考", gt[FRAME]), (f"带雨输入 · {frame_input_db:.2f} dB", rainy[FRAME])]
    records = []
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        config = {**definitions[name], "device": args.device}
        if args.rainmamba_compat and name.startswith("rainmamba_"):
            config.update(python="/data1/rrj/conda_envs/video-demo/bin/python",
                          worker_pythonpath="/data1/rrj/conda_envs/rainmamba/lib/python3.10/site-packages")
        tool = LOCAL_REGISTRY[name](config)
        print(f"Running {name}", flush=True)
        start = perf_counter()
        try:
            restored, rate = tool.run(rainy, fps=fps, return_fps=True)
            if (len(restored) != len(gt) or not isclose(rate, fps)
                    or any(out.shape != ref.shape for out, ref in zip(restored, gt, strict=True))):
                raise ValueError("Derainer output differs from the reference geometry")
        except (RuntimeError, ValueError, OSError) as error:
            records.append({"model": name, "status": "failed", "error": str(error)})
            print(str(error), flush=True)
            continue
        mse = score_frames(restored, gt)
        clip_db, frame_db = psnr(mse), psnr([mse[FRAME]])
        records.append({"model": name, "status": "scored", "psnr_db": clip_db,
                        "gain_db": clip_db - input_db, "frame_psnr_db": frame_db,
                        "frame_gain_db": frame_db - frame_input_db, "frame_mse": mse,
                        "seconds": perf_counter() - start})
        if not cv2.imwrite(str(args.output / f"{name}.png"), restored[FRAME]):
            raise OSError(f"Could not write {name}.png")
        entries.append((f"{MODELS[name]} · {frame_db:.2f} dB", restored[FRAME]))
        print(f"{name}: mean {clip_db:.3f} ({clip_db-input_db:+.3f}), frame {frame_db:.3f}", flush=True)
    render(entries, args.output / "comparison.png")
    write_record(args.output / "summary.json",
                 {"sample": row["id"], "frames": len(gt), "frame_index": FRAME, "fps": fps,
                  "input_psnr_db": input_db, "frame_input_psnr_db": frame_input_db, "models": records})
    return int(any(record["status"] == "failed" for record in records))


if __name__ == "__main__":
    raise SystemExit(main())
