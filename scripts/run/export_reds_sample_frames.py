"""Run the eight single-degradation REDS v2 examples and export matched PNGs."""
from argparse import ArgumentParser
from math import isclose
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from check_reds_sr_kernel import antialiased_x4
from demo_reds_restoration_tools import MANIFEST, ROOT, align_input, cv2, pair_rows, psnr, read_media
from demo_reds_restoration_tools import score_frames, write_record, yaml
from baseline.tools.local import LOCAL_REGISTRY


MODELS = {
    "dark": ("暗光", "mirnet"),
    "noise": ("噪声", "vrt_denoise"),
    "blur": ("散焦模糊", "drbnet"),
    "rain": ("雨纹", "s2vd_nturain"),
    "haze": ("雾", "mapnet"),
    "compression": ("H.264 压缩", "avernet"),
    "low resolution": ("低分辨率 ×4", "rvrt_sr_bi_reds"),
    "low frame rate": ("低帧率 6 → 24 fps", "gimmvfi_r_arb"),
}
FRAME = 7
END = 16
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def matched_frames(row, ref, operation, tool):
    gt, gt_fps = read_media(ref)
    raw, fps = read_media(MANIFEST.parent / row["video"])
    indices = row["timing"]["retained_indices"]
    retained = [i for i in indices if i <= END]
    if (len(raw) != len(indices) or retained[0] != 0 or retained[-1] != END
            or not isclose((len(retained) - 1) / fps, END / gt_fps)):
        raise ValueError(f"{row['id']}: inputs are not time-aligned")
    gt, raw = gt[:END + 1], raw[:len(retained)]
    if operation == "low resolution":
        raw = antialiased_x4(gt)
        baseline = align_input("sr", raw, gt)[0]
    elif operation == "low frame rate":
        if FRAME in retained:
            raise ValueError("Show a synthesized frame, between input anchors")
        baseline = align_input("vfi", raw, gt, retained)[0]
    else:
        baseline = raw
    restored, rate = tool.run(raw, fps=fps, return_fps=True)
    if (len(restored) != len(gt) or any(out.shape != clean.shape for out, clean in zip(restored, gt, strict=True))
            or not isclose(rate, gt_fps)):
        raise ValueError(f"{row['id']}: restoration changed the reference geometry")
    predicted = restored[FRAME]
    if operation == "compression":
        predicted = cv2.addWeighted(predicted, .5, baseline[FRAME], .5, 0)
    return gt[FRAME], baseline[FRAME], predicted


def panel(operation, name, tool, frames, before, after):
    input_label = {
        "low resolution": "抗混叠降采样 · 双三次放大显示",
        "low frame rate": "输入缺帧 · 线性插值对照",
    }.get(operation, "退化输入")
    suffix = " · 50% 修正量" if operation == "compression" else ""
    height, width = frames[0].shape[:2]
    margin, gap, header = 16, 12, 76
    canvas = Image.new("RGB", (2 * margin + 3 * width + 2 * gap, header + height + margin), "#161b22")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(FONT, 24, index=2)
    label_font = ImageFont.truetype(FONT, 17, index=2)
    draw.text((margin, 9), f"{name}   /   {tool}{suffix}", font=title_font, fill="#f0f6fc")
    labels = ("干净参考", f"{input_label}   {before:.2f} dB", f"复原输出   {after:.2f} dB  ({after-before:+.2f})")
    for i, (frame, label) in enumerate(zip(frames, labels, strict=True)):
        x = margin + i * (width + gap)
        draw.text((x, 48), label, font=label_font, fill="#ced8e4")
        canvas.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), (x, header))
    return canvas


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--operations", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--cpu-blur", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    definitions = yaml.safe_load((ROOT / "configs/baseline_p0.yaml").read_text())["toolbox"]["models"]
    overrides = yaml.safe_load((ROOT / "configs/reds_v2_tool_repairs.yaml").read_text())
    overrides.update(
        mapnet=dict(overrides["avernet"]),
        vrt_denoise={"sigma": 15},
        gimmvfi_r_arb={"target_fps": 24},
    )
    if args.cpu_blur:
        overrides["drbnet"]["device"] = "cpu"
    pairs = {row["operations"][0]: (row, ref) for row, ref in pair_rows(MANIFEST)
             if row["source_id"] == "012" and row["severity"] == "medium" and len(row["operations"]) == 1}
    args.output.mkdir(parents=True, exist_ok=True)
    records, panels = [], []
    for operation in args.operations:
        row, ref = pairs[operation]
        label, name = MODELS[operation]
        tool = LOCAL_REGISTRY[name]({**definitions[name], **overrides.get(name, {})})
        print(f"Running {operation}: {name}", flush=True)
        try:
            frames = matched_frames(row, ref, operation, tool)
        except (RuntimeError, ValueError, OSError) as error:
            print(str(error), flush=True)
            records.append({"operation": operation, "tool": name, "status": "failed", "error": str(error)})
            continue
        gt, baseline, restored = frames
        before = psnr(score_frames([baseline], [gt]))
        after = psnr(score_frames([restored], [gt]))
        image = panel(operation, label, name, frames, before, after)
        filename = operation.replace(" ", "-") + ".png"
        image.save(args.output / filename)
        panels.append(image)
        records.append({"operation": operation, "tool": name, "status": "scored",
                        "sample": row["id"], "index": FRAME, "image": filename,
                        "input_db": before, "output_db": after, "gain_db": after - before})
        print(f"{operation}: {before:.3f} -> {after:.3f} dB", flush=True)
    write_record(args.output / "summary.json", records)
    if panels:
        overview = Image.new("RGB", (panels[0].width, sum(p.height for p in panels)), "#161b22")
        y = 0
        for image in panels:
            overview.paste(image, (0, y))
            y += image.height
        overview.save(args.output / "overview.png")
    return int(any(r["status"] == "failed" for r in records))


if __name__ == "__main__":
    raise SystemExit(main())
