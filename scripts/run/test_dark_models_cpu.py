"""Evaluate every registered low-light model checkpoint on five REDS clips on CPU."""
import csv
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/run"))
sys.path.insert(0, str(ROOT / "src"))
import test_all_video_restoration_models as benchmark
from baseline.data.degradations import synthesize_video
from baseline.media import write_frames
from baseline.tools.local import LOCAL_REGISTRY
from baseline.video_io import write_video

cv2.setNumThreads(4)
OUT = ROOT / "experiments/dark-models-cpu-v1"
IDS = ("012", "039", "043", "095", "180")
FPS = 24.0
FRAME_COUNT = 25
SEED_BASE = 20261230
DATA = Path("/data0/rrj/datasets/REDS/train_sharp")
CONFIG = yaml.safe_load((ROOT / "configs/baseline_p0.yaml").read_text())["toolbox"]
MODEL_CONFIGS = CONFIG["models"]
CHECKPOINTS = {
    "fastllve": [
        "/data0/rrj/checkpoints/fastllve/indoor.pth",
        "/data0/rrj/checkpoints/fastllve/outdoor.pth",
        "/data0/rrj/checkpoints/fastllve/smid.pth",
    ],
    "rqllie_lolv1": ["/data0/rrj/checkpoints/rqllie/LOLv1.pth"],
    "rqllie_lolv2_real": ["/data0/rrj/checkpoints/rqllie/LOLv2Real.pth"],
    "rqllie_lolv2_syn": ["/data0/rrj/checkpoints/rqllie/LOLv2Synthetic.pth"],
}


def model_key(model, checkpoint):
    return model + "__" + Path(checkpoint).stem


def load_generated_frames(path):
    frames = []
    for index in range(FRAME_COUNT):
        frame = cv2.imread(str(Path(path) / f"{index:06d}.png"))
        if frame is None:
            raise FileNotFoundError(Path(path) / f"{index:06d}.png")
        frames.append(frame)
    return frames


def prepare_inputs():
    for sequence in IDS:
        gt_dir = DATA / sequence
        gt = benchmark.load_frames(gt_dir, FRAME_COUNT)
        seed = SEED_BASE + int(sequence)
        degraded, fps, details = synthesize_video(
            gt, FPS, ["dark"], "medium", seed, recipe="white-v2")
        input_dir = OUT / "inputs" / sequence
        input_dir.mkdir(parents=True, exist_ok=True)
        if not (input_dir / "frames" / "000000.png").is_file():
            write_frames(input_dir / "frames", degraded, fps)
        if not (input_dir / "input.mp4").is_file():
            write_video(input_dir / "input.mp4", degraded, fps)
        if not (OUT / "ground_truth" / sequence / "000000.png").is_file():
            write_frames(OUT / "ground_truth" / sequence, gt, FPS)
        (input_dir / "degradation.json").write_text(json.dumps(
            {"sequence": sequence, "seed": seed, "fps": fps, "frames": len(degraded),
             "recipe": "white-v2", "severity": "medium", "details": details}, indent=2) + "\n")


def evaluate(model, checkpoint, sequence):
    target = OUT / "results" / model_key(model, checkpoint) / sequence
    score_path = target / "scores.json"
    if score_path.is_file():
        cached = json.loads(score_path.read_text())
        if cached.get("status") == "complete":
            return cached
    target.mkdir(parents=True, exist_ok=True)
    gt = benchmark.load_frames(DATA / sequence, FRAME_COUNT)
    degraded = load_generated_frames(OUT / "inputs" / sequence / "frames")
    config = dict(MODEL_CONFIGS[model])
    python_path = ("/data1/rrj/conda_envs/video-demo/bin/python" if model == "fastllve"
                   else "/data1/rrj/conda_envs/agentic_video/bin/python")
    config.update(checkpoint=checkpoint, device="cpu", python=python_path)
    if model.startswith("rqllie_"):
        config["timeout"] = 21600
        config["batch_size"] = 2
        config["cpu_threads"] = 2
        config["channels_last"] = True
    if model == "fastllve":
        config["worker_pythonpath"] = "/data1/rrj/conda_envs/rainmamba/lib/python3.10/site-packages"
    elif model.startswith("rqllie_"):
        patched_repo = OUT / "cpu_patched" / "RQLLIE-main"
        if not patched_repo.is_dir():
            shutil.copytree(ROOT / "external/RQLLIE-main", patched_repo)
            vq_source = patched_repo / "models/arch/vq.py"
            source = vq_source.read_text()
            old = "torch.ones(1, self.z_length, h, w).cuda()"
            if source.count(old) != 1:
                raise ValueError("Unexpected RQLLIE device allocation source")
            vq_source.write_text(source.replace(old, "torch.ones(1, self.z_length, h, w, device=z_t.device)"))
        config["repo"] = str(patched_repo)
    # All architectures use CPU-capable PyTorch models through their project adapters.
    tool = LOCAL_REGISTRY[model](config)
    start = time.monotonic()
    row = {"model": model, "checkpoint": checkpoint, "sequence": sequence,
           "device": "cpu", "status": "error"}
    try:
        outputs, out_fps = tool.run(degraded, fps=FPS, return_fps=True)
        elapsed = time.monotonic() - start
        if len(outputs) != FRAME_COUNT or any(a.shape != b.shape for a, b in zip(outputs, gt, strict=True)):
            raise ValueError(f"unexpected output shape/count {len(outputs)}")
        row.update(status="complete", seconds=elapsed,
                   before=benchmark.frame_metrics(degraded, gt),
                   after=benchmark.frame_metrics(outputs, gt), output_fps=out_fps)
        write_frames(target / "restored_frames", outputs, out_fps)
        write_video(target / "restored.mp4", outputs, out_fps)
        with av.open(str(target / "comparison.mp4"), "w") as output_container:
            stream = output_container.add_stream("libx264", rate=12)
            height, width = gt[0].shape[:2]
            stream.width, stream.height = width * 2, height
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "16", "preset": "veryfast", "threads": "4"}
            for before, after in zip(degraded, outputs, strict=True):
                canvas = np.hstack((before, after))
                cv2.putText(canvas, "Input", (20, 38), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(canvas, model + " restored", (width + 20, 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
                for packet in stream.encode(av.VideoFrame.from_ndarray(canvas, format="bgr24")):
                    output_container.mux(packet)
            for packet in stream.encode():
                output_container.mux(packet)
    except Exception as exc:
        row["error"] = repr(exc)
        row["seconds"] = time.monotonic() - start
    score_path.write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


def main():
    global av
    import av
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "protocol.json").write_text(json.dumps({
        "models_and_checkpoints": CHECKPOINTS, "sequences": IDS, "frames": FRAME_COUNT,
        "fps": FPS, "device": "cpu", "degradation": "dark", "recipe": "white-v2",
        "severity": "medium", "seed_base": SEED_BASE,
        "cpu_compatibility": {
            "fastllve": "uses existing CPU-capable IALUT extension through rainmamba site-packages",
            "rqllie": "temporary copied source replaces hard-coded CUDA tensor allocation with input device",
        },
    }, indent=2) + "\n")
    prepare_inputs()
    fastllve_jobs = [("fastllve", checkpoint, sequence)
                     for checkpoint in CHECKPOINTS["fastllve"] for sequence in IDS]
    with ThreadPoolExecutor(max_workers=1) as pool:
        for result in pool.map(lambda job: evaluate(*job), fastllve_jobs):
            print("RESULT " + json.dumps(result, ensure_ascii=False), flush=True)
    rqllie_jobs = [(model, checkpoint, sequence)
                   for model, checkpoints in CHECKPOINTS.items() if model.startswith("rqllie_")
                   for checkpoint in checkpoints for sequence in IDS]
    with ThreadPoolExecutor(max_workers=15) as pool:
        futures = [pool.submit(evaluate, *job) for job in rqllie_jobs]
        for future in as_completed(futures):
            result = future.result()
            print("RESULT " + json.dumps(result, ensure_ascii=False), flush=True)
    for model, checkpoints in CHECKPOINTS.items():
        for checkpoint in checkpoints:
            completed = []
            for sequence in IDS:
                path = OUT / "results" / model_key(model, checkpoint) / sequence / "scores.json"
                if path.is_file():
                    result = json.loads(path.read_text())
                    if result["status"] == "complete":
                        completed.append(result)
            if completed:
                summary = {
                    "model": model, "checkpoint": checkpoint,
                    "mean_before_psnr": float(np.mean([r["before"]["psnr"] for r in completed])),
                    "mean_before_ssim": float(np.mean([r["before"]["ssim"] for r in completed])),
                    "mean_after_psnr": float(np.mean([r["after"]["psnr"] for r in completed])),
                    "mean_after_ssim": float(np.mean([r["after"]["ssim"] for r in completed])),
                    "mean_seconds": float(np.mean([r["seconds"] for r in completed])),
                    "completed_sequences": [r["sequence"] for r in completed],
                }
                print("WEIGHT_SUMMARY " + json.dumps(summary), flush=True)
    all_rows = []
    for f in sorted((OUT / "results").glob("*/*/scores.json")):
        r = json.loads(f.read_text())
        all_rows.append({
            "model": r["model"], "checkpoint": r["checkpoint"], "sequence": r["sequence"],
            "status": r["status"], "seconds": r["seconds"],
            "before_psnr": r.get("before", {}).get("psnr"),
            "before_ssim": r.get("before", {}).get("ssim"),
            "after_psnr": r.get("after", {}).get("psnr"),
            "after_ssim": r.get("after", {}).get("ssim"), "error": r.get("error", ""),
        })
    with (OUT / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"FINISHED {len(all_rows)} rows at {OUT}", flush=True)


if __name__ == "__main__":
    main()
