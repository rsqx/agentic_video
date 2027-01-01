"""Isolated model worker: each external repository owns its module namespace."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from baseline.media import read_media, write_frames
from baseline.tools.local import load_model, infer_frames, resolve_path


def _clean_subprocess_env() -> dict:
    """Build a sanitized env for child subprocesses.

    Two known issues we work around:
    1. `CUDA_HOME` may carry a leading colon (e.g. `:/usr/local/cuda`), which
       breaks torch's cpp_extension when it composes include paths.
    2. `ninja` may not be on PATH when the worker is launched outside an
       activated conda env, so we prepend the python interpreter's bin dir.
    """
    env = os.environ.copy()
    for key in ("CUDA_HOME", "CUDA_PATH"):
        if env.get(key, "").startswith(":"):
            env[key] = env[key].lstrip(":")
    py_bin = Path(sys.executable).resolve().parent
    env["PATH"] = f"{py_bin}{os.pathsep}{env.get('PATH', '')}"
    return env


def _collect_external_outputs(repo: Path, src_glob: str, output_dir: Path, *, frame_counts=None) -> int:
    """Copy files matching `src_glob` (relative to `repo`) into `output_dir` as 000000.png, 000001.png, ..."""
    files = sorted(repo.glob(src_glob))
    if not files:
        raise RuntimeError(f"No outputs found matching {repo / src_glob}")
    if frame_counts is not None:
        expected, original = frame_counts
        if len(files) != expected:
            raise RuntimeError(f"Expected {expected} model output frames, got {len(files)}")
        files = files[:original]
    output_dir.mkdir(parents=True, exist_ok=True)
    for idx, src in enumerate(files):
        shutil.copy2(src, output_dir / f"{idx:06d}.png")
    return len(files)


def _input_fps(path) -> float:
    """Read the fps that LocalTool.write_frames recorded; fall back to 24.0."""
    meta = Path(path) / "metadata.json"
    if not meta.is_file():
        return 24.0
    try:
        return float(json.loads(meta.read_text()).get("fps", 24.0))
    except (ValueError, TypeError):
        return 24.0


def _finalize_outputs(output_dir: Path, fps: float, crop_hw=None) -> None:
    """Crop padded pixels and restore the fps metadata the upstream CLI drops.

    External CLIs write only PNGs.  Without `metadata.json`, `read_media` falls
    back to 24.0 fps, silently retiming every output; and tiled/padded runs
    return the padded extent, so the caller passes the requested output size.
    """
    output_dir = Path(output_dir)
    if crop_hw is not None:
        h, w = crop_hw
        for path in sorted(output_dir.glob("*.png")):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Cannot read {path}")
            if image.shape[:2] != (h, w):
                if image.shape[0] < h or image.shape[1] < w:
                    raise RuntimeError(f"{path} is {image.shape[:2]}, smaller than {crop_hw}")
                cv2.imwrite(str(path), image[:h, :w])
    files = sorted(output_dir.glob("*.png"))
    if not files:
        raise RuntimeError(f"No outputs in {output_dir}")
    first = cv2.imread(str(files[0]), cv2.IMREAD_COLOR)
    (output_dir / "metadata.json").write_text(json.dumps(
        {"fps": float(fps), "frame_count": len(files),
         "shape": list(first.shape)}, indent=2))


def _run_restoration_cli(cmd, repo, cfg, output, env, fps, crop_hw=None, *, frame_counts=None):
    """Upstream CLIs write relative results/model_zoo: isolate both per call."""
    family = "rvrt" if "RVRT" in cfg["task"] else "vrt"
    with TemporaryDirectory(prefix=f"baseline-{family}-cli-") as temporary:
        work = Path(temporary)
        zoo = work / "model_zoo" / family
        zoo.mkdir(parents=True)
        (zoo / f"{cfg['task']}.pth").symlink_to(resolve_path(cfg["checkpoint"]))
        if cfg.get("spynet_checkpoint"):
            (zoo / "spynet_sintel_final-3d2a1287.pth").symlink_to(resolve_path(cfg["spynet_checkpoint"]))
        subprocess.run(cmd, cwd=work, check=True, env=env)
        _collect_external_outputs(work, f"results/{cfg['task']}/sequence/*.png", output,
                                  frame_counts=frame_counts)
        _finalize_outputs(output, fps, crop_hw)


def _wrap_input_in_sequence(args_input: str) -> str:
    """VRT/RVRT datasets expect `<folder_lq>/<sequence>/*.png` structure, but our
    LocalTool writes frames flat. Move the flat .png files into a `sequence/`
    subdir, leaving only the sequence directory and the lossless PNG frames inside
    it (drop metadata.json so the script's unfiltered scandir doesn't read it as
    a frame and crash on cv2.imread).
    """
    input_path = Path(args_input)
    flat_pngs = sorted(input_path.glob("*.png"))
    if not flat_pngs:
        return args_input  # let the script report the empty folder
    # If a subdir containing the frames already exists, leave it alone.
    if any(p.is_dir() and any(p.glob("*.png")) for p in input_path.iterdir()):
        return args_input
    seq_dir = input_path / "sequence"
    seq_dir.mkdir(exist_ok=True)
    for src in flat_pngs:
        shutil.move(str(src), str(seq_dir / src.name))
    # Drop the metadata.json file (VRT/RVRT scandir is unfiltered; reading it as a
    # frame would return None and crash on .astype).
    meta = input_path / "metadata.json"
    if meta.exists():
        meta.unlink()
    return args_input


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--input")
    parser.add_argument("--output")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config)
    if cfg.get("cpu_threads"):
        import torch
        torch.set_num_threads(int(cfg["cpu_threads"]))
    from baseline.tools.video_models import supports_video_api, probe_video_model, run_video_worker
    if supports_video_api(args.name):
        if args.probe:
            print(json.dumps(probe_video_model(args.name, cfg)))
        else:
            run_video_worker(args.name, cfg, args.input, args.output)
        return
    if args.name == "drbnet" and not cfg.get("architecture"):
        if args.probe:
            # DRBNet exposes a command-line application rather than a stable model API.
            raise RuntimeError("DRBNet requires an inference run to validate its external CLI")
        repo = resolve_path(cfg["repo"])
        output = Path(args.output)
        output.mkdir()
        env = _clean_subprocess_env()
        env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.run([sys.executable, str(repo / cfg["script"]), "--eval_data", "CUHK",
                        "--dataroot_cuhk", args.input, "--results_dir", str(output),
                        "--ckpt_path", str(resolve_path(cfg["checkpoint"])), "--net_mode", "single",
                        "--save_images"], cwd=repo, check=True, env=env)
        paths = sorted(output.glob("defocus_deblur/CUHK/single/*/output/*"))
        inputs = sorted(Path(args.input).glob("*.png"))
        if len(paths) != len(inputs):
            raise RuntimeError("DRBNet output count mismatch")
        for i, path in enumerate(paths):
            path.replace(output / f"{i:06d}.png")
        _finalize_outputs(output, _input_fps(args.input))
        return
    if args.name == "realbasicvsr":
        if args.probe:
            raise RuntimeError("RealBasicVSR requires an inference run to validate its mmcv-based CLI")
        repo = resolve_path(cfg["repo"])
        output = Path(args.output)
        output.mkdir(exist_ok=True)
        # `config` is relative to `repo` (post-2026-10-16 unification), so join instead
        # of resolving against ROOT.
        cmd = [sys.executable, str(repo / cfg["script"]),
               str(repo / cfg["config"]),
               str(resolve_path(cfg["checkpoint"])),
               str(args.input),
               str(output),
               "--is_save_as_png", "True"]
        env = _clean_subprocess_env()
        env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.run(cmd, cwd=repo, check=True, env=env)
        return
    if args.name == "realesrgan" and not cfg.get("architecture_module"):
        if args.probe:
            raise RuntimeError("Real-ESRGAN requires an inference run to validate its CLI")
        repo = resolve_path(cfg["repo"])
        output = Path(args.output)
        output.mkdir(exist_ok=True)
        cmd = [sys.executable, str(repo / cfg["script"]),
               "-i", str(args.input),
               "-o", str(output),
               "-n", cfg.get("model_name", "RealESRGAN_x4plus"),
               "-s", str(cfg.get("scale", 4)),
               "--face_enhance" if cfg.get("face_enhance", False) else ""]
        cmd = [c for c in cmd if c]
        env = _clean_subprocess_env()
        env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.run(cmd, cwd=repo, check=True, env=env)
        _finalize_outputs(output, _input_fps(args.input))
        return
    # === B5: VRT variants (video denoise/deblur/sr) ===
    if args.name in ("vrt_denoise", "vrt_deblur", "vrt_sr"):
        if args.probe:
            raise RuntimeError(f"{args.name} requires an inference run to validate its CLI")
        repo = resolve_path(cfg["repo"])
        output = Path(args.output)
        fps = _input_fps(args.input)
        wrapped_input = _wrap_input_in_sequence(args.input)
        tile = cfg.get("tile", [40, 64, 64])
        tile_overlap = cfg.get("tile_overlap", [2, 8, 8])
        cmd = [sys.executable, str(repo / cfg["script"]),
               "--task", cfg["task"],
               "--folder_lq", wrapped_input,
               "--save_result",
               "--num_workers", "0",
               "--tile", str(tile[0]), str(tile[1]), str(tile[2]),
               "--tile_overlap", str(tile_overlap[0]), str(tile_overlap[1]), str(tile_overlap[2])]
        if args.name == "vrt_denoise":
            # Nonblind denoising: 4-channel input (RGB + noise-map) requires --folder_gt.
            cmd += ["--sigma", str(cfg.get("sigma", 0)),
                    "--folder_gt", wrapped_input]
        env = _clean_subprocess_env()
        env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
        _run_restoration_cli(cmd, repo, cfg, output, env, fps)
        return
    # === B6: RVRT variants (JingyunLiang, 6 task variants) ===
    if args.name.startswith("rvrt_"):
        if args.probe:
            raise RuntimeError(f"{args.name} requires an inference run to validate its CLI")
        repo = resolve_path(cfg["repo"])
        output = Path(args.output)
        frames, fps = read_media(args.input)
        scale = int(cfg.get("scale", 1))
        # RVRT's SpyNet floors the frame to ceil(h/32)*32 then averages it down
        # five times, so a frame <=32px collapses the coarsest flow map to 0x0
        # and F.interpolate raises.  Non-SR variants downsample x0.25 before
        # SpyNet and therefore need 132px; SR passes the frame straight through
        # and needs 33px.  Pad (never resize) below the floor, then crop the
        # output back to the requested extent.
        floor = int(cfg.get("min_input_size", 0)) or (40 if scale > 1 else 136)
        with TemporaryDirectory(prefix="baseline-rvrt-input-") as temporary:
            prepared = Path(temporary) / "input"
            padded = [cv2.copyMakeBorder(frame, 0, max(0, floor - frame.shape[0]),
                                         0, max(0, floor - frame.shape[1]),
                                         cv2.BORDER_REPLICATE) for frame in frames]
            pad_odd = cfg.get("pad_odd_frames", False)
            if type(pad_odd) is not bool:
                raise ValueError("RVRT pad_odd_frames must be boolean")
            tile = cfg.get("tile", [40, 64, 64])
            tile_overlap = cfg.get("tile_overlap", [2, 8, 8])
            if pad_odd:
                if tile[0] and (tile[0] % 2 or tile_overlap[0] % 2):
                    raise ValueError("RVRT needs even temporal tile length and overlap with pad_odd_frames")
                if len(padded) % 2:
                    padded.append(padded[-1])
            write_frames(prepared, padded, fps)
            wrapped_input = _wrap_input_in_sequence(str(prepared))
            cmd = [sys.executable, str(repo / cfg["script"]),
                   "--task", cfg["task"],
                   "--folder_lq", wrapped_input,
                   "--save_result",
                   "--num_workers", "0",
                   "--tile", str(tile[0]), str(tile[1]), str(tile[2]),
                   "--tile_overlap", str(tile_overlap[0]), str(tile_overlap[1]), str(tile_overlap[2])]
            if args.name == "rvrt_denoise_davis":
                # The denoise model is nonblind (expects 4-channel RGB+noise-map input);
                # the dataset pipeline only builds the 4-channel tensor when --folder_gt
                # is supplied. We pass the same dir as GT (sigma=0 → no noise added, just
                # a zero noise-map channel appended).
                cmd += ["--sigma", str(cfg.get("sigma", 0)),
                        "--folder_gt", wrapped_input]
            env = _clean_subprocess_env()
            env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
            _run_restoration_cli(cmd, repo, cfg, output, env, fps,
                                 crop_hw=(frames[0].shape[0] * scale, frames[0].shape[1] * scale),
                                 frame_counts=(len(padded), len(frames)) if pad_odd else None)
        return
    model = load_model(args.name, cfg)
    if args.probe:
        import numpy as np
        frame = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        infer_frames(args.name, cfg, model, [frame])
    else:
        frames, fps = read_media(args.input)
        outputs = infer_frames(args.name, cfg, model, frames)
        # Optional B5 temporal consistency post-processing (lightweight, no extra weights).
        tcfg = cfg.get("temporal_smoothing", {})
        if tcfg.get("enabled", False):
            from baseline.tools.temporal import smooth_frames, warp_smooth_frames
            mode = tcfg.get("mode", "gaussian")
            if mode == "flow":
                outputs = warp_smooth_frames(outputs, strength=tcfg.get("strength", 0.5))
            else:
                outputs = smooth_frames(outputs, window=tcfg.get("window", 3),
                                        strength=tcfg.get("strength", 0.3))
        write_frames(args.output, outputs, fps)


if __name__ == "__main__":
    main()
