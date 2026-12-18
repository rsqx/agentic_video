"""Build RainMamba's exact CUDA extensions without modifying shared source repos."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda-home", required=True, type=Path)
    parser.add_argument("--wheel-dir", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--mmcv-source", type=Path, help="Optional preserved local MMCV 1.7.2 source/build tree")
    args = parser.parse_args()
    import torch
    if sys.version_info[:2] != (3, 10) or torch.__version__.split("+")[0] != "2.1.1":
        parser.error("Run with RainMamba Python 3.10 / torch 2.1.1")
    nvcc = args.cuda_home.resolve() / "bin/nvcc"
    version = subprocess.check_output([str(nvcc), "--version"], text=True)
    if "release 12.1," not in version or torch.version.cuda != "12.1":
        parser.error("CUDA toolkit and torch must both be 12.1")
    wheels = args.wheel_dir.resolve()
    wheels.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(CUDA_HOME=str(args.cuda_home.resolve()), CUDA_PATH=str(args.cuda_home.resolve()),
               MAX_JOBS=str(args.jobs), MMCV_WITH_OPS="1", TORCH_CUDA_ARCH_LIST="8.9",
               CAUSAL_CONV1D_FORCE_BUILD="TRUE", MAMBA_FORCE_BUILD="TRUE",
               CAUSAL_CONV1D_LOCAL_VERSION="rainmamba", MAMBA_LOCAL_VERSION="rainmamba",
               PYTHONDONTWRITEBYTECODE="1")
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), str(nvcc.parent), env.get("PATH", "")])
    nvidia = Path(sys.prefix) / "lib/python3.10/site-packages/nvidia"
    includes = sorted(nvidia.glob("*/include"))
    libs = [args.cuda_home / "lib", args.cuda_home / "lib64", *sorted(nvidia.glob("*/lib"))]
    env["NVCC_PREPEND_FLAGS"] = " ".join(f"-I{p}" for p in includes)
    env["CPATH"] = os.pathsep.join([*map(str, includes), env.get("CPATH", "")])
    for key in ("LD_LIBRARY_PATH", "LIBRARY_PATH"):
        env[key] = os.pathsep.join([*map(str, libs), env.get(key, "")])

    def run(*arguments):
        subprocess.run([sys.executable, "-B", "-m", "pip", *arguments], env=env, check=True)

    # Build wheel first: avoids the legacy setup.py install fallback.
    mmcv_source = str(args.mmcv_source.resolve()) if args.mmcv_source else "mmcv-full==1.7.2"
    run("wheel", "--no-deps", "--no-build-isolation", "--wheel-dir", str(wheels), mmcv_source)
    run("install", "--no-deps", str(next(wheels.glob("mmcv_full-1.7.2-*.whl"))))
    run("install", "-r", str(ROOT / "requirements/rainmamba.txt"))
    with tempfile.TemporaryDirectory(prefix="rainmamba-build-") as temporary:
        for folder, package in (("causal-conv1d", "causal_conv1d"), ("mamba", "mamba_ssm")):
            source = ROOT / "external/RainMamba-main" / folder
            copied = Path(temporary) / folder
            shutil.copytree(source, copied, ignore=shutil.ignore_patterns("build", "dist", "*.egg-info", "__pycache__"))
            run("wheel", "--no-deps", "--no-build-isolation", "--wheel-dir", str(wheels), str(copied))
            built = list(wheels.glob(f"{package}-*+rainmamba-*.whl"))
            if len(built) != 1:
                raise RuntimeError(f"Expected one custom {package} wheel, got {built}")
            run("install", "--no-deps", "--force-reinstall", str(built[0]))


if __name__ == "__main__":
    main()
