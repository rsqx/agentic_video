"""Build FastLLVE's official IALUT wheel in a private copy of the source."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cuda-home", type=Path, required=True)
    p.add_argument("--wheel-dir", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    import torch
    if args.jobs < 1:
        p.error("--jobs must be positive")
    cuda = args.cuda_home.resolve()
    version = subprocess.check_output([str(cuda / "bin/nvcc"), "--version"], text=True)
    if not torch.version.cuda or f"release {torch.version.cuda}," not in version:
        p.error("CUDA toolkit must match this interpreter's torch CUDA version")
    wheels = args.wheel_dir.resolve()
    wheels.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(CUDA_HOME=str(cuda), CUDA_PATH=str(cuda), MAX_JOBS=str(args.jobs),
               TORCH_CUDA_ARCH_LIST="8.9", PYTHONDONTWRITEBYTECODE="1")
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), str(cuda / "bin"), env.get("PATH", "")])
    nvidia = Path(sys.prefix) / "lib/python3.10/site-packages/nvidia"
    includes = sorted(nvidia.glob("*/include"))
    libs = [cuda / "lib", cuda / "lib64", *sorted(nvidia.glob("*/lib"))]
    env["NVCC_PREPEND_FLAGS"] = " ".join(f"-I{path}" for path in includes)
    env["CPATH"] = os.pathsep.join([*map(str, includes), env.get("CPATH", "")])
    for key in ("LD_LIBRARY_PATH", "LIBRARY_PATH"):
        env[key] = os.pathsep.join([*map(str, libs), env.get(key, "")])
    source = Path(__file__).resolve().parents[2] / "external/FastLLVE/models/IALUT/IALUT_transform"
    with TemporaryDirectory(prefix="fastllve-build-") as temporary:
        copied = Path(temporary) / "IALUT_transform"
        shutil.copytree(source, copied, ignore=shutil.ignore_patterns("build", "dist", "*.egg-info", "__pycache__"))
        subprocess.run([sys.executable, "-B", "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                        "--wheel-dir", str(wheels), str(copied)], env=env, check=True)
    built = list(wheels.glob("[iI][aA][lL][uU][tT]-*.whl"))
    if len(built) != 1:
        raise RuntimeError(f"Expected exactly one IALUT wheel: {built}")
    subprocess.run([sys.executable, "-B", "-m", "pip", "install", "--no-deps", str(built[0])], env=env, check=True)


if __name__ == "__main__":
    main()
