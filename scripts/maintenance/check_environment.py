"""Check one runtime profile without downloading models or changing packages."""
import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[2]
PROFILES = {
    "main": ("requirements.txt", "3.11", False, ["numpy", "cv2", "av", "torch", "torchvision", "transformers", "peft", "pyiqa"]),
    "finevq": ("requirements-finevq.txt", "3.11", True, ["numpy", "cv2", "decord", "torch", "transformers", "peft"]),
    "video-legacy": ("requirements/video-legacy.txt", "3.10", True, ["numpy", "cv2", "torch", "torchvision", "mmcv.ops", "cupy"]),
    "gimmvfi": ("requirements/gimmvfi.txt", "3.11", True, ["numpy", "cv2", "torch", "timm", "cupy", "easydict"]),
    "rainmamba": ("requirements/rainmamba.txt", "3.10", True, ["numpy", "torch", "mmcv.ops", "causal_conv1d", "mamba_ssm"]),
}


def read_requirements(path, parents=()):
    """Resolve nested -r includes relative to their declaring file."""
    path = Path(path).resolve()
    if path in parents:
        raise ValueError(f"Cyclic requirement include: {path}")
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("-r "):
            yield from read_requirements(path.parent / line[3:].strip(), (*parents, path))
        else:
            requirement = Requirement(line)
            if requirement.marker is None or requirement.marker.evaluate():
                yield requirement


def check_versions(requirements, installed):
    errors = []
    for requirement in requirements:
        version = installed.get(canonicalize_name(requirement.name))
        if version is None:
            errors.append(f"Missing {requirement}")
        elif not requirement.specifier.contains(version, prereleases=True):
            errors.append(f"{requirement.name}=={version} does not satisfy {requirement.specifier}")
    return errors


def isolated_environment(prefix):
    cfg = Path(prefix) / "pyvenv.cfg"
    if not cfg.exists():
        return True  # A standalone Conda environment has no parent site-packages.
    values = {key.strip().lower(): value.strip().lower()
              for line in cfg.read_text().splitlines() if "=" in line
              for key, value in [line.split("=", 1)]}
    return values.get("include-system-site-packages", "false") != "true"


def run_check(code):
    try:
        result = subprocess.run([sys.executable, "-B", "-c", code],
                                capture_output=True, text=True, timeout=120)
        return {"ok": result.returncode == 0,
                "detail": (result.stdout + result.stderr).strip()[-6000:]}
    except subprocess.TimeoutExpired:
        return {"ok": False, "detail": "Import check exceeded 120 seconds"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="main")
    parser.add_argument("--imports", action="store_true", help="Also test runtime imports (no model downloads)")
    parser.add_argument("--cuda", action="store_true", help="Also allocate a CUDA tensor; requires a visible GPU")
    parser.add_argument("--cuda-home", type=Path, help="Worker-specific CUDA toolkit; also exposes pip CUDA runtime libraries")
    parser.add_argument("--snapshot", type=Path, help="Write actual package inventory and check results, not a lockfile")
    args = parser.parse_args(argv)
    if args.cuda_home:
        cuda_home = args.cuda_home.resolve()
        os.environ["CUDA_HOME"] = os.environ["CUDA_PATH"] = str(cuda_home)
        runtime_libs = sorted(Path(sys.prefix).glob("lib/python*/site-packages/nvidia/*/lib"))
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
            [str(cuda_home / "lib64"), str(cuda_home / "lib"), *map(str, runtime_libs), os.environ.get("LD_LIBRARY_PATH", "")])
    filename, python_version, require_isolation, imports = PROFILES[args.profile]
    installed = {canonicalize_name(d.metadata["Name"]): d.version for d in metadata.distributions()}
    requirements = list(read_requirements(ROOT / filename))
    if args.profile == "rainmamba":
        requirements.extend(read_requirements(ROOT / "requirements/rainmamba-extensions.txt"))
    errors = check_versions(requirements, installed)
    if platform.python_version_tuple()[:2] != tuple(python_version.split(".")):
        errors.append(f"Profile requires Python {python_version}; got {platform.python_version()}")
    if require_isolation and not isolated_environment(sys.prefix):
        errors.append("Worker inherits parent site-packages; recreate without --system-site-packages")
    if "clip" in installed:
        errors.append("Unrelated PyPI clip package is installed; use openai-clip")
    pip = subprocess.run([sys.executable, "-B", "-m", "pip", "check"], capture_output=True, text=True)
    if pip.returncode:
        errors.append("pip check failed")
    checks = {}
    if args.imports:
        for module in imports:
            checks[module] = run_check(f"import importlib; importlib.import_module({module!r})")
        if args.profile == "finevq":
            checks["pytorchvideo"] = run_check(
                f"import sys; sys.path.insert(0, {str(ROOT / 'src/baseline/agents')!r}); "
                "from finevq_runtime import install_torchvision_compat; install_torchvision_compat(); "
                "import pytorchvideo.transforms")
        if args.profile == "rainmamba":
            checks["bimamba"] = run_check(
                "import inspect; from mamba_ssm import Mamba; "
                "assert 'bimamba_type' in inspect.signature(Mamba).parameters, 'Generic Mamba installed; build bundled Bi-Mamba'")
    if args.cuda:
        checks["cuda"] = run_check("import torch; x=torch.ones(1, device='cuda'); "
                                   "print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), x.item())")
        if args.profile == "gimmvfi":
            checks["cupy_cuda"] = run_check(
                f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r}); "
                "from baseline.tools.video_models import install_cupy_compat; install_cupy_compat(); "
                "import cupy; print(cupy.ones(1).sum().item()); "
                "kernel=cupy.cuda.compile_with_cache('extern \"C\" __global__ void add(float* x) { x[0]+=1; }').get_function('add'); "
                "x=cupy.ones(1, dtype=cupy.float32); kernel((1,), (1,), (x,)); assert x.item()==2")
        if args.profile == "rainmamba":
            checks["bimamba_cuda"] = run_check(
                "import torch; from mamba_ssm import Mamba; "
                "model=Mamba(d_model=32, d_state=16, d_conv=4, expand=2, bimamba_type='v2').cuda().eval(); "
                "x=torch.randn(1, 64, 32, device='cuda'); "
                "y=model(x); torch.cuda.synchronize(); "
                "assert y.shape==x.shape and torch.isfinite(y).all(); print(tuple(y.shape))")
    errors.extend(f"Runtime check failed: {name}" for name, check in checks.items() if not check["ok"])
    cv_providers = [name for name in ("opencv-python", "opencv-python-headless", "opencv-contrib-python") if name in installed]
    warnings = ([f"Multiple cv2 providers: {cv_providers}; upstream facexlib/pyiqa require different distributions"]
                if len(cv_providers) > 1 else [])
    report = dict(profile=args.profile, executable=sys.executable, python=platform.python_version(),
                  isolated=isolated_environment(sys.prefix), cuda_home=str(args.cuda_home) if args.cuda_home else None,
                  errors=errors, warnings=warnings,
                  pip_check=(pip.stdout + pip.stderr).strip(), checks=checks,
                  declared_versions={r.name: installed.get(canonicalize_name(r.name)) for r in requirements})
    if args.snapshot:
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        args.snapshot.write_text(json.dumps({**report, "packages": dict(sorted(installed.items()))}, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
