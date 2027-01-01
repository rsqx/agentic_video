"""Explicit local model wrappers with lossless subprocess transport and no downloads."""
import importlib.util
import importlib
from contextlib import contextmanager
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from tempfile import TemporaryDirectory
import time
import cv2
import numpy as np
from baseline.video_io import validate_frames
from baseline.media import write_frames, read_media

ROOT = Path(__file__).resolve().parents[3]

# A tool worker owns a CUDA context for its whole lifetime. The kernel reclaims
# that context asynchronously after exit, so starting the next worker the moment
# `communicate()` returns can fail with OOM even though the previous process is
# already a zombie. These bounds make the handover explicit instead of racing.
WORKER_EXIT_TIMEOUT = 30.0
GPU_RELEASE_TIMEOUT = 60.0
GPU_RELEASE_POLL = 0.5


def _worker_env(cfg):
    """Keep the parent allocator settings out of incompatible legacy torch workers."""
    env = os.environ.copy()
    if cfg.get("worker_pythonpath"):
        env["PYTHONPATH"] = str(resolve_path(cfg["worker_pythonpath"]))
    paths = [cfg.get("python", ""), cfg.get("worker_pythonpath", "")]
    if any("video-legacy" in Path(str(p)).parts for p in paths):
        for name in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
            env.pop(name, None)
    return env


def resolve_path(value):
    path = Path(os.path.expandvars(str(value))).expanduser()
    return path if path.is_absolute() else ROOT / path


def process_group_members(pgid):
    """PIDs still alive in one process group, read from /proc.

    Only the group we created ourselves is ever inspected; this is a read, never
    a scan for GPU tenants, so it can never touch another user's work.
    """
    members = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        # `comm` may contain spaces and parentheses, so parse after the last ')'.
        try:
            fields = stat[stat.rindex(")") + 2:].split()
            group = int(fields[2])
        except (ValueError, IndexError):
            continue
        if group == pgid:
            members.append(int(entry.name))
    return sorted(members)


def reap_process_group(pgid, *, timeout=WORKER_EXIT_TIMEOUT, now=time.monotonic,
                       sleep=time.sleep, members=process_group_members):
    """Wait for our own process group to empty, signalling leftovers once.

    External CLIs may fork their own CUDA workers. `communicate()` only waits for
    the direct child, so a grandchild can outlive it holding video memory. We
    signal the group at most once (SIGTERM) and then wait, because killing in a
    loop would mask the underlying leak instead of reporting it.
    """
    deadline = now() + timeout
    signalled = False
    while True:
        alive = members(pgid)
        if not alive:
            return []
        remaining = deadline - now()
        if remaining <= 0:
            return alive
        if not signalled:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except PermissionError:
                # Someone else owns this group; we never force the issue.
                return alive
            except ProcessLookupError:
                # The group emptied between the /proc scan and the signal. Fall
                # through and let the next scan confirm it instead of assuming.
                pass
            signalled = True
        sleep(min(GPU_RELEASE_POLL, remaining))


def compute_app_pids(text):
    """Extract PIDs from `nvidia-smi --query-compute-apps=gpu_uuid,pid,...`.

    Only the pid column counts. Treating every numeric field as a candidate would
    pull the memory column in too, and then a worker that is fully gone would look
    like it still holds memory -- the exact false alarm this check must not raise.
    """
    pids = set()
    for line in text.splitlines():
        line = line.strip()
        if not line or "No running processes" in line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2 or not parts[1].isdigit():
            continue
        pids.add(int(parts[1]))
    return pids


def wait_for_gpu_release(pid, *, query=None, timeout=GPU_RELEASE_TIMEOUT,
                         poll=GPU_RELEASE_POLL, now=time.monotonic, sleep=time.sleep):
    """Block until no process is left that could still own the worker's context.

    `query` returns the set of PIDs the driver still lists as compute apps. It
    defaults to nvidia-smi; if that is unavailable we degrade to the /proc check
    above rather than pretending the release was confirmed.
    """
    if query is None:
        def query():
            try:
                proc = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=60)
            except (OSError, subprocess.SubprocessError):
                return None
            if proc.returncode != 0:
                return None
            return compute_app_pids(proc.stdout)

    deadline = now() + timeout
    while True:
        listed = query()
        if listed is None:
            # Driver inventory unavailable: fall back to process liveness, which
            # is weaker but never claims a confirmation we did not observe.
            return {"confirmed": False, "reason": "nvidia-smi unavailable", "pids": []}
        outstanding = sorted(listed & {pid})
        if not outstanding:
            return {"confirmed": True, "reason": "released", "pids": []}
        remaining = deadline - now()
        if remaining <= 0:
            return {"confirmed": False, "reason": "timeout", "pids": outstanding}
        sleep(min(poll, remaining))


def _finish_worker(pgid, tool_name):
    """Reap our worker's process group, then confirm its GPU memory is gone.

    Returns a record that callers can attach to a trial. A `False` confirmation
    means we waited and the driver still lists the process; it is reported, not
    raised, because losing one trial to a stale listing is cheaper than turning
    a slow release into a hard failure of the whole case.
    """
    leftover = reap_process_group(pgid)
    release = wait_for_gpu_release(pgid)
    return {"tool": tool_name, "pgid": pgid,
            "process_group_leftovers": leftover,
            "gpu_release_confirmed": release["confirmed"],
            "gpu_release_reason": release["reason"],
            "gpu_release_pids": release["pids"]}


class LocalTool:
    def __init__(self, name, cfg):
        self.tool_name = name
        self.cfg = cfg
        # Populated by the last _subprocess call so the orchestrator can record
        # worker cleanup evidence next to the trial that produced it.
        self.last_cleanup = None

    def availability(self):
        if self.tool_name == "constant_shift":
            return {"tool": self.tool_name, "status": "available", "reason": "CPU; no weights"}
        missing = []
        for field in ("repo", "checkpoint", "python"):
            value = self.cfg.get(field)
            if not value or not resolve_path(value).exists():
                missing.append(f"{field}: {value or 'unset'}")
        repo = resolve_path(self.cfg.get("repo", "."))
        source = self.cfg.get("architecture", self.cfg.get("script", ""))
        if not source or not (repo / source).is_file():
            missing.append(f"source: {repo / source}")
        for field in ("config", "raft_weights"):
            if self.cfg.get(field):
                path = (repo / self.cfg[field]) if field == "config" else resolve_path(self.cfg[field])
                if not path.is_file():
                    missing.append(f"{field}: {path}")
        return {"tool": self.tool_name, "status": "unavailable" if missing else "ready_unverified",
                "reason": "; ".join(missing) if missing else "Assets found; use --probe to verify model loading"}

    def probe(self):
        # Clear first: a probe that never reaches _subprocess must not inherit the
        # previous call's teardown confirmation.
        self.last_cleanup = None
        report = self.availability()
        if report["status"] != "ready_unverified":
            return report
        try:
            self._subprocess(probe=True)
            reason = "Local weights + forward + output count/resolution verified"
            return {"tool": self.tool_name, "status": "available", "reason": reason}
        except Exception as error:
            return {"tool": self.tool_name, "status": "unavailable", "reason": str(error)}

    def _subprocess(self, input_dir=None, output_dir=None, probe=False):
        cmd = [str(resolve_path(self.cfg["python"])), str(Path(__file__).with_name("worker.py")),
               "--name", self.tool_name, "--config", json.dumps(self.cfg)]
        if probe:
            cmd.append("--probe")
        else:
            cmd += ["--input", str(input_dir), "--output", str(output_dir)]
        env = _worker_env(self.cfg)
        if self.cfg.get("cuda_home"):
            cuda_home = resolve_path(self.cfg["cuda_home"])
            env["CUDA_HOME"] = env["CUDA_PATH"] = str(cuda_home)
            env["PATH"] = str(cuda_home / "bin") + os.pathsep + env.get("PATH", "")
            runtime_libs = sorted(resolve_path(self.cfg["python"]).parent.parent.glob("lib/python*/site-packages/nvidia/*/lib"))
            env["LD_LIBRARY_PATH"] = os.pathsep.join(
                [str(cuda_home / "lib64"), str(cuda_home / "lib"),
                 *map(str, runtime_libs), env.get("LD_LIBRARY_PATH", "")])
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, start_new_session=True, env=env)
        # The group id equals the child pid because start_new_session=True made it
        # the session and group leader. Everything the worker forks stays inside
        # it, so this identity is what lets us clean up without touching anyone else.
        pgid = proc.pid
        try:
            stdout, stderr = proc.communicate(timeout=self.cfg.get("timeout", 600))
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            # External CLIs may spawn their own children/CUDA workers.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            self.last_cleanup = _finish_worker(pgid, self.tool_name)
            raise
        self.last_cleanup = _finish_worker(pgid, self.tool_name)
        if proc.returncode:
            # The worker handles local files only; no API secrets are sent to it.
            raise RuntimeError(f"{self.tool_name} inference failed: {stderr[-2000:]}")

    def expected_frame_count(self, input_count, *, fps=None):
        if self.tool_name.startswith("gimmvfi_"):
            from .video_models import interpolation_factor
            if input_count < 2:
                raise ValueError("GIMM interpolation requires at least two frames")
            return (input_count - 1) * interpolation_factor(self.cfg, fps) + 1
        return input_count

    def run(self, frames, *, fps=24.0, return_fps=False):
        # Each execution carries only its own teardown evidence. Without this a
        # run that fails before spawning (bad input, missing assets) would report
        # the previous worker's GPU release as if it belonged to this one.
        self.last_cleanup = None
        validate_frames(frames)
        expected_count = self.expected_frame_count(len(frames), fps=fps)
        if self.tool_name == "constant_shift":
            results = []
            for frame in frames:
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                hsv[:, :, 2] = np.clip(hsv[:, :, 2].astype(np.int16) + self.cfg.get("shift", 40), 0, 255)
                results.append(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
            return (results, float(fps)) if return_fps else results
        report = self.availability()
        if report["status"] == "unavailable":
            raise FileNotFoundError(report["reason"])
        with TemporaryDirectory(prefix="baseline-local-") as temp:
            input_dir, output_dir = Path(temp) / "input", Path(temp) / "output"
            write_frames(input_dir, frames, fps)
            self._subprocess(input_dir, output_dir)
            output, output_fps = read_media(output_dir)
        validate_frames(output, expected_count=expected_count)
        return (output, output_fps) if return_fps else output


@contextmanager
def architecture_import_context(repo, cfg):
    """Import inference code without executing unrelated training registries."""
    old_path = list(sys.path)
    namespaces = cfg.get("architecture_namespaces", [])
    roots = {name.split(".")[0] for name in namespaces}
    saved = {key: value for key, value in sys.modules.items()
             if key.split(".")[0] in roots}
    try:
        if cfg.get("architecture_from_environment", False):
            sys.path[:] = [p for p in sys.path if Path(p).resolve() != repo.resolve()]
        else:
            sys.path.insert(0, str(repo))
        for key in saved:
            del sys.modules[key]
        for name in namespaces:
            directory = repo.joinpath(*name.split("."))
            if not directory.is_dir():
                raise ValueError(f"Missing inference package: {directory}")
            module = ModuleType(name)
            module.__path__ = [str(directory)]
            module.__package__ = name
            sys.modules[name] = module
        yield
    finally:
        sys.path[:] = old_path
        for key in list(sys.modules):
            if key.split(".")[0] in roots:
                del sys.modules[key]
        sys.modules.update(saved)


def load_model(name, cfg):
    import torch
    repo = resolve_path(cfg["repo"])
    if cfg.get("architecture_module"):
        with architecture_import_context(repo, cfg):
            module = importlib.import_module(cfg["architecture_module"])
    else:
        sys.path.insert(0, str(repo))
        if name == "griddehaze" and not (repo / "residual_dense_block.py").is_file():
            from .vendor import griddehaze_residual_dense_block
            sys.modules["residual_dense_block"] = griddehaze_residual_dense_block
        source = repo / cfg["architecture"]
        kwargs = {"submodule_search_locations": [str(source.parent)]} if source.name == "__init__.py" else {}
        spec = importlib.util.spec_from_file_location("baseline_external_arch", source, **kwargs)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    model = getattr(module, cfg["class_name"])(**cfg.get("model_kwargs", {}))
    if name.startswith("rqllie_"):
        # Official stage-3 inference (stage=2 in source) requires registering
        # the learned query codebook before loading the complete state_dict.
        model.set_query_codebook()
    state = torch.load(resolve_path(cfg["checkpoint"]), map_location="cpu", weights_only=True)
    key = cfg.get("state_key")
    if key:
        state = state[key]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    if cfg.get("state_prefix"):
        prefix = cfg["state_prefix"]
        state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        if not state:
            raise ValueError(f"Checkpoint has no {prefix} weights")
    model.load_state_dict(state, strict=True)
    model = model.to(cfg.get("device", "cuda")).eval()
    if cfg.get("channels_last"):
        model = model.to(memory_format=torch.channels_last)
    return model


def infer_frames(name, cfg, model, frames):
    import torch
    import torch.nn.functional as F
    from baseline.iqa import image_tensor
    output = []
    multiple = cfg.get("pad_multiple", 8)
    scale = cfg.get("scale", 1)
    batch_size = int(cfg.get("batch_size", 1))
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    with torch.inference_mode():
        for batch_start in range(0, len(frames), batch_size):
            batch = frames[batch_start:batch_start + batch_size]
            h, w = batch[0].shape[:2]
            tensors = []
            for frame in batch:
                if frame.shape[:2] != (h, w):
                    raise ValueError("Frames must have consistent dimensions")
                tensor = image_tensor(frame, cfg.get("device", "cuda"))
                ph, pw = (-h) % multiple, (-w) % multiple
                tensor = F.pad(tensor, (0, pw, 0, ph), mode="reflect" if ph < h and pw < w else "replicate")
                if cfg.get("normalize_minus_one_to_one", False):
                    tensor = tensor * 2 - 1
                tensors.append(tensor)
            tensor = torch.cat(tensors, dim=0)
            if cfg.get("channels_last"):
                tensor = tensor.contiguous(memory_format=torch.channels_last)
            if name == "fbcnn_5":
                prediction = model(tensor, torch.tensor([[.05]], device=tensor.device))[0]
            else:
                prediction = model(tensor)
                if isinstance(prediction, (tuple, list)):
                    prediction = prediction[0]
            if cfg.get("normalize_minus_one_to_one", False):
                prediction = prediction * .5 + .5
            if not torch.isfinite(prediction).all():
                raise ValueError("Model returned nonfinite pixels")
            prediction = prediction[:, :, :h*scale, :w*scale]
            for item in prediction:
                image = item.clamp(0, 1).cpu().permute(1, 2, 0).numpy()
                output.append(np.ascontiguousarray((image[:, :, ::-1] * 255).round().astype(np.uint8)))
    validate_frames(output, expected_count=len(frames))
    if output[0].shape[:2] != (frames[0].shape[0] * scale, frames[0].shape[1] * scale):
        raise ValueError("Model output has unexpected resolution")
    return output


class HAT(LocalTool):
    def __init__(self, cfg): super().__init__("hat", cfg)
class SwinIR15(LocalTool):
    def __init__(self, cfg): super().__init__("swinir_15", cfg)
class FBCNN5(LocalTool):
    def __init__(self, cfg): super().__init__("fbcnn_5", cfg)
class MotionRestormer(LocalTool):
    def __init__(self, cfg): super().__init__("restormer", cfg)
class DRBNet(LocalTool):
    def __init__(self, cfg): super().__init__("drbnet", cfg)
class RainRestormer(LocalTool):
    def __init__(self, cfg): super().__init__("restormer_derain", cfg)
class DehazeFormer(LocalTool):
    def __init__(self, cfg): super().__init__("dehazeformer", cfg)
class ConstantShift(LocalTool):
    def __init__(self, cfg): super().__init__("constant_shift", cfg)


# === B4 expansion: additional tool wrappers (2026-10-15) ===
class RealBasicVSR(LocalTool):
    """Video super-resolution with bidirectional propagation (mmcv-based)."""
    def __init__(self, cfg): super().__init__("realbasicvsr", cfg)
class RealESRGAN(LocalTool):
    """Image super-resolution via Real-ESRGAN (xinntao CLI)."""
    def __init__(self, cfg): super().__init__("realesrgan", cfg)
class NAFNet(LocalTool):
    """NAFNet for image denoising (Megvii, ECCV 2022)."""
    def __init__(self, cfg): super().__init__("nafnet", cfg)
class SwinIRJPEG(LocalTool):
    """SwinIR trained for color JPEG compression artifact removal (q=40)."""
    def __init__(self, cfg): super().__init__("swinir_jpeg", cfg)
class MIRNet(LocalTool):
    """MIRNet for low-light image enhancement (LearnedPercept 2021)."""
    def __init__(self, cfg): super().__init__("mirnet", cfg)
class GridDehazeNet(LocalTool):
    """GridDehazeNet for single image dehazing (ICCV 2019)."""
    def __init__(self, cfg): super().__init__("griddehaze", cfg)


# === B5 expansion: video restoration tools (2026-10-15) ===
class VRTDenoise(LocalTool):
    """VRT video denoising (JingyunLiang, official)."""
    def __init__(self, cfg): super().__init__("vrt_denoise", cfg)
class VRTDeblur(LocalTool):
    """VRT video deblurring (JingyunLiang, official)."""
    def __init__(self, cfg): super().__init__("vrt_deblur", cfg)
class VRTSR(LocalTool):
    """VRT video super-resolution (JingyunLiang, official)."""
    def __init__(self, cfg): super().__init__("vrt_sr", cfg)
class AverNetTool(LocalTool):
    """AverNet all-in-one video restoration (XLearning-SCU, NeurIPS 2024)."""
    def __init__(self, cfg): super().__init__("avernet", cfg)
class BasicVSRPPTool(LocalTool):
    """BasicVSR++ video super-resolution (ckkelvinchan, CVPR 2022)."""
    def __init__(self, cfg): super().__init__("basicvsrpp", cfg)
class FastLLVETool(LocalTool):
    """FastLLVE video low-light enhancement (wxsxb, CVPR 2023)."""
    def __init__(self, cfg): super().__init__("fastllve", cfg)


# === B6 expansion: RVRT (JingyunLiang, CVPR 2022) + MAP-Net (CVPR 2023) (2026-10-16) ===
class RVRTSR_REDS(LocalTool):
    """RVRT video super-resolution ×4, REDS30 train (JingyunLiang, CVPR 2022)."""
    def __init__(self, cfg): super().__init__("rvrt_sr_bi_reds", cfg)
class RVRTSR_VimeoBI(LocalTool):
    """RVRT video super-resolution ×4 BI, Vimeo14 train (JingyunLiang, CVPR 2022)."""
    def __init__(self, cfg): super().__init__("rvrt_sr_bi_vimeo", cfg)
class RVRTSR_VimeoBD(LocalTool):
    """RVRT video super-resolution ×4 BD, Vimeo14 train (JingyunLiang, CVPR 2022)."""
    def __init__(self, cfg): super().__init__("rvrt_sr_bd_vimeo", cfg)
class RVRTDeblur_DVD(LocalTool):
    """RVRT video deblurring, DVD train (JingyunLiang, CVPR 2022)."""
    def __init__(self, cfg): super().__init__("rvrt_deblur_dvd", cfg)
class RVRTDeblur_GoPro(LocalTool):
    """RVRT video deblurring, GoPro train (JingyunLiang, CVPR 2022)."""
    def __init__(self, cfg): super().__init__("rvrt_deblur_gopro", cfg)
class RVRTDenoise_DAVIS(LocalTool):
    """RVRT video denoising, DAVIS train (JingyunLiang, CVPR 2022)."""
    def __init__(self, cfg): super().__init__("rvrt_denoise_davis", cfg)
class MAPNetTool(LocalTool):
    """MAP-Net video dehazing (jiaqixuac, CVPR 2023). Requires mmedit install."""
    def __init__(self, cfg): super().__init__("mapnet", cfg)


# === B7 expansion: DSTNet + RainMamba + GIMM-VFI (2026-10-16) ===
class DSTNetGOPRO(LocalTool):
    """DSTNet video deblurring, GoPro (Pan et al, CVPR 2023)."""
    def __init__(self, cfg): super().__init__("dstnet_gopro", cfg)
class DSTNetGOPROLarge(LocalTool):
    """DSTNet-L video deblurring, GoPro large (Pan et al, CVPR 2023)."""
    def __init__(self, cfg): super().__init__("dstnet_gopro_large", cfg)
class DSTNetDVD(LocalTool):
    """DSTNet video deblurring, DVD (Pan et al, CVPR 2023)."""
    def __init__(self, cfg): super().__init__("dstnet_dvd", cfg)
class DSTNetBSD(LocalTool):
    """DSTNet video deblurring, BSD (Pan et al, CVPR 2023)."""
    def __init__(self, cfg): super().__init__("dstnet_bsd", cfg)
class RainMambaLWDDS(LocalTool):
    """RainMamba video deraining, LWDDS dataset (Tony-Tan, ICLR 2025)."""
    def __init__(self, cfg): super().__init__("rainmamba_lwdds", cfg)
class RainMambaSynAll100(LocalTool):
    """RainMamba video deraining, RainSynAll100 dataset (Tony-Tan, ICLR 2025)."""
    def __init__(self, cfg): super().__init__("rainmamba_synall100", cfg)
class RainMambaVIDSS(LocalTool):
    """RainMamba video deraining, RainVIDSS dataset (Tony-Tan, ICLR 2025)."""
    def __init__(self, cfg): super().__init__("rainmamba_vidss", cfg)
class RainMambaVRDS(LocalTool):
    """RainMamba video deraining, VRDS dataset (Tony-Tan, ICLR 2025)."""
    def __init__(self, cfg): super().__init__("rainmamba_vrds", cfg)
class ViMPNetTool(LocalTool):
    """ViMP-Net joint rain streak + raindrop removal in video (Wu et al, ACM MM 2023)."""
    def __init__(self, cfg): super().__init__("vimpnet", cfg)
class S2VDNTURain(LocalTool):
    """S2VD semi-supervised video deraining, NTURain derainer (Yue et al, CVPR 2021).

    The released artifact is the deraining network only; the dynamical rain
    generator is a training-time component and is not loaded here.
    """
    def __init__(self, cfg): super().__init__("s2vd_nturain", cfg)
class GIMMVFI_R(LocalTool):
    """GIMM-VFI video frame interpolation, RAFT-based (Guo et al, NeurIPS 2024)."""
    def __init__(self, cfg): super().__init__("gimmvfi_r_arb", cfg)
class GIMMVFI_F(LocalTool):
    """GIMM-VFI video frame interpolation, FlowFormer-based (Guo et al, NeurIPS 2024)."""
    def __init__(self, cfg): super().__init__("gimmvfi_f_arb", cfg)
class RQLLIELOLv1(LocalTool):
    """RQLLIE low-light enhancement, LOLv1 (Yang et al, CVPR 2023)."""
    def __init__(self, cfg): super().__init__("rqllie_lolv1", cfg)
class RQLLIELOLv2Real(LocalTool):
    """RQLLIE low-light enhancement, LOLv2-Real (Yang et al, CVPR 2023)."""
    def __init__(self, cfg): super().__init__("rqllie_lolv2_real", cfg)
class RQLLIELOLv2Syn(LocalTool):
    """RQLLIE low-light enhancement, LOLv2-Synthetic (Yang et al, CVPR 2023)."""
    def __init__(self, cfg): super().__init__("rqllie_lolv2_syn", cfg)


LOCAL_REGISTRY = {
    "hat": HAT, "swinir_15": SwinIR15, "fbcnn_5": FBCNN5, "restormer": MotionRestormer,
    "drbnet": DRBNet, "restormer_derain": RainRestormer,
    "dehazeformer": DehazeFormer, "constant_shift": ConstantShift,
    # B4 expansion
    "realbasicvsr": RealBasicVSR, "realesrgan": RealESRGAN, "nafnet": NAFNet,
    "swinir_jpeg": SwinIRJPEG, "mirnet": MIRNet, "griddehaze": GridDehazeNet,
    # B5 expansion
    "vrt_denoise": VRTDenoise, "vrt_deblur": VRTDeblur, "vrt_sr": VRTSR,
    "avernet": AverNetTool, "basicvsrpp": BasicVSRPPTool, "fastllve": FastLLVETool,
    # B6 expansion
    "rvrt_sr_bi_reds": RVRTSR_REDS, "rvrt_sr_bi_vimeo": RVRTSR_VimeoBI,
    "rvrt_sr_bd_vimeo": RVRTSR_VimeoBD,
    "rvrt_deblur_dvd": RVRTDeblur_DVD, "rvrt_deblur_gopro": RVRTDeblur_GoPro,
    "rvrt_denoise_davis": RVRTDenoise_DAVIS, "mapnet": MAPNetTool,
    # B7 expansion
    "dstnet_gopro": DSTNetGOPRO, "dstnet_gopro_large": DSTNetGOPROLarge,
    "dstnet_dvd": DSTNetDVD, "dstnet_bsd": DSTNetBSD,
    "rainmamba_lwdds": RainMambaLWDDS, "rainmamba_synall100": RainMambaSynAll100,
    "rainmamba_vidss": RainMambaVIDSS, "rainmamba_vrds": RainMambaVRDS,
    "vimpnet": ViMPNetTool,
    # B9 expansion: S2VD (registered; not in the active video_deraining list)
    "s2vd_nturain": S2VDNTURain,
    "gimmvfi_r_arb": GIMMVFI_R, "gimmvfi_f_arb": GIMMVFI_F,
    # B8 expansion: RQLLIE
    "rqllie_lolv1": RQLLIELOLv1, "rqllie_lolv2_real": RQLLIELOLv2Real,
    "rqllie_lolv2_syn": RQLLIELOLv2Syn,
}
