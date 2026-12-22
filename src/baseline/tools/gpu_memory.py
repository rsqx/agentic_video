"""Optional GPU memory management for single-GPU local restoration experiments."""
from contextlib import contextmanager
import os
import time


def memory_error(error):
    msg = str(error).lower()
    return "cuda out of memory" in msg or "cuda error: out of memory" in msg


def infrastructure_failures(summary):
    failures = []
    for trial in summary.get("trials", []):
        message = str(trial.get("error", ""))
        if (memory_error(message) or "unrecognized cachingallocator option" in message.lower()
                or trial.get("status") == "assessment_error"
                or trial.get("error_type") in ("OutOfMemoryError", "TimeoutExpired")):
            failures.append([trial.get("tool"), trial.get("error_type")])
    return failures


def _free_gib():
    import torch
    return torch.cuda.mem_get_info()[0] / 2**30


def _wait_for_space(required, timeout=180):
    end = time.monotonic() + timeout
    while _free_gib() < required:
        if time.monotonic() >= end:
            raise RuntimeError(f"CUDA out of memory: waiting for {required:.1f} GiB available")
        time.sleep(5)


class MemoryGuard:
    """Best-effort CUDA allocation held between tool invocations.

    The guard reduces the window in which another process can claim memory
    released by a tool. It is always released before a tool starts and is
    reacquired after the tool returns. Allocation failure is reported and
    treated as a disabled guard, so it cannot turn a normal run into an OOM.
    """
    def __init__(self, gib=0.0, chunk_mib=256):
        self.target_mib = max(0, int(float(gib) * 1024))
        self.chunk_mib = max(64, int(chunk_mib))
        self.blocks = []
        self.reserved_mib = 0

    @property
    def enabled(self):
        return self.target_mib > 0

    def release(self):
        if not self.blocks:
            return
        self.blocks.clear()
        self.reserved_mib = 0
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    def acquire(self):
        if not self.enabled or self.blocks:
            return self.reserved_mib
        try:
            import torch
            while self.reserved_mib < self.target_mib:
                amount = min(self.chunk_mib, self.target_mib - self.reserved_mib)
                block = torch.empty(amount * 1024 * 1024, dtype=torch.uint8,
                                    device="cuda")
                self.blocks.append(block)
                self.reserved_mib += amount
        except RuntimeError as error:
            if memory_error(error):
                print(f"memory_guard partial={self.reserved_mib / 1024:.2f}GiB "
                      f"target={self.target_mib / 1024:.2f}GiB, disabled for this gap",
                      flush=True)
                self.release()
                return 0
            raise
        print(f"memory_guard reserved={self.reserved_mib / 1024:.2f}GiB",
              flush=True)
        return self.reserved_mib


def guarded_agent_call(loop, function, *args, **kwargs):
    """Release the guard for an agent forward, then restore it for the gap."""
    memory_guard = getattr(loop, "_memory_guard", None)
    if memory_guard is not None:
        memory_guard.release()
    try:
        return function(*args, **kwargs)
    finally:
        if memory_guard is not None:
            memory_guard.acquire()


@contextmanager
def _tool_space(loop, name, target, *, force=False):
    import torch
    guard = getattr(loop, "_memory_guard", None)
    if guard is not None:
        guard.release()
    torch.cuda.empty_cache()
    moved = []
    before = _free_gib()
    try:
        for agent in (loop.identifier, loop.assessor.backend):
            if not force and _free_gib() >= target:
                break
            model = getattr(agent, "model", None)
            if model is None:
                continue
            device = next(model.parameters()).device
            if device.type == "cuda":
                moved.append((model, device))
                model.to("cpu")
                torch.cuda.empty_cache()
        if moved or force:
            print(f"tool={name} offloaded={len(moved)} free_gib={before:.1f}->{_free_gib():.1f}",
                  flush=True)
        _wait_for_space(target)
        yield
    finally:
        for model, device in reversed(moved):
            model.to(device)
        if guard is not None:
            guard.acquire()


class ManagedTool:
    """Retry one worker OOM using fresh temp files and the original input."""
    def __init__(self, tool, loop):
        self.tool = tool
        self.loop = loop

    def __getattr__(self, name):
        return getattr(self.tool, name)

    def run(self, frames, *, fps=24.0, return_fps=False):
        name = self.tool.tool_name
        if name == "constant_shift":
            return self.tool.run(frames, fps=fps, return_fps=return_fps)
        target = 6
        if len(frames) > 12:
            target = {"avernet": 31, "mapnet": 20, "s2vd_nturain": 24,
                      "fastllve": 32}.get(name, 9)
        for attempt in range(2):
            try:
                with _tool_space(self.loop, name, target, force=bool(attempt)):
                    return self.tool.run(frames, fps=fps, return_fps=return_fps)
            except RuntimeError as error:
                if attempt or not memory_error(error):
                    raise
                print(f"tool={name} CUDA OOM, retrying after offloading agents", flush=True)
                time.sleep(5)


def manage_gpu(orchestrator):
    loop = getattr(orchestrator, "loop", orchestrator)
    guard_gib = os.environ.get("GPU_MEMORY_GUARD_GIB", "0")
    try:
        loop._memory_guard = MemoryGuard(guard_gib)
    except (TypeError, ValueError):
        loop._memory_guard = MemoryGuard(0)
    for task, tools in loop.toolbox.items():
        loop.toolbox[task] = [ManagedTool(tool, loop) for tool in tools]
    return orchestrator
