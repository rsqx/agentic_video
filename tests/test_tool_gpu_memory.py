"""CPU regressions for the optional worker memory guard and legacy environment."""
from contextlib import contextmanager
from types import SimpleNamespace
import os

import pytest
import torch

from baseline.tools import gpu_memory as guard
from baseline.tools.local import _worker_env


@pytest.mark.parametrize("key", ["PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"])
def test_allocator_changes_stay_in_legacy_worker(monkeypatch, key):
    monkeypatch.setenv(key, "expandable_segments:True")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-test")
    cfg = {"worker_pythonpath": "/envs/video-legacy/lib/python3.10/site-packages"}
    env = _worker_env(cfg)
    assert key not in env
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-test"
    assert env["PYTHONPATH"] == cfg["worker_pythonpath"]
    assert key not in _worker_env({"python": "/envs/video-legacy/bin/python"})
    assert _worker_env({"python": "/envs/current/bin/python"})[key] == os.environ[key]


def test_restore_models_after_worker_failure(monkeypatch):
    events = []
    free = [9]

    class Model:
        def __init__(self, name):
            self.name = name

        def parameters(self):
            yield SimpleNamespace(device=torch.device("cuda:0"))

        def to(self, device):
            events.append((self.name, str(device)))
            free[0] += 15 if device == "cpu" else -15

    loop = SimpleNamespace(identifier=SimpleNamespace(model=Model("qwen")),
                           assessor=SimpleNamespace(backend=SimpleNamespace(model=Model("mos"))))
    monkeypatch.setattr(guard, "_free_gib", lambda: free[0])
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    with pytest.raises(ValueError):
        with guard._tool_space(loop, "avernet", 31):
            assert free[0] == 39
            raise ValueError("failed")
    assert events == [("qwen", "cpu"), ("mos", "cpu"), ("mos", "cuda:0"), ("qwen", "cuda:0")]
    assert free == [9]


@pytest.mark.parametrize("error,retry", [("CUDA out of memory", True), ("bad input", False)])
def test_retry_only_memory_errors(monkeypatch, error, retry):
    attempts = []

    @contextmanager
    def space(loop, name, target, force):
        attempts.append(force)
        yield

    def run(frames, fps, return_fps):
        assert fps == 24
        if len(attempts) == 1:
            raise RuntimeError(error)
        return frames

    monkeypatch.setattr(guard, "_tool_space", space)
    monkeypatch.setattr(guard.time, "sleep", lambda _: None)
    tool = guard.ManagedTool(SimpleNamespace(tool_name="s2vd_nturain", run=run), None)
    if retry:
        assert tool.run([1, 2]) == [1, 2]
        assert attempts == [False, True]
    else:
        with pytest.raises(RuntimeError, match=error):
            tool.run([1, 2])
        assert attempts == [False]


def test_reject_complete_record_with_hidden_infrastructure_failure():
    trials = [{"tool": "mapnet", "status": "error", "error_type": "RuntimeError",
               "error": "Unrecognized CachingAllocator option: expandable_segments"},
              {"tool": "dehazeformer", "status": "executed"}]
    assert guard.infrastructure_failures({"status": "complete", "trials": trials}) == [
        ["mapnet", "RuntimeError"]]
    assert not guard.infrastructure_failures({"trials": trials[1:]})


def test_memory_guard_releases_and_reacquires_between_tools(monkeypatch):
    events = []

    class Cuda:
        @staticmethod
        def empty_cache():
            events.append("empty_cache")

    class FakeTorch:
        uint8 = object()
        cuda = Cuda()

        @staticmethod
        def empty(size, dtype, device):
            events.append(("allocate", size, device))
            return object()

    monkeypatch.setitem(__import__("sys").modules, "torch", FakeTorch)
    memory_guard = guard.MemoryGuard(gib=0.25, chunk_mib=128)
    assert memory_guard.acquire() == 256
    assert memory_guard.reserved_mib == 256
    memory_guard.release()
    assert memory_guard.reserved_mib == 0
    assert events.count("empty_cache") == 1
    assert len([event for event in events if isinstance(event, tuple)]) == 2


def test_memory_guard_disables_cleanly_on_allocation_oom(monkeypatch):
    class FakeTorch:
        uint8 = object()

        class cuda:
            @staticmethod
            def empty_cache():
                pass

        @staticmethod
        def empty(*args, **kwargs):
            raise RuntimeError("CUDA out of memory")

    monkeypatch.setitem(__import__("sys").modules, "torch", FakeTorch)
    memory_guard = guard.MemoryGuard(gib=1)
    assert memory_guard.acquire() == 0
    assert memory_guard.reserved_mib == 0
