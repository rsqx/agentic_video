"""Worker teardown contracts: process-group reaping and GPU release confirmation.

These use fake workers and injected clocks/queries. No real model is loaded and
no GPU is touched, so they run in the CPU suite.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

from baseline.tools import local
from baseline.tools.local import (
    LocalTool,
    compute_app_pids,
    process_group_members,
    reap_process_group,
    wait_for_gpu_release,
)


class FakeClock:
    """Monotonic clock that only advances when something sleeps."""

    def __init__(self):
        self.value = 0.0

    def now(self):
        return self.value

    def sleep(self, seconds):
        self.value += seconds


def test_reap_returns_immediately_when_group_is_empty():
    clock = FakeClock()
    assert reap_process_group(4242, now=clock.now, sleep=clock.sleep, members=lambda g: []) == []
    assert clock.value == 0.0  # No polling when there is nothing to wait for.


def test_reap_waits_for_grandchildren_then_reports_clean():
    """A worker that forked a CUDA child is not finished when communicate() returns."""
    clock = FakeClock()
    alive = [[11, 12], [12], []]
    calls = []

    def members(pgid):
        calls.append(pgid)
        return alive.pop(0)

    leftover = reap_process_group(7, timeout=10.0, now=clock.now, sleep=clock.sleep, members=members)
    assert leftover == [] and len(calls) == 3
    assert clock.value > 0  # It genuinely waited instead of assuming success.


def test_reap_signals_once_then_reports_survivors_without_looping_kills(monkeypatch):
    """Killing repeatedly would hide the leak; we signal once and report."""
    clock = FakeClock()
    kills = []
    monkeypatch.setattr(local.os, "killpg", lambda pgid, sig: kills.append((pgid, sig)))

    leftover = reap_process_group(9, timeout=1.0, now=clock.now, sleep=clock.sleep,
                                  members=lambda g: [5, 6])
    assert kills == [(9, local.signal.SIGTERM)]
    assert leftover == [5, 6]
    assert clock.value >= 1.0  # Bounded by the timeout, not an infinite loop.


def test_reap_tolerates_a_group_that_vanishes_between_polls(monkeypatch):
    """A group that empties right as we signal it must be re-scanned, not assumed."""
    clock = FakeClock()
    scans = [[1], []]

    def gone(pgid, sig):
        raise ProcessLookupError

    monkeypatch.setattr(local.os, "killpg", gone)
    assert reap_process_group(3, timeout=5.0, now=clock.now, sleep=clock.sleep,
                              members=lambda g: scans.pop(0)) == []


def test_reap_never_signals_a_group_it_does_not_own(monkeypatch):
    clock = FakeClock()

    def denied(pgid, sig):
        raise PermissionError

    monkeypatch.setattr(local.os, "killpg", denied)
    assert reap_process_group(4, timeout=5.0, now=clock.now, sleep=clock.sleep,
                              members=lambda g: [8]) == [8]


def test_compute_app_pids_ignores_headers_and_junk():
    text = ("GPU-abc, 123, 4096\n"
            "No running processes found\n"
            "\n"
            "GPU-def,456,0\n")
    assert compute_app_pids(text) == {123, 456}
    assert compute_app_pids("") == set()


def test_gpu_release_confirms_only_when_the_worker_pid_is_unlisted():
    """Other tenants may hold the card; only our own pid decides the answer."""
    clock = FakeClock()
    listings = [{999, 1000}, {999}, {999}]

    result = wait_for_gpu_release(1000, query=lambda: listings.pop(0),
                                  now=clock.now, sleep=clock.sleep)
    assert result == {"confirmed": True, "reason": "released", "pids": []}
    assert clock.value > 0  # It waited for the second listing.


def test_gpu_release_reports_timeout_rather_than_assuming_success():
    clock = FakeClock()
    result = wait_for_gpu_release(77, query=lambda: {77}, timeout=2.0,
                                  now=clock.now, sleep=clock.sleep)
    assert result["confirmed"] is False
    assert result["reason"] == "timeout"
    assert result["pids"] == [77]


def test_gpu_release_degrades_honestly_when_the_driver_is_unavailable():
    """No nvidia-smi must never be read as 'released'."""
    result = wait_for_gpu_release(5, query=lambda: None)
    assert result["confirmed"] is False
    assert result["reason"] == "nvidia-smi unavailable"


def test_process_group_members_reads_only_the_requested_group():
    """Our own child is visible in its group; pid 1 is not in it."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"],
                             start_new_session=True)
    try:
        members = process_group_members(child.pid)
        assert child.pid in members
        assert 1 not in members
    finally:
        child.kill()
        child.wait()


class FakeProcess:
    """Minimal Popen stand-in: records the env and simulates a worker run."""

    def __init__(self, returncode=0, stderr="", hangs=False):
        self.pid = 4321
        self.returncode = returncode
        self._stderr = stderr
        self._hangs = hangs
        self.communicate_calls = []

    def communicate(self, **kwargs):
        self.communicate_calls.append(kwargs)
        if kwargs and self._hangs:
            raise subprocess.TimeoutExpired("worker", kwargs["timeout"])
        return "", self._stderr


def _patch_worker(monkeypatch, process):
    seen = {}

    def popen(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        return process

    monkeypatch.setattr(local.subprocess, "Popen", popen)
    return seen


def test_successful_run_reaps_the_group_and_records_release(monkeypatch):
    process = FakeProcess()
    _patch_worker(monkeypatch, process)
    monkeypatch.setattr(local, "reap_process_group", lambda pgid, **kw: [])
    monkeypatch.setattr(local, "wait_for_gpu_release",
                        lambda pid, **kw: {"confirmed": True, "reason": "released", "pids": []})
    tool = LocalTool("mapnet", dict(python=sys.executable))
    tool._subprocess(probe=True)
    assert tool.last_cleanup == {
        "tool": "mapnet", "pgid": 4321, "process_group_leftovers": [],
        "gpu_release_confirmed": True, "gpu_release_reason": "released", "gpu_release_pids": []}


def test_failing_run_still_records_cleanup_before_raising(monkeypatch):
    """A worker that exits non-zero must not skip the teardown record."""
    process = FakeProcess(returncode=1, stderr="CUDA out of memory")
    _patch_worker(monkeypatch, process)
    monkeypatch.setattr(local, "reap_process_group", lambda pgid, **kw: [])
    monkeypatch.setattr(local, "wait_for_gpu_release",
                        lambda pid, **kw: {"confirmed": True, "reason": "released", "pids": []})
    tool = LocalTool("fastllve", dict(python=sys.executable))
    with pytest.raises(RuntimeError, match="out of memory"):
        tool._subprocess(probe=True)
    assert tool.last_cleanup["gpu_release_confirmed"] is True


def test_timeout_run_kills_the_group_and_still_records_cleanup(monkeypatch):
    """The timeout path already SIGKILLs; it must also run the release check."""
    process = FakeProcess(hangs=True)
    _patch_worker(monkeypatch, process)
    killed = []
    monkeypatch.setattr(local.os, "killpg", lambda pgid, sig: killed.append((pgid, sig)))
    monkeypatch.setattr(local, "reap_process_group", lambda pgid, **kw: [])
    monkeypatch.setattr(local, "wait_for_gpu_release",
                        lambda pid, **kw: {"confirmed": True, "reason": "released", "pids": []})
    tool = LocalTool("mapnet", dict(python=sys.executable, timeout=0.01))
    with pytest.raises(subprocess.TimeoutExpired):
        tool._subprocess(probe=True)
    assert killed == [(4321, local.signal.SIGKILL)]
    assert tool.last_cleanup["gpu_release_confirmed"] is True


def test_a_run_that_never_spawns_inherits_no_previous_cleanup(monkeypatch):
    """A pre-spawn failure must not borrow the last worker's release confirmation."""
    _patch_worker(monkeypatch, FakeProcess())
    monkeypatch.setattr(local, "reap_process_group", lambda pgid, **kw: [])
    monkeypatch.setattr(local, "wait_for_gpu_release",
                        lambda pid, **kw: {"confirmed": True, "reason": "released", "pids": []})
    tool = LocalTool("mapnet", dict(python=sys.executable))
    tool._subprocess(probe=True)
    assert tool.last_cleanup["gpu_release_confirmed"] is True
    # Same instance, but this call fails before any worker exists.
    tool.cfg = dict(python=sys.executable, repo="/nonexistent/repo", checkpoint="/nonexistent.ckpt")
    with pytest.raises(FileNotFoundError):
        tool.run([np.zeros((4, 4, 3), np.uint8)])
    assert tool.last_cleanup is None


def test_each_run_gets_its_own_cleanup_record(monkeypatch):
    """Consecutive tool executions must not report a stale confirmation."""
    _patch_worker(monkeypatch, FakeProcess())
    monkeypatch.setattr(local, "reap_process_group", lambda pgid, **kw: [])
    results = iter([{"confirmed": True, "reason": "released", "pids": []},
                    {"confirmed": False, "reason": "timeout", "pids": [4321]}])
    monkeypatch.setattr(local, "wait_for_gpu_release", lambda pid, **kw: next(results))
    tool = LocalTool("mapnet", dict(python=sys.executable))
    tool._subprocess(probe=True)
    assert tool.last_cleanup["gpu_release_confirmed"] is True
    tool._subprocess(probe=True)
    assert tool.last_cleanup["gpu_release_confirmed"] is False
    assert tool.last_cleanup["gpu_release_reason"] == "timeout"
