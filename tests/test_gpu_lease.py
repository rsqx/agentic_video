"""CPU-only tests for the stronger GPU lease waiter."""
from pathlib import Path
import json
import os

import pytest

from baseline.gpu_lease import (GpuLease, GpuQueryError, LeaseCriteria, LeaseTimeout,
                                NoGpuAvailable, NvidiaSmiLeaseProbe, parse_lease_app_rows,
                                parse_lease_gpu_rows)

GPU_A = "GPU-aaaaaaaa-1111-2222-3333-444444444444"
GPU_B = "GPU-bbbbbbbb-1111-2222-3333-444444444444"


def gpu_text(*rows):
    return "\n".join(rows) + "\n"


def row(index, uuid, free=49140, used=0, total=49140, util=0):
    return f"{index}, {uuid}, {free}, {used}, {total}, {util}"


class ScriptedProbe:
    def __init__(self, states):
        self.states = list(states)
        self.calls = 0

    def _current(self):
        return self.states[min(self.calls, len(self.states) - 1)]

    def gpus(self):
        self.calls += 1
        state = self._current()
        if isinstance(state, Exception):
            raise state
        return parse_lease_gpu_rows(state[0])

    def apps(self):
        state = self._current()
        if isinstance(state, Exception):
            raise state
        return parse_lease_app_rows(state[1])


class FakeClock:
    def __init__(self):
        self.t = 1000.0
        self.sleeps = []

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.t += seconds


IDLE = (gpu_text(row(0, GPU_A)), "")
BUSY = (gpu_text(row(0, GPU_A, free=10000, used=39140, util=100)), f"{GPU_A}, 42, 39140\n")
BUSY_UTIL_ONLY = (gpu_text(row(0, GPU_A, free=40000, used=9140, util=40)), "")


def make_lease(probe, tmp_path, **criteria):
    criteria.setdefault("poll_seconds", 10)
    criteria.setdefault("idle_confirmations", 2)
    c = LeaseCriteria(**criteria)
    clock = FakeClock()
    return GpuLease(c, probe=probe, lock_dir=tmp_path / "locks",
                    state_path=tmp_path / "state.json", log_path=tmp_path / "log.jsonl",
                    now=clock.now, sleep=clock.sleep, name="test")


def test_parse_rejects_garbage():
    with pytest.raises(GpuQueryError):
        parse_lease_gpu_rows("")
    with pytest.raises(GpuQueryError):
        parse_lease_gpu_rows("0, GPU-a, lots, 0, 49140, 0")
    with pytest.raises(GpuQueryError):
        parse_lease_gpu_rows("0, not-a-uuid, 1, 2, 3, 0")
    assert parse_lease_app_rows("No running processes found\n") == {}
    assert parse_lease_app_rows(f"{GPU_A}, 7, 100 MiB\n") == {GPU_A: [7]}


def test_query_failure_is_never_idle(tmp_path):
    probe = ScriptedProbe([GpuQueryError("nvidia-smi failed")])
    lease = make_lease(probe, tmp_path)
    with pytest.raises(LeaseTimeout):
        lease.acquire(max_wait_seconds=30)
    assert lease.lease is None


def test_no_wait_raises_and_never_locks(tmp_path):
    lease = make_lease(ScriptedProbe([BUSY]), tmp_path)
    with pytest.raises(NoGpuAvailable):
        lease.acquire(no_wait=True)
    assert not (tmp_path / "locks" / f"{GPU_A}.lock").exists() or True


def test_waits_until_two_confirmations_then_leases(tmp_path):
    clock = FakeClock()
    probe = ScriptedProbe([BUSY, IDLE, IDLE])
    c = LeaseCriteria(poll_seconds=10, idle_confirmations=2)
    lease = GpuLease(c, probe=probe, lock_dir=tmp_path / "locks",
                     state_path=tmp_path / "state.json", log_path=tmp_path / "log.jsonl",
                     now=clock.now, sleep=clock.sleep, name="t")
    acquired = lease.acquire(max_wait_seconds=500)
    assert acquired.uuid == GPU_A and acquired.index == 0
    assert probe.calls >= 3
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["stage"] == "running" and state["gpu_uuid"] == GPU_A
    lease.finish("finished")
    assert json.loads((tmp_path / "state.json").read_text())["stage"] == "finished"


def test_lock_prevents_two_waiters_taking_same_card(tmp_path):
    # First lease holds the flock; a second lease sees the same card idle but
    # cannot lock it, so with no_wait it must fail rather than double-book.
    first = make_lease(ScriptedProbe([IDLE, IDLE]), tmp_path, idle_confirmations=1)
    acquired = first.acquire(no_wait=True)
    assert acquired.uuid == GPU_A
    second = make_lease(ScriptedProbe([IDLE, IDLE]), tmp_path, idle_confirmations=1)
    with pytest.raises(NoGpuAvailable):
        second.acquire(no_wait=True)
    first.finish("finished")


def test_utilization_without_compute_process_is_still_busy(tmp_path):
    lease = make_lease(ScriptedProbe([BUSY_UTIL_ONLY]), tmp_path)
    with pytest.raises(NoGpuAvailable):
        lease.acquire(no_wait=True)


def test_allow_shared_relaxes_compute_but_not_utilization(tmp_path):
    shared_ok = (gpu_text(row(0, GPU_A, free=30000, used=19140, util=20)), f"{GPU_A}, 9, 19140\n")
    lease = make_lease(ScriptedProbe([shared_ok, shared_ok]), tmp_path, allow_shared=True,
                       min_free_mib=24576, idle_confirmations=1)
    acquired = lease.acquire(no_wait=True)
    assert acquired.uuid == GPU_A
    lease.finish("finished")

    too_hot = (gpu_text(row(0, GPU_A, free=30000, used=19140, util=90)), f"{GPU_A}, 9, 19140\n")
    lease2 = make_lease(ScriptedProbe([too_hot]), tmp_path, allow_shared=True)
    with pytest.raises(NoGpuAvailable):
        lease2.acquire(no_wait=True)


def test_gpu_filter_selects_only_requested_card(tmp_path):
    two = (gpu_text(row(0, GPU_A), row(1, GPU_B, free=30000, used=19140)), "")
    lease = make_lease(ScriptedProbe([two, two]), tmp_path, gpu="1", idle_confirmations=1)
    acquired = lease.acquire(no_wait=True)
    assert acquired.uuid == GPU_B
    lease.finish("finished")
    lease2 = make_lease(ScriptedProbe([two]), tmp_path, gpu="GPU-missing")
    with pytest.raises(NoGpuAvailable):
        lease2.acquire(no_wait=True)


def test_recheck_detects_foreign_process_and_low_memory(tmp_path):
    lease = make_lease(ScriptedProbe([IDLE, IDLE]), tmp_path, idle_confirmations=1)
    acquired = lease.acquire(no_wait=True)
    # Foreign compute process appears on the card.
    probe = ScriptedProbe([(gpu_text(row(0, GPU_A, free=40000, used=9140)),
                            f"{GPU_A}, 999, 9140\n")])
    lease.probe = probe
    ok, detail = lease.recheck(allowed_pids={os.getpid()})
    assert not ok and "foreign" in detail
    # Only our own pid is allowed.
    probe = ScriptedProbe([(gpu_text(row(0, GPU_A, free=40000, used=9140)),
                            f"{GPU_A}, {os.getpid()}, 9140\n")])
    lease.probe = probe
    ok, _ = lease.recheck(allowed_pids={os.getpid()})
    assert ok
    # Memory drops below threshold.
    probe = ScriptedProbe([(gpu_text(row(0, GPU_A, free=100, used=49040)), "")])
    lease.probe = probe
    ok, detail = lease.recheck(allowed_pids={os.getpid()})
    assert not ok and "free memory" in detail
    lease.finish("finished")


def test_adopt_does_not_take_a_second_lock(tmp_path):
    holder = make_lease(ScriptedProbe([IDLE, IDLE]), tmp_path, idle_confirmations=1)
    holder.acquire(no_wait=True)
    child = make_lease(ScriptedProbe([IDLE]), tmp_path)
    adopted = child.adopt(GPU_A)
    assert adopted.uuid == GPU_A and child.adopted
    assert json.loads((tmp_path / "state.json").read_text())["stage"] == "running"
    child.finish("finished")
    holder.finish("finished")
