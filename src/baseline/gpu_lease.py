"""Stronger idle-GPU lease for long local-restoration benchmarks.

This module is the shared core used by the benchmark script and its standalone
waiter. Compared with a one-shot ``nvidia-smi`` poll it adds:

* strict criteria: free memory, zero foreign compute processes, zero utilization
  (or an explicit ``allow_shared`` relaxation with a utilization ceiling);
* ``idle_confirmations`` consecutive observations plus a fresh re-check under a
  per-card ``flock`` in ``experiments/.gpu-wait-locks`` so two waiters in this
  workspace cannot lease the same card;
* a persistent state file (``stage``/``gpu_index``/``gpu_uuid``/``checked``) and
  JSON-lines log so an unattended night is reconstructable;
* post-lease ``recheck`` so a long benchmark notices when another user's process
  appears on the card between models, and can release and re-acquire.

Everything that touches the machine (probe, clock, sleep) is injectable so CPU
tests never wait and never allocate GPU memory. A query failure is never treated
as idle.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import fcntl
import json
import math
import os
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCK_DIR = ROOT / "experiments" / ".gpu-wait-locks"
_UUID_RE = re.compile(r"^GPU-[0-9A-Za-z-]+$")


class LeaseError(RuntimeError):
    """Base error for lease acquisition failures."""


class GpuQueryError(LeaseError):
    """nvidia-smi failed or returned output that cannot be trusted."""


class NoGpuAvailable(LeaseError):
    """Raised when ``no_wait`` is set and no card satisfies the criteria."""


class LeaseTimeout(LeaseError):
    """Raised when ``max_wait_seconds`` expires without a suitable card."""


@dataclass(frozen=True)
class LeaseGpu:
    index: int
    uuid: str
    free_mib: int
    used_mib: int
    total_mib: int
    utilization_percent: float | None

    def as_dict(self):
        return {"index": self.index, "uuid": self.uuid, "free_mib": self.free_mib,
                "used_mib": self.used_mib, "total_mib": self.total_mib,
                "utilization_percent": self.utilization_percent}


@dataclass(frozen=True)
class LeaseCriteria:
    min_free_mib: int = 24576
    require_zero_compute: bool = True
    max_utilization: float | None = 0.0
    allow_shared: bool = False
    shared_max_utilization: float = 50.0
    gpu: str | None = None
    idle_confirmations: int = 2
    poll_seconds: float = 30.0

    def validate(self):
        if isinstance(self.min_free_mib, bool) or not isinstance(self.min_free_mib, int) or self.min_free_mib < 0:
            raise ValueError("min_free_mib must be a nonnegative integer")
        if not isinstance(self.idle_confirmations, int) or self.idle_confirmations < 1:
            raise ValueError("idle_confirmations must be a positive integer")
        if not math.isfinite(self.poll_seconds) or self.poll_seconds <= 0:
            raise ValueError("poll_seconds must be a positive number")
        for name in ("max_utilization", "shared_max_utilization"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be a nonnegative number or None")


@dataclass
class Lease:
    index: int
    uuid: str
    free_mib: int
    lock_fd: int
    lock_path: Path
    criteria: LeaseCriteria

    def as_dict(self):
        return {"index": self.index, "uuid": self.uuid, "free_mib": self.free_mib}


def _parse_int(text, label):
    value = str(text).strip()
    if not value.isdigit():
        raise GpuQueryError(f"Unparseable {label}: {text!r}")
    return int(value)


def parse_lease_gpu_rows(text):
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 6:
            raise GpuQueryError(f"Unparseable GPU row: {line!r}")
        index, uuid, free, used, total, util = parts
        if not _UUID_RE.fullmatch(uuid):
            raise GpuQueryError(f"Unparseable GPU UUID: {uuid!r}")
        util_value = None if util in ("[N/A]", "N/A", "") else float(util)
        if util_value is not None and not math.isfinite(util_value):
            raise GpuQueryError(f"Unparseable utilization: {util!r}")
        rows.append(LeaseGpu(index=_parse_int(index, "GPU index"), uuid=uuid,
                             free_mib=_parse_int(free, "memory.free"),
                             used_mib=_parse_int(used, "memory.used"),
                             total_mib=_parse_int(total, "memory.total"),
                             utilization_percent=util_value))
    if not rows:
        raise GpuQueryError("nvidia-smi reported no GPUs")
    if len({row.uuid for row in rows}) != len(rows):
        raise GpuQueryError("Duplicate GPU UUID in nvidia-smi output")
    return rows


def parse_lease_app_rows(text):
    """Return ``{gpu_uuid: [pid, ...]}``; empty output means no processes."""
    apps = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or "No running processes" in line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            raise GpuQueryError(f"Unparseable compute-app row: {line!r}")
        uuid, pid, _used = parts
        if not _UUID_RE.fullmatch(uuid):
            raise GpuQueryError(f"Unparseable compute-app GPU UUID: {uuid!r}")
        apps.setdefault(uuid, []).append(_parse_int(pid, "pid"))
    for pids in apps.values():
        pids.sort()
    return apps


class NvidiaSmiLeaseProbe:
    """Read-only GPU inventory; never creates a CUDA context."""

    GPU_QUERY = ["--query-gpu=index,uuid,memory.free,memory.used,memory.total,utilization.gpu",
                 "--format=csv,noheader,nounits"]
    APP_QUERY = ["--query-compute-apps=gpu_uuid,pid,used_memory",
                 "--format=csv,noheader,nounits"]

    def __init__(self, executable="nvidia-smi", runner=None, timeout=20):
        self.executable = executable
        self._runner = runner or __import__("subprocess").run
        self._timeout = timeout

    def _run(self, query):
        try:
            proc = self._runner([self.executable, *query], capture_output=True, text=True,
                                timeout=self._timeout)
        except (OSError, __import__("subprocess").SubprocessError) as error:
            raise GpuQueryError(f"{self.executable} failed: {error}") from error
        if proc.returncode != 0:
            detail = (proc.stderr or "").strip().splitlines()
            raise GpuQueryError(f"{self.executable} exit {proc.returncode}: "
                                f"{detail[-1] if detail else 'no stderr'}"[:400])
        return proc.stdout

    def gpus(self):
        return parse_lease_gpu_rows(self._run(self.GPU_QUERY))

    def apps(self):
        return parse_lease_app_rows(self._run(self.APP_QUERY))


def process_tree_pids(root_pid):
    """PIDs belonging to ``root_pid``'s process tree (best effort)."""
    pids = {int(root_pid)}
    try:
        import psutil
        pids.update(child.pid for child in psutil.Process(root_pid).children(recursive=True))
    except Exception:
        pass
    return pids


def _write_json(path, payload):
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str) + "\n")
    tmp.replace(path)


def _log_line(path, payload):
    line = json.dumps(payload, allow_nan=False, default=str)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("a") as stream:
            stream.write(line + "\n")
    print(line, flush=True)


class GpuLease:
    """Acquire, hold and re-check one GPU under workspace-wide per-uuid locks."""

    def __init__(self, criteria=None, *, probe=None, lock_dir=DEFAULT_LOCK_DIR,
                 state_path=None, log_path=None, name="gpu-lease",
                 now=time.monotonic, sleep=time.sleep):
        self.criteria = criteria or LeaseCriteria()
        self.criteria.validate()
        self.probe = probe or NvidiaSmiLeaseProbe()
        self.lock_dir = Path(lock_dir)
        self.state_path = Path(state_path) if state_path else None
        self.log_path = Path(log_path) if log_path else None
        self.name = name
        self.now = now
        self.sleep = sleep
        self.lease = None
        self.adopted = False
        self.started = self.now()

    # --- state / logging -------------------------------------------------

    def _state(self, stage, **extra):
        payload = {"stage": stage, "name": self.name, "pid": os.getpid(),
                   "time": time.strftime("%F %T"), "criteria": self.criteria.__dict__,
                   **extra}
        _write_json(self.state_path, payload)
        return payload

    def _log(self, event, **extra):
        _log_line(self.log_path, {"time": time.strftime("%F %T"), "event": event,
                                  "name": self.name, **extra})

    # --- candidate selection ---------------------------------------------

    def _eligible(self, gpu, apps):
        criteria = self.criteria
        if criteria.gpu is not None and str(criteria.gpu) not in (str(gpu.index), gpu.uuid):
            return False, "not_requested"
        if gpu.free_mib < criteria.min_free_mib:
            return False, "low_memory"
        pids = apps.get(gpu.uuid, [])
        if criteria.allow_shared:
            ceiling = criteria.shared_max_utilization
            if gpu.utilization_percent is None:
                return False, "utilization_unknown"
            if gpu.utilization_percent > ceiling:
                return False, "shared_utilization"
            return True, "shared_ok"
        if criteria.require_zero_compute and pids:
            return False, "compute_busy"
        if gpu.utilization_percent is None:
            return False, "utilization_unknown"
        if criteria.max_utilization is not None and gpu.utilization_percent > criteria.max_utilization:
            return False, "utilization_busy"
        return True, "idle"

    def _scan(self):
        gpus = self.probe.gpus()
        apps = self.probe.apps()
        evaluated = []
        for gpu in gpus:
            ok, reason = self._eligible(gpu, apps)
            evaluated.append({"gpu": gpu, "ok": ok, "reason": reason,
                              "apps": apps.get(gpu.uuid, [])})
        candidates = [row for row in evaluated if row["ok"]]
        candidates.sort(key=lambda row: (-row["gpu"].free_mib, row["gpu"].index))
        return gpus, apps, evaluated, candidates

    def _snapshot(self, gpus, apps, evaluated):
        return {"time": time.strftime("%F %T"), "monotonic": self.now(),
                "gpus": [gpu.as_dict() for gpu in gpus],
                "compute_apps": {uuid: pids for uuid, pids in apps.items() if pids},
                "evaluated": [{"index": row["gpu"].index, "uuid": row["gpu"].uuid,
                               "ok": row["ok"], "reason": row["reason"],
                               "apps": row["apps"]} for row in evaluated]}

    def _try_lock(self, gpu):
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        path = self.lock_dir / f"{gpu.uuid}.lock"
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return None
        return path, fd

    def acquire(self, *, no_wait=False, max_wait_seconds=None, child_state=None):
        """Block until one card satisfies the criteria and the workspace lock.

        Returns a :class:`Lease`. Raises :class:`NoGpuAvailable`,
        :class:`LeaseTimeout` or :class:`GpuQueryError` (query errors are
        retried while waiting, but never treated as idle).
        """
        deadline = None if max_wait_seconds is None else self.now() + max_wait_seconds
        streak = 0
        attempts = 0
        self._state("waiting_gpu", checked=time.time())
        self._log("waiting_gpu", criteria=self.criteria.__dict__)
        while True:
            attempts += 1
            try:
                gpus, apps, evaluated, candidates = self._scan()
            except GpuQueryError as error:
                if no_wait:
                    self._state("query_error", error=str(error), attempts=attempts)
                    raise
                self._log("gpu_query_error", error=str(error), attempts=attempts)
                self._state("waiting_gpu", error=str(error), attempts=attempts,
                            checked=time.time())
                if deadline is not None and self.now() >= deadline:
                    self._state("timeout", attempts=attempts, reason="gpu query failed")
                    raise LeaseTimeout(f"GPU query failed for {max_wait_seconds}s: {error}")
                self.sleep(self.criteria.poll_seconds)
                continue

            sample = self._snapshot(gpus, apps, evaluated)
            candidate = candidates[0]["gpu"] if candidates else None
            idle = candidate is not None
            streak = streak + 1 if idle else 0
            sample.update(attempt=attempts, idle=idle, idle_streak=streak,
                          candidate_uuid=candidate.uuid if candidate else None,
                          candidate_index=candidate.index if candidate else None,
                          reason="idle" if idle else
                          ("all_cards_busy" if evaluated else "no_gpus"))
            self._log("sample", **{k: v for k, v in sample.items() if k != "gpus"})

            if idle and streak >= self.criteria.idle_confirmations:
                locked = self._try_lock(candidate)
                if locked is None:
                    self._log("lock_busy", uuid=candidate.uuid)
                    streak = 0
                else:
                    path, fd = locked
                    try:
                        gpus2, apps2, evaluated2, candidates2 = self._scan()
                        again = next((row["gpu"] for row in candidates2
                                      if row["gpu"].uuid == candidate.uuid), None)
                        if again is None:
                            self._log("recheck_failed", uuid=candidate.uuid,
                                      reason="card no longer satisfies criteria")
                            streak = 0
                        else:
                            lease = Lease(index=again.index, uuid=again.uuid,
                                          free_mib=again.free_mib, lock_fd=fd,
                                          lock_path=path, criteria=self.criteria)
                            self.lease = lease
                            self._state("running", gpu_index=again.index,
                                        gpu_uuid=again.uuid, free_mib=again.free_mib,
                                        attempts=attempts, checked=time.time())
                            self._log("leased", **lease.as_dict(), attempts=attempts)
                            return lease
                    except Exception:
                        os.close(fd)
                        raise
                    os.close(fd)

            if no_wait:
                self._state("no_gpu", attempts=attempts, reason="no card satisfies criteria",
                            **self._snapshot(gpus, apps, evaluated))
                raise NoGpuAvailable(
                    f"No GPU satisfies the guard: {[gpu.as_dict() for gpu in gpus]}")
            if deadline is not None and self.now() >= deadline:
                self._state("timeout", attempts=attempts,
                            reason="no card satisfies criteria within max_wait_seconds")
                raise LeaseTimeout(f"No GPU satisfied criteria within {max_wait_seconds}s")
            self._state("waiting_gpu", attempts=attempts, checked=time.time())
            self.sleep(self.criteria.poll_seconds)

    # --- post-lease recheck / release ------------------------------------

    def recheck(self, allowed_pids=None, *, check_memory=True):
        """Verify the leased card is still ours.

        ``allowed_pids`` is the set of PIDs belonging to this job (the script and
        its workers). Any other compute process on the card is foreign.
        """
        if self.lease is None:
            return False, "no active lease"
        try:
            gpus = self.probe.gpus()
            apps = self.probe.apps()
        except GpuQueryError as error:
            return False, f"query failed: {error}"
        card = next((gpu for gpu in gpus if gpu.uuid == self.lease.uuid), None)
        if card is None:
            return False, "leased card disappeared"
        allowed = set(allowed_pids or ())
        pids = apps.get(self.lease.uuid, [])
        foreign = [pid for pid in pids if pid not in allowed]
        if foreign and not self.lease.criteria.allow_shared:
            return False, f"foreign compute processes on card: {foreign}"
        if check_memory and card.free_mib < self.lease.criteria.min_free_mib:
            return False, (f"free memory dropped to {card.free_mib} MiB "
                           f"(< {self.lease.criteria.min_free_mib} MiB)")
        return True, "ok"

    def release(self, reason="released"):
        if self.lease is None:
            return
        if self.lease.lock_fd >= 0:
            try:
                os.close(self.lease.lock_fd)
            except OSError:
                pass
        self._log("released", uuid=self.lease.uuid, index=self.lease.index, reason=reason)
        self.lease = None
        if self.adopted:
            # The parent waiter owns the lock and the state file; a child must
            # not overwrite the parent's "running" record with "released".
            return
        self._state("released", reason=reason, checked=time.time())

    def adopt(self, uuid):
        """Adopt a lease already held by a parent process (no lock taken here).

        The waiter process holds the per-uuid flock; the benchmark it launches
        must not try to lock the same card again. It still verifies the card is
        visible and records the same state/log.
        """
        gpus = self.probe.gpus()
        card = next((gpu for gpu in gpus if gpu.uuid == uuid), None)
        if card is None:
            raise GpuQueryError(f"adopted GPU UUID {uuid} is not visible")
        lease = Lease(index=card.index, uuid=card.uuid, free_mib=card.free_mib,
                      lock_fd=-1, lock_path=Path(""), criteria=self.criteria)
        self.lease = lease
        self.adopted = True
        self._state("running", gpu_index=card.index, gpu_uuid=card.uuid,
                    free_mib=card.free_mib, adopted=True, checked=time.time())
        self._log("adopted", **lease.as_dict())
        return lease

    def finish(self, status, **extra):
        self.release(reason=status)
        if self.adopted:
            # The parent waiter owns the lock and writes the final state.
            self._log(status, **extra)
            return
        self._state(status, finished=time.time(), **extra)
        self._log(status, **extra)
