"""Idle-GPU gate for non-training reproduction runs.

Standard library only. Everything that touches the machine (nvidia-smi, sleep,
clock, process spawn) is injectable so CPU tests never wait, never allocate GPU
memory and never launch a real model.

Policy encoded here:

* a query failure is *never* treated as idle;
* a candidate card must have zero compute processes, not merely free memory;
* ``idle_confirmations`` consecutive idle observations plus one separate
  re-check immediately before launch only reduce (never remove) the race with
  other users; there is no cross-user reservation;
* the gate never loads a model, allocates GPU memory or starts training.
"""
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time

GiB = 1024.0


class GpuQueryError(RuntimeError):
    """nvidia-smi failed, is missing, or produced output that cannot be trusted."""


@dataclass(frozen=True)
class Gpu:
    index: int
    uuid: str
    memory_used_mib: int
    memory_total_mib: int
    utilization_percent: float | None


@dataclass(frozen=True)
class GpuApp:
    uuid: str
    pid: int
    used_memory_mib: int


def _int_field(text, label):
    value = text.strip()
    if not value.isdigit():
        raise GpuQueryError(f"Unparseable {label}: {text!r}")
    return int(value)


def parse_gpu_rows(text):
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5:
            raise GpuQueryError(f"Unparseable GPU row: {line!r}")
        index, uuid, used, total, util = parts
        if not re.fullmatch(r"GPU-[0-9A-Za-z-]+", uuid):
            raise GpuQueryError(f"Unparseable GPU UUID: {uuid!r}")
        util_value = None if util in ("[N/A]", "N/A", "") else float(util)
        if util_value is not None and not math.isfinite(util_value):
            raise GpuQueryError(f"Unparseable utilization: {util!r}")
        rows.append(Gpu(index=_int_field(index, "GPU index"), uuid=uuid,
                        memory_used_mib=_int_field(used, "memory.used"),
                        memory_total_mib=_int_field(total, "memory.total"),
                        utilization_percent=util_value))
    if not rows:
        raise GpuQueryError("nvidia-smi reported no GPUs")
    if len({row.uuid for row in rows}) != len(rows):
        raise GpuQueryError("Duplicate GPU UUID in nvidia-smi output")
    return rows


def parse_app_rows(text):
    """Return ``{gpu_uuid: [GpuApp, ...]}``; empty output means no processes."""
    apps = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or "No running processes" in line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            raise GpuQueryError(f"Unparseable compute-app row: {line!r}")
        uuid, pid, used = parts
        if not re.fullmatch(r"GPU-[0-9A-Za-z-]+", uuid):
            raise GpuQueryError(f"Unparseable compute-app GPU UUID: {uuid!r}")
        used = used.replace("MiB", "").strip()
        apps.setdefault(uuid, []).append(GpuApp(uuid=uuid, pid=_int_field(pid, "pid"),
                                                used_memory_mib=_int_field(used, "used_memory")))
    for rows in apps.values():
        rows.sort(key=lambda row: row.pid)
    return apps


class NvidiaSmiProbe:
    """Read-only GPU inventory; no CUDA context is ever created."""

    GPU_QUERY = ["--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
                 "--format=csv,noheader,nounits"]
    APP_QUERY = ["--query-compute-apps=gpu_uuid,pid,used_memory",
                 "--format=csv,noheader,nounits"]

    def __init__(self, executable="nvidia-smi", runner=None, timeout=60):
        self.executable = executable
        self._runner = runner or subprocess.run
        self._timeout = timeout

    def _run(self, query):
        try:
            proc = self._runner([self.executable, *query], capture_output=True, text=True,
                                timeout=self._timeout)
        except (OSError, subprocess.SubprocessError) as error:
            raise GpuQueryError(f"{self.executable} failed: {error}") from error
        if proc.returncode != 0:
            detail = (proc.stderr or "").strip().splitlines()
            raise GpuQueryError(f"{self.executable} exit {proc.returncode}: "
                                f"{detail[-1] if detail else 'no stderr'}"[:400])
        return proc.stdout

    def gpus(self):
        return parse_gpu_rows(self._run(self.GPU_QUERY))

    def apps(self):
        return parse_app_rows(self._run(self.APP_QUERY))


def _snapshot_gpus(gpus):
    return [{**asdict(gpu), "memory_used_gib": round(gpu.memory_used_mib / GiB, 3),
             "memory_total_gib": round(gpu.memory_total_mib / GiB, 3)} for gpu in gpus]


def _snapshot_apps(apps):
    return {uuid: [asdict(app) for app in rows] for uuid, rows in apps.items()}


def _recheck(probe, candidate):
    """Fresh queries immediately before launch; any doubt counts as busy."""
    try:
        visible = {gpu.uuid for gpu in probe.gpus()}
        apps = probe.apps()
    except GpuQueryError as error:
        return False, f"final check query failed: {error}"
    if candidate.uuid not in visible:
        return False, "candidate card disappeared from nvidia-smi"
    if apps.get(candidate.uuid):
        return False, f"candidate card gained compute processes {[a.pid for a in apps[candidate.uuid]]}"
    return True, "ok"


def wait_for_idle_card(probe, *, uuid=None, poll=30.0, idle_confirmations=2,
                       max_wait_seconds=None, now=time.monotonic, sleep=time.sleep,
                       on_sample=None):
    """Block until one card has no compute processes at all.

    Returns a decision dict whose ``status`` is ``idle``, ``timeout``,
    ``query_error`` or ``refused``. Only ``idle`` may be launched; a timeout is
    a resource blockage and is never success.
    """
    if not math.isfinite(poll) or poll <= 0:
        raise ValueError("poll must be a positive number of seconds")
    if not isinstance(idle_confirmations, int) or idle_confirmations < 1:
        raise ValueError("idle_confirmations must be a positive integer")
    if max_wait_seconds is not None and (not math.isfinite(max_wait_seconds) or max_wait_seconds < 0):
        raise ValueError("max_wait_seconds must be a nonnegative number or None")
    deadline = None if max_wait_seconds is None else now() + max_wait_seconds
    streak, attempts = 0, 0
    while True:
        attempts += 1
        try:
            gpus = probe.gpus()
            apps = probe.apps()
        except GpuQueryError as error:
            return {"status": "query_error", "reason": str(error), "attempts": attempts}
        busy = {gpu_uuid: [app.pid for app in rows] for gpu_uuid, rows in apps.items() if rows}
        by_uuid = {gpu.uuid: gpu for gpu in gpus}
        if uuid is not None:
            if uuid not in by_uuid:
                return {"status": "refused", "attempts": attempts,
                        "reason": f"requested GPU UUID {uuid} is not visible to nvidia-smi"}
            candidate = by_uuid[uuid]
        else:
            # Deterministic: lowest index without any compute process.
            free = [gpu for gpu in sorted(gpus, key=lambda row: row.index) if gpu.uuid not in busy]
            candidate = free[0] if free else None
        idle = candidate is not None and candidate.uuid not in busy
        if idle:
            streak += 1
        else:
            streak = 0
        reason = ("idle" if idle else
                  "requested_card_busy" if uuid is not None else "all_cards_busy")
        sample = {"phase": "wait", "attempt": attempts, "timestamp_monotonic": now(),
                  "candidate_uuid": candidate.uuid if candidate else None,
                  "candidate_index": candidate.index if candidate else None,
                  "idle": idle, "idle_streak": streak, "reason": reason,
                  "gpus": _snapshot_gpus(gpus), "compute_apps": _snapshot_apps(apps)}
        if idle and streak >= idle_confirmations:
            ok, detail = _recheck(probe, candidate)
            sample["final_check"] = {"ok": ok, "detail": detail}
            if on_sample is not None:
                on_sample(sample)
            if ok:
                return {"status": "idle", "uuid": candidate.uuid, "index": candidate.index,
                        "attempts": attempts, "idle_confirmations": idle_confirmations,
                        "sample": sample}
            streak = 0  # card was taken between confirmation and launch
        elif on_sample is not None:
            on_sample(sample)
        if deadline is not None and now() >= deadline:
            return {"status": "timeout", "attempts": attempts,
                    "reason": "no completely idle GPU within max_wait_seconds; "
                              "resource blocked, not a successful run"}
        sleep(poll)


def read_devices(node, path=""):
    """Yield (dotted_path, value) for every device-like setting in a config tree."""
    if isinstance(node, dict):
        for key, value in node.items():
            child = f"{path}.{key}" if path else str(key)
            if key in ("device", "device_map") and not isinstance(value, (dict, list)):
                yield child, value
            else:
                yield from read_devices(value, child)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from read_devices(value, f"{path}[{index}]")


_CUDA_INDEX = re.compile(r"^cuda:(\d+)$")


def invalid_device_settings(config):
    """Settings that would address a second visible device.

    With ``CUDA_VISIBLE_DEVICES`` pinned to one UUID, ``cuda:1`` silently fails,
    so such a config must be refused instead of launched.
    """
    problems = []
    for path, value in read_devices(config):
        if isinstance(value, bool):
            problems.append({"path": path, "value": value, "reason": "boolean device"})
        elif isinstance(value, int):
            if value != 0:
                problems.append({"path": path, "value": value,
                                 "reason": "device index must be 0 under one visible card"})
        elif isinstance(value, str):
            text = value.strip()
            match = _CUDA_INDEX.match(text)
            if match and int(match.group(1)) != 0:
                problems.append({"path": path, "value": value,
                                 "reason": "device index must be 0 under one visible card"})
            elif text.isdigit() and int(text) != 0:
                problems.append({"path": path, "value": value,
                                 "reason": "device index must be 0 under one visible card"})
    return problems


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class JobLock:
    """Launcher-local lock; prevents duplicate launches of this project only."""

    def __init__(self, path, *, alive=pid_alive):
        self.path = Path(path)
        self._alive = alive
        self.acquired = False

    def acquire(self):
        for attempt in (1, 2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                holder = None
                try:
                    holder = int(self.path.read_text().split()[0])
                except (OSError, ValueError, IndexError):
                    holder = None
                if attempt == 2 or holder is None or not self._alive(holder):
                    try:
                        self.path.unlink()
                    except OSError:
                        pass
                    continue
                raise RuntimeError(f"Another launcher holds the lock (pid {holder}): {self.path}")
            with os.fdopen(fd, "w") as stream:
                stream.write(f"{os.getpid()} {time.time():.0f}\n")
            self.acquired = True
            return self
        raise RuntimeError(f"Cannot acquire launcher lock: {self.path}")

    def release(self):
        if self.acquired:
            try:
                self.path.unlink()
            except OSError:
                pass
            self.acquired = False

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()
        return False


OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "PYTHONDONTWRITEBYTECODE": "1"}
# CPU metric scoring dominates a single case while the GPU sits idle, so the thread
# count is a resource-compliance knob (AGENTS rule 6), not a detail. It is pinned
# explicitly so a case never inherits an environment the operator did not choose.
DEFAULT_CPU_THREADS = 2


def launch_environment(gpu_uuid, base=None, *, cpu_threads=DEFAULT_CPU_THREADS):
    if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or cpu_threads < 1:
        raise ValueError("cpu_threads must be a positive integer")
    env = dict(os.environ if base is None else base)
    env.update(OFFLINE_ENV)
    env["OMP_NUM_THREADS"] = str(cpu_threads)
    env["MKL_NUM_THREADS"] = str(cpu_threads)
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    return env


def spawn_process(command, *, env, log_path, cwd):
    """Start the run in its own session so cleanup can target exactly it."""
    stream = Path(log_path).open("w")
    try:
        process = subprocess.Popen([str(part) for part in command], cwd=str(cwd), env=env,
                                   stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    except BaseException:
        stream.close()
        raise
    return process, stream


def kill_process_group(process):
    """Kill only the child we started; never select victims by GPU."""
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        process.wait(timeout=60)
    except (subprocess.TimeoutExpired, ChildProcessError):
        pass


def own_process_memory_mib(root_pid, apps):
    """Sum memory of compute apps that belong to our child's process tree."""
    pids = {root_pid}
    try:
        import psutil
        pids.update(child.pid for child in psutil.Process(root_pid).children(recursive=True))
    except Exception:  # psutil missing or process already exited
        pass
    mine = [app.used_memory_mib for rows in apps.values() for app in rows if app.pid in pids]
    return sum(mine), sorted(pids & {app.pid for rows in apps.values() for app in rows})


def resource_report(samples, *, window_seconds=300.0, min_util_percent=25.0,
                    min_own_mib=24.0 * GiB, combined_fraction=2.0 / 3.0):
    """Post-hoc check of the scheduling rules; never kills anything.

    Rules from CLAUDE.md: a long single-card job should exceed 24 GiB and keep a
    5-minute sliding utilization above 25%; when it cannot, co-located processes
    may waive the memory rule only if combined occupancy exceeds 2/3.
    """
    usable = [row for row in samples if row.get("phase") == "run" and row.get("sampled")]
    if not usable:
        return {"available": False, "compliant": False,
                "reason": "no utilization samples captured during the run",
                "window_seconds": window_seconds}
    times = [row["timestamp_monotonic"] for row in usable]
    windows = []
    start = times[0]
    while start + window_seconds <= times[-1]:
        window = [row for row in usable if start <= row["timestamp_monotonic"] < start + window_seconds]
        values = [row["utilization_percent"] for row in window if row.get("utilization_percent") is not None]
        if values:
            windows.append({"start_offset_seconds": round(start - times[0], 1),
                            "samples": len(values), "mean_utilization_percent": sum(values) / len(values)})
        start += window_seconds
    max_own = max((row.get("own_memory_mib") or 0) for row in usable)
    max_combined = max((row.get("card_memory_used_mib") or 0) for row in usable)
    total = max((row.get("card_memory_total_mib") or 0) for row in usable)
    combined_ok = bool(total) and max_combined / total > combined_fraction
    memory_ok = max_own >= min_own_mib or combined_ok
    utilization_ok = bool(windows) and min(w["mean_utilization_percent"] for w in windows) > min_util_percent
    reasons = []
    if not windows:
        reasons.append(f"run shorter than one {window_seconds:.0f}s utilization window; "
                       "no sliding-window evidence")
    elif not utilization_ok:
        reasons.append(f"a 5-minute window fell to "
                       f"{min(w['mean_utilization_percent'] for w in windows):.1f}% <= {min_util_percent}%")
    if not memory_ok:
        reasons.append(f"own process peak {max_own / GiB:.1f} GiB < 24 GiB and combined "
                       f"{max_combined / GiB:.1f}/{total / GiB:.1f} GiB is not above 2/3")
    return {"available": True, "window_seconds": window_seconds, "windows": windows,
            "max_own_memory_mib": max_own, "max_card_memory_used_mib": max_combined,
            "card_memory_total_mib": total, "combined_fraction": round(combined_ok and max_combined / total or 0, 4),
            "utilization_ok": utilization_ok, "memory_ok": memory_ok,
            "compliant": utilization_ok and memory_ok, "reasons": reasons}


def sample_running(probe, gpu_uuid, root_pid, *, now=time.monotonic):
    """One post-launch observation of the card and of our own memory."""
    try:
        gpus = probe.gpus()
        apps = probe.apps()
    except GpuQueryError as error:
        return {"phase": "run", "timestamp_monotonic": now(), "sampled": False,
                "reason": str(error)}
    card = next((gpu for gpu in gpus if gpu.uuid == gpu_uuid), None)
    own_mib, own_pids = own_process_memory_mib(root_pid, apps)
    return {"phase": "run", "timestamp_monotonic": now(), "sampled": card is not None,
            "gpu_uuid": gpu_uuid, "own_memory_mib": own_mib, "own_pids": own_pids,
            "card_memory_used_mib": card.memory_used_mib if card else None,
            "card_memory_total_mib": card.memory_total_mib if card else None,
            "utilization_percent": card.utilization_percent if card else None,
            "compute_apps_on_card": len(apps.get(gpu_uuid, []))}


class RunningMonitor:
    """Background sampler; records, never acts. Disabled in CPU tests."""

    def __init__(self, probe, gpu_uuid, root_pid, sink, *, interval=30.0,
                 now=time.monotonic, sleep=time.sleep):
        self.probe, self.gpu_uuid, self.root_pid = probe, gpu_uuid, root_pid
        self.sink, self.interval, self.now, self.sleep = sink, interval, now, sleep
        self._stop = False

    def _loop(self):
        while not self._stop:
            self.sink(sample_running(self.probe, self.gpu_uuid, self.root_pid, now=self.now))
            self.sleep(self.interval)

    def start(self):
        import threading
        self._thread = threading.Thread(target=self._loop, name="gpu-monitor", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop = True
        thread = getattr(self, "_thread", None)
        if thread is not None:
            thread.join(timeout=self.interval + 5)


def append_jsonl(path, payload):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(payload, allow_nan=False) + "\n")
