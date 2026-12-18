"""CPU-only tests for the idle-GPU launcher; no real wait, GPU or model load."""
import io
import json
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from baseline.gpu_wait import (GpuQueryError, JobLock, NvidiaSmiProbe, invalid_device_settings,
                               parse_app_rows, parse_gpu_rows, resource_report,
                               wait_for_idle_card)
from baseline.media import write_frames
from baseline.reproduction import fingerprint

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/gpu/wait_for_gpu_and_run_reproduction.py"

GPU_A = "GPU-aaaaaaaa-1111-2222-3333-444444444444"
GPU_B = "GPU-bbbbbbbb-1111-2222-3333-444444444444"


def gpu_text(*rows):
    return "\n".join(rows) + "\n"


def row(index, uuid, used=0, total=49140, util=0):
    return f"{index}, {uuid}, {used}, {total}, {util}"


IDLE = (gpu_text(row(0, GPU_A)), "")
BUSY_A = (gpu_text(row(0, GPU_A, used=20000)), f"{GPU_A}, 4242, 20000\n")


class ScriptedProbe:
    """One observation per ``gpus()`` call; ``apps()`` belongs to that observation."""

    def __init__(self, states):
        self.states = list(states)
        self.calls = 0
        self.current = self.states[0]

    def gpus(self):
        self.current = self.states[min(self.calls, len(self.states) - 1)]
        self.calls += 1
        if isinstance(self.current, Exception):
            raise self.current
        return parse_gpu_rows(self.current[0])

    def apps(self):
        if isinstance(self.current, Exception):
            raise self.current
        return parse_app_rows(self.current[1])


class FakeClock:
    """Deterministic clock; sleeping advances time without touching the machine."""

    def __init__(self):
        self.t = 1000.0
        self.sleeps = []

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.t += seconds


def wait(probe, clock, **kwargs):
    kwargs.setdefault("poll", 10.0)
    kwargs.setdefault("idle_confirmations", 2)
    return wait_for_idle_card(probe, now=clock.now, sleep=clock.sleep, **kwargs)


# --- parsing ---------------------------------------------------------------

def test_parse_rejects_garbage_instead_of_assuming_idle():
    with pytest.raises(GpuQueryError):
        parse_gpu_rows("")
    with pytest.raises(GpuQueryError):
        parse_gpu_rows("0, GPU-a, lots, 49140, 3")
    with pytest.raises(GpuQueryError):
        parse_gpu_rows("0, not-a-uuid, 0, 49140, 3")
    with pytest.raises(GpuQueryError):
        parse_gpu_rows(row(0, GPU_A) + row(0, GPU_A))


def test_no_compute_process_line_means_no_processes():
    assert parse_app_rows("") == {}
    assert parse_app_rows("No running processes found\n") == {}
    apps = parse_app_rows(f"{GPU_A}, 7, 100 MiB\n{GPU_A}, 3, 2048\n")
    assert [app.pid for app in apps[GPU_A]] == [3, 7]


def test_probe_refuses_nonzero_exit_and_missing_binary():
    class Proc:
        returncode = 127
        stdout = ""
        stderr = "nvidia-smi: command not found\n"
    probe = NvidiaSmiProbe(runner=lambda *a, **k: Proc())
    with pytest.raises(GpuQueryError):
        probe.gpus()
    probe = NvidiaSmiProbe(runner=lambda *a, **k: (_ for _ in ()).throw(OSError("no such file")))
    with pytest.raises(GpuQueryError):
        probe.apps()


# --- waiting ---------------------------------------------------------------

def test_no_visible_card_is_a_query_error_not_idle():
    result = wait(ScriptedProbe([(gpu_text(), "")]), FakeClock())
    assert result["status"] == "query_error"


def test_query_failure_never_counts_as_idle():
    result = wait(ScriptedProbe([GpuQueryError("nvidia-smi timed out")]), FakeClock())
    assert result["status"] == "query_error"
    assert "timed out" in result["reason"]


def test_all_cards_occupied_waits_then_reports_resource_blockage():
    clock = FakeClock()
    samples = []
    result = wait(ScriptedProbe([BUSY_A]), clock, max_wait_seconds=100, on_sample=samples.append)
    assert result["status"] == "timeout"
    assert "resource blocked" in result["reason"]
    assert result["attempts"] >= 3 and len(clock.sleeps) >= 2
    assert all(sample["idle"] is False for sample in samples)
    assert all(sample["reason"] == "all_cards_busy" for sample in samples)


def test_two_confirmations_required_before_launch():
    for confirmations, expected_attempts in ((1, 1), (2, 2), (3, 3)):
        probe = ScriptedProbe([IDLE])
        result = wait(probe, FakeClock(), idle_confirmations=confirmations)
        assert result["status"] == "idle"
        assert result["attempts"] == expected_attempts
        assert result["idle_confirmations"] == confirmations


def test_card_taken_between_confirmation_and_launch_resets_wait():
    clock = FakeClock()
    samples = []
    probe = ScriptedProbe([IDLE, IDLE, BUSY_A])
    result = wait(probe, clock, max_wait_seconds=100, on_sample=samples.append)
    assert result["status"] == "timeout", "a card taken at the final check must not be launched on"
    final_checks = [s["final_check"] for s in samples if "final_check" in s]
    assert final_checks and final_checks[0]["ok"] is False
    assert "gained compute processes" in final_checks[0]["detail"]
    assert probe.calls > 3, "the gate must keep polling after the card was taken"


def test_uuid_filter_ignores_other_idle_cards():
    two_cards_busy_b = (gpu_text(row(0, GPU_A), row(1, GPU_B, used=1000)), f"{GPU_B}, 99, 1000\n")
    samples = []
    result = wait(ScriptedProbe([two_cards_busy_b]), FakeClock(), uuid=GPU_B,
                  max_wait_seconds=50, on_sample=samples.append)
    assert result["status"] == "timeout", "an idle card 0 must not satisfy a request for card 1"
    assert {sample["candidate_uuid"] for sample in samples} == {GPU_B}
    assert all(sample["reason"] == "requested_card_busy" for sample in samples)
    unknown = wait(ScriptedProbe([two_cards_busy_b]), FakeClock(), uuid="GPU-missing")
    assert unknown["status"] == "refused" and "not visible" in unknown["reason"]


def test_lowest_index_idle_card_is_selected_deterministically():
    both_idle = (gpu_text(row(0, GPU_A), row(1, GPU_B)), "")
    result = wait(ScriptedProbe([both_idle]), FakeClock())
    assert result["status"] == "idle" and result["uuid"] == GPU_A


def test_wait_rejects_invalid_parameters():
    probe = ScriptedProbe([IDLE])
    with pytest.raises(ValueError):
        wait_for_idle_card(probe, poll=0, idle_confirmations=2)
    with pytest.raises(ValueError):
        wait_for_idle_card(probe, poll=1, idle_confirmations=0)


# --- configuration and device pinning --------------------------------------

@pytest.mark.parametrize("config,offender", [
    ({"agents": {"assessor": {"device": "cuda:1"}}}, "agents.assessor.device"),
    ({"agents": {"assessor": {"device": "cuda:0"}}}, None),
    ({"agents": {"identifier": {"device": 1}}}, "agents.identifier.device"),
    ({"agents": {"identifier": {"device": "cuda"}}}, None),
    ({"toolbox": {"models": {"x": {"device": 2}}}}, "toolbox.models.x.device"),
])
def test_device_pinning_refuses_invisible_cuda_index(config, offender):
    problems = invalid_device_settings(config)
    if offender is None:
        assert problems == []
    else:
        assert [p["path"] for p in problems] == [offender]


def test_launch_environment_pins_uuid_by_value():
    from baseline.gpu_wait import launch_environment
    env = launch_environment(GPU_A, base={"CUDA_VISIBLE_DEVICES": "0,1,2", "PATH": "/bin"})
    assert env["CUDA_VISIBLE_DEVICES"] == GPU_A
    assert env["HF_HUB_OFFLINE"] == "1" and env["PATH"] == "/bin"


def test_cpu_threads_are_pinned_explicitly_and_validated():
    from baseline.gpu_wait import launch_environment
    env = launch_environment(GPU_A, base={"OMP_NUM_THREADS": "96", "MKL_NUM_THREADS": "96"})
    assert (env["OMP_NUM_THREADS"], env["MKL_NUM_THREADS"]) == ("2", "2"), \
        "an inherited thread count must not silently decide CPU metric runtime"
    wide = launch_environment(GPU_A, cpu_threads=16)
    assert (wide["OMP_NUM_THREADS"], wide["MKL_NUM_THREADS"]) == ("16", "16")
    for bad in (0, -1, True, 2.5):
        with pytest.raises(ValueError):
            launch_environment(GPU_A, cpu_threads=bad)


def test_launcher_records_and_forwards_cpu_threads(tmp_path, monkeypatch):
    module = _module()
    fixture = _fixture(tmp_path)
    _no_wait(monkeypatch, module)
    output = tmp_path / "run"
    seen = {}

    class FakeProcess:
        pid = 11
        returncode = 0

        def wait(self):
            return 0

    class FakeMonitor:
        def __init__(self, *a, **k):
            pass

        def start(self):
            return self

        def stop(self):
            pass

    def fake_spawn(command, *, env, log_path, cwd):
        seen["env"] = env
        return FakeProcess(), io.StringIO()

    monkeypatch.setattr(module, "NvidiaSmiProbe", lambda *a, **k: ScriptedProbe([IDLE]))
    monkeypatch.setattr(module, "RunningMonitor", FakeMonitor)
    monkeypatch.setattr(module, "spawn_process", fake_spawn)
    monkeypatch.setattr(sys, "argv", _argv(fixture, output, "--cpu-threads", "16"))
    assert module.main() == 0
    assert seen["env"]["OMP_NUM_THREADS"] == "16"
    launch = json.loads((output.parent / "run.launcher" / "launch.json").read_text())
    assert launch["cpu_policy"]["threads"] == 16


# --- resource accounting ---------------------------------------------------

def test_resource_report_without_windows_is_not_compliant():
    report = resource_report([])
    assert report["available"] is False and report["compliant"] is False
    short = [{"phase": "run", "sampled": True, "timestamp_monotonic": t, "utilization_percent": 90,
              "own_memory_mib": 30000, "card_memory_used_mib": 30000, "card_memory_total_mib": 49140}
             for t in (0, 60)]
    report = resource_report(short)
    assert report["utilization_ok"] is False and report["compliant"] is False
    assert "shorter than one" in report["reasons"][0]


def test_resource_report_requires_utilization_and_memory():
    good = [{"phase": "run", "sampled": True, "timestamp_monotonic": float(t),
             "utilization_percent": 800, "own_memory_mib": 30000,
             "card_memory_used_mib": 31000, "card_memory_total_mib": 49140} for t in range(0, 1200, 60)]
    report = resource_report(good)
    assert report["utilization_ok"] and report["memory_ok"] and report["compliant"]
    idle_gpu = [dict(row, utilization_percent=3) for row in good]
    assert resource_report(idle_gpu)["compliant"] is False
    low_mem = [dict(row, own_memory_mib=1000, card_memory_used_mib=30000) for row in good]
    assert resource_report(low_mem)["memory_ok"] is False
    waived = [dict(row, own_memory_mib=1000, card_memory_used_mib=40000) for row in good]
    assert resource_report(waived)["memory_ok"] is True, "combined >2/3 waives the 24 GiB rule"


# --- process ownership -----------------------------------------------------

def test_kill_process_group_only_kills_the_child_group():
    from baseline.gpu_wait import kill_process_group
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                             start_new_session=True)
    kill_process_group(child)
    assert child.poll() is not None


def test_lock_refuses_second_launcher_and_reclaims_stale_pid(tmp_path):
    path = tmp_path / "launcher.lock"
    first = JobLock(path).acquire()
    with pytest.raises(RuntimeError):
        JobLock(path, alive=lambda pid: True).acquire()
    first.release()
    path.write_text("999999\n")
    second = JobLock(path, alive=lambda pid: False).acquire()
    assert second.acquired
    second.release()
    assert not path.exists()


# --- CLI -------------------------------------------------------------------

def _module():
    spec = importlib.util.spec_from_file_location("wait_launcher", LAUNCHER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fixture(tmp_path, *, extra_config=None):
    frames = tmp_path / "frames"
    write_frames(frames, [np.zeros((8, 8, 3), np.uint8)] * 2, 24)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"cases": [{"id": "c1", "input": str(frames), "gt": str(frames)}]}))
    config = {
        "agents": {"identifier": {"type": "qwen_vl_local", "schema": "video8", "device": "cuda"},
                   "assessor": {"type": "internlm_local", "device": "cuda", "dtype": "bfloat16"},
                   "router": {"type": "offline", "execution_mode": "reflection",
                              "with_retrieval": False, "with_rollback": True, "with_reschedule": True}},
        "toolbox": {"image_tools": {"video_denoising": ["vrt_denoise"]}, "models": {}}}
    if extra_config:
        config["agents"].update(extra_config)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    snapshot = {"schema": 1, "weight_freeze": "full_sha256", "asset_inventory": [],
                "files": [fingerprint(path) for path in (manifest, config_path)]}
    snapshot_path = tmp_path / "snapshot.json"
    snapshot_path.write_text(json.dumps(snapshot))
    return {"manifest": manifest, "config": config_path, "snapshot": snapshot_path}


def _no_wait(monkeypatch, module):
    """Keep the production poll interval but never actually sleep."""
    clock = FakeClock()
    monkeypatch.setattr(module, "now", clock.now)
    monkeypatch.setattr(module, "sleep", clock.sleep)
    return clock


def _argv(fixture, output, *extra):
    return ["wait_for_gpu_and_run_reproduction.py",
            "--manifest", str(fixture["manifest"]), "--config", str(fixture["config"]),
            "--snapshot", str(fixture["snapshot"]), "--output", str(output), *extra]


def test_dry_run_prints_plan_and_touches_nothing(tmp_path, monkeypatch, capsys):
    module = _module()
    fixture = _fixture(tmp_path)
    monkeypatch.setattr(module, "NvidiaSmiProbe",
                        lambda *a, **k: pytest.fail("dry-run must not query the GPU"))
    output = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", _argv(fixture, output, "--dry-run"))
    assert module.main() == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "dry_run" and plan["training"] is False
    assert plan["quality_validated"] is False and plan["paper_comparable"] is False
    assert plan["gpu_policy"]["require_zero_compute_processes"] is True
    assert not output.exists() and not Path(str(output) + ".launcher").exists()


def test_invalid_snapshot_refuses_before_any_wait(tmp_path, monkeypatch):
    module = _module()
    fixture = _fixture(tmp_path)
    fixture["config"].write_text(fixture["config"].read_text() + "\n# drift\n")
    monkeypatch.setattr(module, "NvidiaSmiProbe",
                        lambda *a, **k: pytest.fail("must refuse before touching the GPU"))
    monkeypatch.setattr(sys, "argv", _argv(fixture, tmp_path / "run"))
    with pytest.raises(SystemExit) as error:
        module.main()
    assert "frozen assets changed" in str(error.value)


def test_existing_output_or_launcher_dir_refuses(tmp_path, monkeypatch):
    module = _module()
    fixture = _fixture(tmp_path)
    (tmp_path / "run").mkdir()
    monkeypatch.setattr(sys, "argv", _argv(fixture, tmp_path / "run"))
    with pytest.raises(SystemExit, match="output already exists"):
        module.main()
    (tmp_path / "run").rmdir()
    Path(str(tmp_path / "run") + ".launcher").mkdir()
    with pytest.raises(SystemExit, match="launcher directory already exists"):
        module.main()


def test_invisible_device_config_refuses(tmp_path, monkeypatch):
    module = _module()
    fixture = _fixture(tmp_path, extra_config={"assessor": {"device": "cuda:1"}})
    monkeypatch.setattr(sys, "argv", _argv(fixture, tmp_path / "run"))
    with pytest.raises(SystemExit, match="CUDA_VISIBLE_DEVICES"):
        module.main()


def test_timeout_writes_blockage_metadata_and_does_not_launch(tmp_path, monkeypatch, capsys):
    module = _module()
    fixture = _fixture(tmp_path)
    output = tmp_path / "run"
    monkeypatch.setattr(module, "NvidiaSmiProbe", lambda *a, **k: ScriptedProbe([BUSY_A]))
    clock = FakeClock()
    monkeypatch.setattr(module, "now", clock.now)
    monkeypatch.setattr(module, "sleep", clock.sleep)
    monkeypatch.setattr(sys, "argv", _argv(fixture, output, "--max-wait-seconds", "0",
                                           "--poll", "10"))
    assert module.main() == 3
    launch = json.loads((output.parent / "run.launcher" / "launch.json").read_text())
    assert launch["status"] == "timeout"
    assert launch["returncode" if "returncode" in launch else "status"] == "timeout"
    assert not output.exists(), "a blocked wait must not create the run output"


def test_interrupt_cleans_up_only_its_own_child(tmp_path, monkeypatch):
    module = _module()
    fixture = _fixture(tmp_path)
    _no_wait(monkeypatch, module)
    output = tmp_path / "run"
    killed = []

    class FakeProcess:
        pid = 4242

        def wait(self):
            raise KeyboardInterrupt

    fake_stream = io.StringIO()

    class FakeMonitor:
        def __init__(self, *a, **k):
            self.stopped = False

        def start(self):
            return self

        def stop(self):
            self.stopped = True

    monkeypatch.setattr(module, "NvidiaSmiProbe", lambda *a, **k: ScriptedProbe([IDLE]))
    monkeypatch.setattr(module, "RunningMonitor", FakeMonitor)
    monkeypatch.setattr(module, "spawn_process",
                        lambda *a, **k: (FakeProcess(), fake_stream))
    monkeypatch.setattr(module, "kill_process_group", lambda process: killed.append(process))
    monkeypatch.setattr(module, "resource_report", lambda *a, **k: {"compliant": None})
    monkeypatch.setattr(sys, "argv", _argv(fixture, output))
    assert module.main() == 130
    launch = json.loads((output.parent / "run.launcher" / "launch.json").read_text())
    assert launch["status"] == "interrupted" and launch["interrupted_by"] == "SIGINT"
    assert launch["child_pid"] == 4242 and launch["gpu_uuid"] == GPU_A
    assert [process.pid for process in killed] == [4242]
    assert fake_stream.closed


def test_launch_records_command_uuid_hash_and_exit_code(tmp_path, monkeypatch):
    module = _module()
    fixture = _fixture(tmp_path)
    _no_wait(monkeypatch, module)
    output = tmp_path / "run"
    seen = {}

    class FakeProcess:
        pid = 777
        returncode = 2

        def wait(self):
            return 2

    class FakeMonitor:
        def __init__(self, *a, **k):
            pass

        def start(self):
            return self

        def stop(self):
            pass

    def fake_spawn(command, *, env, log_path, cwd):
        seen["command"], seen["env"], seen["log"] = command, env, log_path
        return FakeProcess(), io.StringIO()

    monkeypatch.setattr(module, "NvidiaSmiProbe", lambda *a, **k: ScriptedProbe([IDLE]))
    monkeypatch.setattr(module, "RunningMonitor", FakeMonitor)
    monkeypatch.setattr(module, "spawn_process", fake_spawn)
    monkeypatch.setattr(sys, "argv", _argv(fixture, output, "--variants", "reflection"))
    assert module.main() == 2
    launch = json.loads((output.parent / "run.launcher" / "launch.json").read_text())
    assert launch["status"] == "finished" and launch["returncode"] == 2
    assert launch["gpu_uuid"] == GPU_A and seen["env"]["CUDA_VISIBLE_DEVICES"] == GPU_A
    assert launch["snapshot_sha256"] == fingerprint(fixture["snapshot"])["sha256"]
    assert any(str(part).endswith("scripts/run/run_experiments.py") for part in seen["command"])
    assert "--snapshot" in seen["command"]
    assert launch["effective_settings"]["router_type"] == "offline"
    assert launch["note_success"].startswith("exit code alone")


def test_gpu_samples_jsonl_is_append_only(tmp_path, monkeypatch):
    module = _module()
    fixture = _fixture(tmp_path)
    _no_wait(monkeypatch, module)
    output = tmp_path / "run"

    class FakeProcess:
        pid = 5

        def wait(self):
            return 0

    class FakeMonitor:
        def __init__(self, *a, **k):
            pass

        def start(self):
            return self

        def stop(self):
            pass

    monkeypatch.setattr(module, "NvidiaSmiProbe", lambda *a, **k: ScriptedProbe([IDLE]))
    monkeypatch.setattr(module, "RunningMonitor", FakeMonitor)
    monkeypatch.setattr(module, "spawn_process", lambda *a, **k: (FakeProcess(), io.StringIO()))
    monkeypatch.setattr(sys, "argv", _argv(fixture, output))
    assert module.main() == 0
    lines = [json.loads(line) for line in
             (output.parent / "run.launcher" / "gpu_samples.jsonl").read_text().splitlines()]
    assert lines and all({"timestamp_monotonic", "gpus", "compute_apps"} <= set(row) for row in lines)
    assert lines[-1]["idle"] is True
