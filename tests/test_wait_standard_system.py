"""CPU-only tests for the idle-GPU standard-system launcher.

Nothing here waits for a real card, allocates GPU memory or runs the suite.
"""
import importlib.util
import io
import json
from pathlib import Path

import pytest

from baseline.gpu_wait import parse_app_rows, parse_gpu_rows

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/gpu/wait_for_gpu_and_run_standard_system.py"

GPU_A = "GPU-aaaaaaaa-1111-2222-3333-444444444444"
GPU_B = "GPU-bbbbbbbb-1111-2222-3333-444444444444"


def gpu_text(*rows):
    return "\n".join(rows) + "\n"


def row(index, uuid, used=0, total=49140, util=0):
    return f"{index}, {uuid}, {used}, {total}, {util}"


IDLE = (gpu_text(row(0, GPU_B, used=100), row(1, GPU_A)), "")
BUSY = (gpu_text(row(0, GPU_A, used=20000)), f"{GPU_A}, 4242, 20000\n")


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
    def __init__(self):
        self.t = 1000.0
        self.sleeps = []

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.t += seconds


def _module():
    spec = importlib.util.spec_from_file_location("wait_standard_system", LAUNCHER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _no_wait(monkeypatch, module):
    clock = FakeClock()
    monkeypatch.setattr(module, "now", clock.now)
    monkeypatch.setattr(module, "sleep", clock.sleep)
    return clock


def _preflight_ok(monkeypatch, module, *, ok=True):
    def fake(args, log_path):
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text("{}")
        return {"ok": ok, "returncode": 0 if ok else 2, "log": str(log_path),
                "formal_test_allowed": ok,
                "errors": [] if ok else ["no_gt_dataset"], "warnings": []}
    monkeypatch.setattr(module, "run_preflight", fake)


def _orphan_process(module, monkeypatch, returncode=0):
    """Stub child + monitor so a launch test never runs the real suite."""
    seen = {}

    class FakeProcess:
        pid = 4242

        def wait(self):
            return returncode

    class FakeMonitor:
        def __init__(self, *a, **k):
            pass

        def start(self):
            return self

        def stop(self):
            pass

    def fake_spawn(command, *, env, log_path, cwd):
        seen["command"], seen["env"], seen["log"] = command, env, log_path
        Path(log_path).write_text("")
        return FakeProcess(), io.StringIO()

    monkeypatch.setattr(module, "NvidiaSmiProbe", lambda *a, **k: ScriptedProbe([IDLE]))
    monkeypatch.setattr(module, "RunningMonitor", FakeMonitor)
    monkeypatch.setattr(module, "spawn_process", fake_spawn)
    monkeypatch.setattr(module, "resource_report", lambda *a, **k: {"compliant": None})
    return seen


def test_dry_run_runs_preflight_only_and_touches_no_gpu(tmp_path, monkeypatch, capsys):
    module = _module()
    _preflight_ok(monkeypatch, module)
    monkeypatch.setattr(module, "NvidiaSmiProbe",
                        lambda *a, **k: pytest.fail("dry-run must not query the GPU"))
    output = tmp_path / "run"
    assert module.main(["--dry-run", "--output", str(output)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "dry_run"
    assert plan["training"] is False
    assert plan["preflight"]["ok"] is True
    assert plan["gpu_policy"]["require_zero_compute_processes"] is True
    assert not output.exists() and not Path(str(output) + ".launcher").exists()
    assert plan["command"][-2:] == ["--max-cases", "4"]


def test_failed_preflight_refuses_before_any_wait(tmp_path, monkeypatch, capsys):
    module = _module()
    _preflight_ok(monkeypatch, module, ok=False)
    monkeypatch.setattr(module, "NvidiaSmiProbe",
                        lambda *a, **k: pytest.fail("must refuse before touching the GPU"))
    output = tmp_path / "run"
    assert module.main(["--output", str(output)]) == 3
    launch = json.loads(Path(str(output) + ".launcher").joinpath("launch.json").read_text())
    assert launch["status"] == "preflight_failed"
    assert not output.exists()


def test_all_cards_busy_times_out_without_launching(tmp_path, monkeypatch, capsys):
    module = _module()
    _preflight_ok(monkeypatch, module)
    _no_wait(monkeypatch, module)
    monkeypatch.setattr(module, "NvidiaSmiProbe", lambda *a, **k: ScriptedProbe([BUSY]))
    output = tmp_path / "run"
    assert module.main(["--output", str(output), "--max-wait-seconds", "0",
                        "--poll", "60"]) == 3
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "timeout"
    launch = json.loads(Path(str(output) + ".launcher").joinpath("launch.json").read_text())
    assert launch["status"] == "timeout"
    assert not output.exists(), "a blocked wait must not create the run output"


def test_launch_pins_idle_card_and_forwards_formal_flag(tmp_path, monkeypatch, capsys):
    module = _module()
    _preflight_ok(monkeypatch, module)
    _no_wait(monkeypatch, module)
    seen = _orphan_process(module, monkeypatch)
    output = tmp_path / "run"
    assert module.main(["--formal", "--output", str(output)]) == 0
    launch = json.loads(Path(str(output) + ".launcher").joinpath("launch.json").read_text())
    # Card 0 is idle (it shows memory use from a non-compute process but no
    # compute app); the lower index wins over card 1.
    assert launch["gpu_uuid"] == GPU_B and launch["gpu_index"] == 0
    assert seen["env"]["CUDA_VISIBLE_DEVICES"] == GPU_B
    assert launch["status"] == "finished" and launch["mode"] == "formal"
    assert "--formal" in seen["command"] and "--max-cases" not in seen["command"]
    assert "system" in seen["command"] and "--device" in seen["command"]
    assert launch["note_success"].startswith("exit code alone")
    samples = Path(str(output) + ".launcher").joinpath("gpu_samples.jsonl")
    assert samples.is_file()


def test_existing_output_or_launcher_refuses(tmp_path, monkeypatch):
    module = _module()
    _preflight_ok(monkeypatch, module)
    (tmp_path / "run").mkdir()
    with pytest.raises(SystemExit, match="output already exists"):
        module.main(["--output", str(tmp_path / "run")])
    (tmp_path / "run").rmdir()
    Path(str(tmp_path / "run") + ".launcher").mkdir()
    with pytest.raises(SystemExit, match="launcher directory already exists"):
        module.main(["--output", str(tmp_path / "run")])


def test_interrupt_kills_only_its_own_child(tmp_path, monkeypatch, capsys):
    module = _module()
    _preflight_ok(monkeypatch, module)
    _no_wait(monkeypatch, module)
    killed = []

    class FakeProcess:
        pid = 4242

        def wait(self):
            raise KeyboardInterrupt

    class FakeMonitor:
        def __init__(self, *a, **k):
            pass

        def start(self):
            return self

        def stop(self):
            pass

    fake_stream = io.StringIO()

    def fake_spawn(command, *, env, log_path, cwd):
        Path(log_path).write_text("")
        return FakeProcess(), fake_stream

    monkeypatch.setattr(module, "NvidiaSmiProbe", lambda *a, **k: ScriptedProbe([IDLE]))
    monkeypatch.setattr(module, "RunningMonitor", FakeMonitor)
    monkeypatch.setattr(module, "spawn_process", fake_spawn)
    monkeypatch.setattr(module, "kill_process_group", lambda process: killed.append(process))
    output = tmp_path / "run"
    assert module.main(["--output", str(output)]) == 130
    launch = json.loads(Path(str(output) + ".launcher").joinpath("launch.json").read_text())
    assert launch["status"] == "interrupted" and launch["interrupted_by"] == "SIGINT"
    assert [process.pid for process in killed] == [4242]
    assert fake_stream.closed
