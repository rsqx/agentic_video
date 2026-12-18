"""Wait for a completely idle GPU, then run the standard system test on it.

The wait is read-only: no CUDA context, no model is loaded and no memory is
allocated until a card has shown zero compute processes for
``--idle-confirmations`` consecutive polls *and* a fresh re-check immediately
before launch. A card taken by someone else in between sends the launcher back
to waiting; there is no cross-user reservation, so a small race remains.

Before waiting, ``run_standard_tests.py preflight`` must pass. It hashes the
checkpoints, the benchmark config and the ``gt_composite_v1`` dataset, so a run
cannot start from a dataset or model set that would make its own result invalid.

Commands (run from the project root):

    # plan only: preflight, no wait, no launch
    /data1/rrj/conda_envs/agentic_video/bin/python -B \
      scripts/gpu/wait_for_gpu_and_run_standard_system.py --dry-run

    # smoke: 4 cases, then stop (the default)
    /data1/rrj/conda_envs/agentic_video/bin/python -B \
      scripts/gpu/wait_for_gpu_and_run_standard_system.py \
      --output experiments/benchmark/system/smoke-gtc --max-cases 4

    # formal: 80 cases / 24 sources, needs >30 min on one card
    /data1/rrj/conda_envs/agentic_video/bin/python -B \
      scripts/gpu/wait_for_gpu_and_run_standard_system.py --formal \
      --output experiments/benchmark/system/gt-composite-v1
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from baseline.gpu_wait import (DEFAULT_CPU_THREADS, GpuQueryError, JobLock, NvidiaSmiProbe,
                               RunningMonitor, append_jsonl, launch_environment, kill_process_group,
                               resource_report, spawn_process, wait_for_idle_card)

DEFAULT_CONFIG = ROOT / "configs/benchmark_standard.yaml"
EXIT_BLOCKED = 3       # resource blockage / query failure / failed preflight: never success
POLL = 60.0            # seconds between idle checks
now = time.monotonic   # injected clock in tests
sleep = time.sleep
run_process = __import__("subprocess").run


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, payload):
    path = Path(path)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str))
    tmp.replace(path)


def build_command(args):
    """The exact suite command, without the card pin (the env carries that)."""
    command = [sys.executable, "-u", "-B", str(ROOT / "scripts/run/run_standard_tests.py"),
               "--config", str(Path(args.config).resolve()), "system",
               "--output", str(Path(args.output).resolve()), "--device", "cuda"]
    if args.formal:
        command.append("--formal")
    else:
        command += ["--max-cases", str(args.max_cases)]
    if args.case_order:
        command += ["--case-order", args.case_order]
    return command


def run_preflight(args, log_path):
    """Hash assets and audit the dataset before any waiting begins."""
    command = [sys.executable, "-B", str(ROOT / "scripts/run/run_standard_tests.py"),
               "--config", str(Path(args.config).resolve()), "preflight"]
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("OMP_NUM_THREADS", str(args.cpu_threads))
    env.setdefault("MKL_NUM_THREADS", str(args.cpu_threads))
    proc = run_process(command, cwd=str(ROOT), env=env, capture_output=True, text=True)
    log_path.write_text((proc.stdout or "") + "\n--- stderr ---\n" + (proc.stderr or ""))
    report = None
    try:
        report = json.loads(proc.stdout)
    except (json.JSONDecodeError, TypeError):
        report = None
    ok = proc.returncode == 0 and isinstance(report, dict) and report.get("ok")
    return {"ok": bool(ok), "returncode": proc.returncode, "log": str(log_path),
            "formal_test_allowed": (report or {}).get("formal_test_allowed"),
            "errors": (report or {}).get("errors"), "warnings": (report or {}).get("warnings")}


def summarise_run(output):
    """Counts from the finished run; never claims quality from the exit code."""
    output = Path(output)
    summary = {"output": str(output)}
    metrics_path = output / "metrics.json"
    if not metrics_path.is_file():
        summary["metrics"] = None
        return summary
    metrics = json.loads(metrics_path.read_text())
    execution = metrics.get("execution") or {}
    summary["metrics"] = {
        "attempted": execution.get("attempted"),
        "valid_output_cases": execution.get("valid_output_cases"),
        "protocol_violations": execution.get("protocol_violations"),
        "errors": execution.get("errors"),
        "error_types": execution.get("error_types"),
        "main_cases": (metrics.get("main") or {}).get("cases"),
        "psnr_delta": ((metrics.get("main") or {}).get("psnr") or {}).get("delta_mean"),
    }
    return summary


def _progress_writer(launch, launch_path, samples_path, every=10):
    """Append each sample and refresh launch.json now and then while waiting."""
    state = {"n": 0}

    def on_sample(sample):
        append_jsonl(samples_path, sample)
        state["n"] += 1
        if state["n"] % every == 0:
            launch["waiting_samples"] = state["n"]
            launch["last_wait_reason"] = sample.get("reason")
            launch["last_wait_gpus"] = [
                {"index": gpu["index"], "memory_used_gib": gpu["memory_used_gib"],
                 "utilization_percent": gpu["utilization_percent"]}
                for gpu in sample.get("gpus", [])]
            write_json(launch_path, launch)

    return on_sample


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "experiments/benchmark/system/smoke-gtc")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--formal", action="store_true",
                        help="run every case instead of a --max-cases smoke subset")
    parser.add_argument("--max-cases", type=int, default=None,
                        help="smoke subset size (default 4); refused with --formal")
    parser.add_argument("--case-order", choices=["manifest", "composites_first", "stratified"],
                        help="order cases before a --max-cases truncation "
                             "(default: the benchmark config's dataset.case_order)")
    parser.add_argument("--poll", type=float, default=POLL)
    parser.add_argument("--idle-confirmations", type=int, default=2)
    parser.add_argument("--gpu-uuid", help="restrict to one card; default is lowest-index idle")
    parser.add_argument("--max-wait-seconds", type=float, default=48 * 3600,
                        help="give up (blockage, exit 3) after this long; default 48 h")
    parser.add_argument("--launcher-dir", type=Path,
                        help="records and GPU samples; defaults to '<output>.launcher'")
    parser.add_argument("--monitor-interval", type=float, default=30.0)
    parser.add_argument("--cpu-threads", type=int, default=max(DEFAULT_CPU_THREADS, 4))
    parser.add_argument("--dry-run", action="store_true",
                        help="preflight only; do not wait for a card or launch")
    args = parser.parse_args(argv)

    if args.formal and args.max_cases is not None:
        parser.error("--formal cannot be combined with --max-cases")
    if args.max_cases is not None and args.max_cases < 1:
        parser.error("--max-cases must be positive")
    if args.max_cases is None:
        args.max_cases = 4  # smoke is the safe default; a formal run must say so
    if not math.isfinite(args.poll) or args.poll <= 0:
        parser.error("--poll must be positive")
    if args.idle_confirmations < 1 or args.cpu_threads < 1:
        parser.error("--idle-confirmations and --cpu-threads must be at least 1")
    if args.max_wait_seconds is not None and (not math.isfinite(args.max_wait_seconds)
                                              or args.max_wait_seconds < 0):
        parser.error("--max-wait-seconds must be nonnegative")
    if args.gpu_uuid is not None and not args.gpu_uuid.startswith("GPU-"):
        parser.error("--gpu-uuid must be a full nvidia-smi UUID such as GPU-xxxx, not an index")

    output = Path(args.output).resolve()
    launcher = Path(args.launcher_dir).resolve() if args.launcher_dir \
        else Path(str(output) + ".launcher")
    if output.exists():
        raise SystemExit(f"Refusing to launch: output already exists: {output}")
    if launcher.exists():
        raise SystemExit(f"Refusing to launch: launcher directory already exists: {launcher}")

    command = build_command(args)
    mode = "formal" if args.formal else "smoke"
    plan = {
        "action": "wait_for_idle_gpu_then_run_standard_system",
        "training": False,
        "mode": mode,
        "config": str(Path(args.config).resolve()),
        "command": command,
        "output": str(output),
        "launcher_dir": str(launcher),
        "gpu_policy": {"requested_uuid": args.gpu_uuid, "poll_seconds": args.poll,
                       "idle_confirmations": args.idle_confirmations,
                       "require_zero_compute_processes": True,
                       "device_pin": "CUDA_VISIBLE_DEVICES=<uuid>",
                       "reservation": "none; cross-user race cannot be eliminated",
                       "max_wait_seconds": args.max_wait_seconds},
        "cpu_policy": {"threads": args.cpu_threads,
                       "note": "metric scoring dominates wall clock on CPU"},
    }

    if args.dry_run:
        # Preflight is the only expensive thing here; it touches no GPU.
        scratch = Path("/tmp") / f"gtc-system-plan-{os.getpid()}.log"
        plan["preflight"] = run_preflight(args, scratch)
        plan["status"] = "dry_run"
        print(json.dumps(plan, indent=2, default=str))
        return 0 if plan["preflight"]["ok"] else EXIT_BLOCKED

    launcher.mkdir(parents=True, exist_ok=False)
    samples_path = launcher / "gpu_samples.jsonl"
    log_path = launcher / "run.log"
    preflight_path = launcher / "preflight.log"
    launch_path = launcher / "launch.json"
    launch = {**plan, "status": "preflight", "launcher_pid": os.getpid(),
              "created_at": utc_now(), "samples": str(samples_path), "log": str(log_path)}
    write_json(launch_path, launch)

    preflight = run_preflight(args, preflight_path)
    launch["preflight"] = preflight
    if not preflight["ok"]:
        launch.update(status="preflight_failed", finished_at=utc_now())
        write_json(launch_path, launch)
        # A failed preflight proves the run would be invalid; it is not a GPU
        # problem, so the launcher directory is removed and the operator sees
        # a refusal rather than a stale "waiting" record.
        print(json.dumps({"status": "preflight_failed", "preflight": preflight}, indent=2))
        return EXIT_BLOCKED

    # From here the launcher is only polling the GPU; recording "waiting" keeps a
    # long wait distinguishable from a stuck preflight when someone reads the file.
    launch["status"] = "waiting"
    write_json(launch_path, launch)

    monitor = None
    process = None
    with JobLock(launcher / "launcher.lock"):
        probe = NvidiaSmiProbe()
        on_sample = _progress_writer(launch, launch_path, samples_path)
        try:
            decision = wait_for_idle_card(
                probe, uuid=args.gpu_uuid, poll=args.poll,
                idle_confirmations=args.idle_confirmations,
                max_wait_seconds=args.max_wait_seconds, now=now, sleep=sleep,
                on_sample=on_sample)
        except GpuQueryError as error:
            launch.update(status="refused_query_error", reason=str(error), finished_at=utc_now())
            write_json(launch_path, launch)
            print(json.dumps({"status": "refused_query_error", "reason": str(error)}))
            return EXIT_BLOCKED
        if decision["status"] != "idle":
            launch.update(status=decision["status"], reason=decision.get("reason"),
                          attempts=decision.get("attempts"), finished_at=utc_now())
            write_json(launch_path, launch)
            print(json.dumps({"status": decision["status"],
                              "reason": decision.get("reason")}, indent=2))
            return EXIT_BLOCKED

        gpu_uuid = decision["uuid"]
        launch.update(status="launching", gpu_uuid=gpu_uuid, gpu_index=decision["index"],
                      wait_samples=decision["attempts"], launched_at=utc_now())
        write_json(launch_path, launch)
        env = launch_environment(gpu_uuid, cpu_threads=args.cpu_threads)
        started = now()
        try:
            process, stream = spawn_process(command, env=env, log_path=log_path, cwd=ROOT)
        except OSError as error:
            launch.update(status="spawn_error", reason=str(error), finished_at=utc_now())
            write_json(launch_path, launch)
            return EXIT_BLOCKED
        launch.update(status="running", child_pid=process.pid)
        write_json(launch_path, launch)
        monitor = RunningMonitor(probe, gpu_uuid, process.pid,
                                 lambda sample: append_jsonl(samples_path, sample),
                                 interval=args.monitor_interval).start()
        interrupted = None
        try:
            returncode = process.wait()
        except KeyboardInterrupt:
            interrupted = "SIGINT"
            kill_process_group(process)  # own child group only
            returncode = None
        finally:
            monitor.stop()
            stream.close()
        elapsed = now() - started
        samples = [json.loads(line) for line in samples_path.read_text().splitlines()
                   if line.strip()]
        report = resource_report(samples)
        result = summarise_run(output)
        launch.update(status="interrupted" if interrupted else "finished",
                      interrupted_by=interrupted, returncode=returncode,
                      elapsed_seconds=round(elapsed, 2), finished_at=utc_now(),
                      resource_report=report, run=result,
                      note_success="exit code alone is not quality or coverage evidence; "
                                   "read report.md and metrics.json in the run directory")
        write_json(launch_path, launch)
        print(json.dumps({"status": launch["status"], "mode": mode, "gpu_uuid": gpu_uuid,
                          "returncode": returncode, "elapsed_seconds": round(elapsed, 2),
                          "resource_compliant": report.get("compliant"),
                          "run": result, "launch": str(launch_path)}, indent=2))
        if interrupted:
            return 130
        return 0 if returncode == 0 else (returncode or 1)


if __name__ == "__main__":
    raise SystemExit(main())
