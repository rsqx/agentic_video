"""Wait for a completely idle GPU, then launch a non-training reproduction run.

This entry point never trains, never downloads and never allocates GPU memory
while waiting. It verifies the frozen snapshot first, waits for a card with no
compute processes, re-checks immediately before launch, pins the card by UUID and
then execs the existing batch entry point in a child process group.

Metadata lives in a launcher directory *next to* the run output so that
``run_experiments.py`` still creates its own output directory exactly once.

Commands (run from the project root):

    # plan only, no model, no GPU touch
    PYTHONDONTWRITEBYTECODE=1 /data1/rrj/conda_envs/agentic_video/bin/python -B \
      scripts/gpu/wait_for_gpu_and_run_reproduction.py \
      --manifest experiments/reproduction/p0-20261028-final/manifest.json \
      --config experiments/reproduction/p0-20261028-final/config.yaml \
      --snapshot experiments/reproduction/p0-20261028-final/snapshot.json \
      --output experiments/reproduction/p1-20261028 --variants reflection --dry-run

    # wait and launch
    ... --output experiments/reproduction/p1-20261028 --variants reflection \
      --poll 30 --idle-confirmations 2 --timeout 1800
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import yaml

from baseline.experiments import ABLATIONS, load_manifest
from baseline.gpu_wait import (DEFAULT_CPU_THREADS, GpuQueryError, JobLock, NvidiaSmiProbe,
                               RunningMonitor, append_jsonl, invalid_device_settings,
                               launch_environment, kill_process_group, resource_report,
                               spawn_process, wait_for_idle_card)
from baseline.reproduction import fingerprint, verify

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = 1
# Injected clock/sleep so CPU tests never actually wait; production uses the real ones.
now = time.monotonic
sleep = time.sleep
EXIT_BLOCKED = 3   # resource blockage / query failure: never a successful run


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def build_command(args, manifest, config, snapshot):
    command = [sys.executable, "-u", "-B", str(ROOT / "scripts/run/run_experiments.py"),
               "--manifest", str(manifest), "--config", str(config), "--snapshot", str(snapshot),
               "--output", str(args.output), "--variants", *args.variants,
               "--device", args.device, "--alignment", args.alignment,
               "--sample-stride", str(args.sample_stride), "--seed", str(args.seed),
               "--timeout", str(args.timeout)]
    for flag, value in (("--assessor-config", args.assessor_config),
                        ("--identifier-config", args.identifier_config),
                        ("--llm", args.llm), ("--max-rounds", args.max_rounds),
                        ("--max-samples", args.max_samples)):
        if value is not None:
            command += [flag, str(value)]
    if args.offline_router:
        command.append("--offline-router")
    if args.tools:
        command += ["--tools", *args.tools]
    return command


def effective_settings(config, args):
    """Fingerprint of what will actually run, including CLI overlays."""
    agents = config["agents"]
    overlay = {"variants": args.variants, "assessor_config": str(args.assessor_config or ""),
               "identifier_config": str(args.identifier_config or ""), "llm": args.llm or "",
               "offline_router": bool(args.offline_router), "tools": args.tools,
               "max_rounds": args.max_rounds, "max_samples": args.max_samples,
               "device": args.device, "alignment": args.alignment,
               "sample_stride": args.sample_stride, "seed": args.seed, "timeout": args.timeout}
    return {"identifier_type": agents["identifier"].get("type"),
            "identifier_schema": agents["identifier"].get("schema"),
            "identifier_lora": agents["identifier"].get("lora_path"),
            "assessor_type": agents["assessor"].get("type"),
            "assessor_lora": agents["assessor"].get("lora_path"),
            "assessor_dtype": agents["assessor"].get("dtype"),
            "router_type": agents["router"].get("type"),
            "router_flags": {k: agents["router"].get(k) for k in
                             ("execution_mode", "with_retrieval", "with_rollback", "with_reschedule")},
            "candidate_counts": {task: len(names) for task, names in
                                 config["toolbox"]["image_tools"].items()},
            "overlay": overlay,
            "overlay_sha256": fingerprint_text(json.dumps(overlay, sort_keys=True,
                                                          default=str))}


def fingerprint_text(text):
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def write_json(path, payload):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str))
    tmp.replace(path)


def preflight(args, parser):
    """Everything that can refuse before any waiting happens."""
    snapshot_path = Path(args.snapshot).resolve()
    if not snapshot_path.is_file():
        parser.error(f"Snapshot not found: {snapshot_path}")
    snapshot = json.loads(snapshot_path.read_text())
    verified = verify(snapshot)
    if not verified["ok"]:
        raise SystemExit(f"Refusing to launch: frozen assets changed or missing: "
                         f"{verified['changed_or_missing'][:10]}")
    frozen = {row["path"] for row in snapshot["files"]}
    manifest = Path(args.manifest).resolve()
    config = Path(args.config).resolve()
    outside = [str(p) for p in (manifest, config) if str(p) not in frozen]
    if outside:
        raise SystemExit(f"Refusing to launch: manifest/config are not part of the snapshot: {outside}")
    output = Path(args.output).resolve()
    if output.exists():
        raise SystemExit(f"Refusing to launch: output already exists: {output}")
    launcher = Path(args.launcher_dir).resolve() if args.launcher_dir else Path(str(output) + ".launcher")
    if launcher.exists():
        raise SystemExit(f"Refusing to launch: launcher directory already exists: {launcher}")
    cfg = yaml.safe_load(config.read_text())
    problems = invalid_device_settings(cfg)
    if problems:
        raise SystemExit("Refusing to launch: config targets a device that will not be visible "
                         f"under a single-card CUDA_VISIBLE_DEVICES: {problems}")
    if args.gpu_uuid is not None and not args.gpu_uuid.startswith("GPU-"):
        parser.error("--gpu-uuid must be a full nvidia-smi UUID such as GPU-xxxx, not an index")
    rows = load_manifest(manifest)
    return {"snapshot_path": snapshot_path, "snapshot": snapshot,
            "snapshot_sha256": fingerprint(snapshot_path)["sha256"],
            "manifest": manifest, "manifest_sha256": fingerprint(manifest)["sha256"],
            "config": config, "config_sha256": fingerprint(config)["sha256"],
            "output": output, "launcher": launcher, "rows": rows,
            "settings": effective_settings(cfg, args)}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--variants", nargs="+", choices=sorted(ABLATIONS), default=["reflection"])
    p.add_argument("--poll", type=float, default=30.0, help="Seconds between idle checks")
    p.add_argument("--idle-confirmations", type=int, default=2,
                   help="Consecutive idle observations required before launch")
    p.add_argument("--gpu-uuid", help="Restrict to this card; default is lowest-index idle card")
    p.add_argument("--max-wait-seconds", type=float, default=None,
                   help="Give up (resource blockage, exit 3) after this long; default wait forever")
    p.add_argument("--launcher-dir", type=Path,
                   help="Where launch.json and GPU samples go; defaults to '<output>.launcher'")
    p.add_argument("--dry-run", action="store_true", help="Show the plan only; no wait, no launch")
    p.add_argument("--assessor-config", type=Path)
    p.add_argument("--identifier-config", type=Path)
    p.add_argument("--llm")
    p.add_argument("--offline-router", action="store_true")
    p.add_argument("--tools", nargs="+")
    p.add_argument("--max-rounds", type=int)
    p.add_argument("--max-samples", type=int)
    p.add_argument("--device", default="cpu", help="Metric device only")
    p.add_argument("--alignment", choices=["strict", "resize_output_to_gt"], default="strict")
    p.add_argument("--sample-stride", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timeout", type=float, default=1800.0, help="Per-case pipeline timeout")
    p.add_argument("--monitor-interval", type=float, default=30.0,
                   help="Seconds between GPU utilization samples while running")
    p.add_argument("--cpu-threads", type=int, default=DEFAULT_CPU_THREADS,
                   help="OMP/MKL threads for CPU metric scoring; default %(default)s")
    args = p.parse_args()

    if not math.isfinite(args.poll) or args.poll <= 0:
        p.error("--poll must be positive")
    if args.idle_confirmations < 1:
        p.error("--idle-confirmations must be at least 1")
    if args.max_wait_seconds is not None and (not math.isfinite(args.max_wait_seconds)
                                              or args.max_wait_seconds < 0):
        p.error("--max-wait-seconds must be nonnegative")
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.sample_stride < 1:
        p.error("--timeout/--sample-stride must be positive")
    if args.max_samples is not None and args.max_samples < 1:
        p.error("--max-samples must be positive")
    if len(set(args.variants)) != len(args.variants):
        p.error("--variants must be unique")
    if args.cpu_threads < 1:
        p.error("--cpu-threads must be positive")

    state = preflight(args, p)
    command = build_command(args, state["manifest"], state["config"], state["snapshot_path"])
    plan = {
        "schema_version": SCHEMA_VERSION,
        "action": "launch_non_training_reproduction",
        "training": False,
        "quality_validated": False,
        "paper_comparable": False,
        "snapshot": str(state["snapshot_path"]), "snapshot_sha256": state["snapshot_sha256"],
        "snapshot_weight_freeze": state["snapshot"]["weight_freeze"],
        "manifest": str(state["manifest"]), "manifest_sha256": state["manifest_sha256"],
        "config": str(state["config"]), "config_sha256": state["config_sha256"],
        "cases": len(state["rows"]), "variants": args.variants,
        "subset": args.max_samples is not None, "tools_reduced": bool(args.tools),
        "output": str(state["output"]), "launcher_dir": str(state["launcher"]),
        "command": command, "effective_settings": state["settings"],
        "cpu_policy": {"threads": args.cpu_threads,
                       "note": "CPU metric scoring dominates wall clock; threads are recorded "
                               "because they change runtime and GPU idle share"},
        "gpu_policy": {"requested_uuid": args.gpu_uuid, "poll_seconds": args.poll,
                       "idle_confirmations": args.idle_confirmations,
                       "require_zero_compute_processes": True,
                       "reservation": "none; cross-user race cannot be eliminated",
                       "device_pin": "CUDA_VISIBLE_DEVICES=<uuid>",
                       "max_wait_seconds": args.max_wait_seconds},
        "note": "Snapshot verification runs before any idle check; a timeout is resource "
                "blockage, not success. No model is loaded while waiting.",
    }
    if args.dry_run:
        plan["status"] = "dry_run"
        print(json.dumps(plan, indent=2, default=str))
        return 0

    launcher = state["launcher"]
    launcher.mkdir(parents=True, exist_ok=False)
    samples_path = launcher / "gpu_samples.jsonl"
    log_path = launcher / "run.log"
    launch_path = launcher / "launch.json"
    launch = {**plan, "status": "waiting", "launcher_pid": os.getpid(),
              "created_at": utc_now(), "samples": str(samples_path), "log": str(log_path)}
    write_json(launch_path, launch)

    monitor = None
    process = None
    with JobLock(launcher / "launcher.lock"):
        probe = NvidiaSmiProbe()
        try:
            decision = wait_for_idle_card(
                probe, uuid=args.gpu_uuid, poll=args.poll,
                idle_confirmations=args.idle_confirmations,
                max_wait_seconds=args.max_wait_seconds, now=now, sleep=sleep,
                on_sample=lambda sample: append_jsonl(samples_path, sample))
        except GpuQueryError as error:
            launch.update(status="refused_query_error", reason=str(error), finished_at=utc_now())
            write_json(launch_path, launch)
            print(f"Refusing to launch: cannot trust nvidia-smi: {error}", file=sys.stderr)
            return EXIT_BLOCKED
        if decision["status"] != "idle":
            launch.update(status=decision["status"], reason=decision.get("reason"),
                          attempts=decision.get("attempts"), finished_at=utc_now())
            write_json(launch_path, launch)
            print(f"No launch: {decision['status']}: {decision.get('reason')}", file=sys.stderr)
            return EXIT_BLOCKED

        gpu_uuid = decision["uuid"]
        launch.update(status="launching", gpu_uuid=gpu_uuid, gpu_index=decision["index"],
                      idle_confirmations_observed=decision["attempts"],
                      launched_at=utc_now())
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
            kill_process_group(process)  # own child group only; never selected by GPU
            returncode = None
        finally:
            monitor.stop()
            stream.close()
        elapsed = now() - started
        samples = [json.loads(line) for line in samples_path.read_text().splitlines() if line.strip()]
        report = resource_report(samples)
        launch.update(status="interrupted" if interrupted else "finished",
                      interrupted_by=interrupted, returncode=returncode,
                      elapsed_seconds=round(elapsed, 2), finished_at=utc_now(),
                      resource_report=report,
                      note_success="exit code alone is not quality or coverage evidence; "
                                   "run scripts/eval/audit_reproduction_run.py on the output")
        write_json(launch_path, launch)
        print(json.dumps({"status": launch["status"], "gpu_uuid": gpu_uuid,
                          "returncode": returncode, "output": str(state["output"]),
                          "launch": str(launch_path),
                          "resource_compliant": report.get("compliant")}, indent=2))
        if interrupted:
            return 130
        return 0 if returncode == 0 else (returncode if returncode is not None else 1)


if __name__ == "__main__":
    raise SystemExit(main())
