"""Monitor the running Identifier training and continue it until convergence.

Watches the existing training process (e.g. ``train_identifier.py``) by
matching the ``--config`` and ``--output-dir`` arguments in ``ps`` output.
When the watched process exits, the monitor decides whether the run is
done:

* If the latest completed epoch has no ``training_state.pt`` (because the
  run was driven by an older ``run_training`` that did not write one),
  the monitor calls ``scripts/train/reconstruct_training_state.py`` to rebuild
  a minimal state file with empty optimizer momentum and a fresh RNG.
* If convergence is detected (``patience`` consecutive epochs without
  val_loss decrease, or the latest loss is within ``threshold`` of the
  best), the monitor stops.
* If the user-supplied ``max_total_epochs`` is reached, the monitor stops.
* Otherwise the monitor launches a fresh ``train_identifier.py`` with
  ``--resume`` pointing at the latest completed epoch and a higher
  ``--epochs`` target, then waits for it to finish and loops.

The monitor never stops other users' processes. It launches a new
training only when the requested GPU has no foreign compute app.
"""
import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATTERN = re.compile(r"scripts/train_\w+\.py")
DEFAULT_PYTHON = "/data1/rrj/conda_envs/agentic_video/bin/python"
DEFAULT_TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train_identifier.py"
DEFAULT_RECONSTRUCT = REPO_ROOT / "scripts" / "reconstruct_training_state.py"
MONITOR_DIR_SUFFIX = "-monitor"


def log(line, log_path):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    msg = f"[{ts}] {line}"
    print(msg, flush=True)
    with open(log_path, "a") as handle:
        handle.write(msg + "\n")


def is_process_alive(pid):
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False


def find_running_pid(config_path, output_dir):
    """Return PID of a running training matching the given config and output.

    The launcher of the first run (PID 201253) does not pass ``--output-dir``
    on the command line because the config sets it; later runs launched by
    this monitor do. Match by the config name (the unique key) and, if the
    output dir is in the command line, also require it to match.
    """
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid=,args=", "--no-headers"], text=True, timeout=15
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    cfg_name = Path(config_path).name
    out_name = Path(output_dir).name
    for line in out.splitlines():
        line = line.lstrip()
        if "continue_identifier_training" in line:
            continue
        if not TRAIN_PATTERN.search(line):
            continue
        if cfg_name not in line:
            continue
        if "--output-dir" in line and out_name not in line:
            continue
        try:
            return int(line.split(None, 1)[0])
        except (ValueError, IndexError):
            continue
    return None


def get_completed_epochs(run_dir):
    """Return the highest epoch number with a fully saved adapter, or 0.

    Two save layouts are recognised so the monitor can be used with both
    identifier (Qwen2.5-VL) and assessor (InternLM3) training:

    * Identifier ``save_checkpoint``: ``epoch-NNN/adapter/adapter_config.json``
    * Assessor ``save_checkpoint``:   ``epoch-NNN/{language,spatial}_adapter/
      adapter_config.json`` (plus ``assessor_regression.pt`` and
      ``assessor.yaml``) — the two adapters are split because the assessor
      LoRA is applied to two backbone modules.

    Either layout marks the epoch as complete.
    """
    run_dir = Path(run_dir)
    best = 0
    for child in sorted(run_dir.glob("epoch-*")):
        if not child.is_dir():
            continue
        # Recursive: handles both identifier's `adapter/adapter_config.json`
        # and assessor's `language_adapter/adapter_config.json`,
        # `spatial_adapter/adapter_config.json`.
        if list(child.glob("**/adapter_config.json")):
            try:
                n = int(child.name.split("-")[-1])
            except ValueError:
                continue
            if n > best:
                best = n
    return best


def load_history(run_dir):
    path = Path(run_dir) / "history.json"
    if not path.is_file():
        return []
    return json.loads(path.read_text())


def check_convergence(history, patience, threshold):
    val_losses = [h["val_loss"] for h in history if "val_loss" in h]
    if len(val_losses) <= patience:
        return False, "need more history"
    recent = val_losses[-(patience + 1):]
    for i in range(1, patience + 1):
        if recent[i] < recent[i - 1] - threshold:
            return False, f"val_loss improved {recent[i - 1] - recent[i]:+.5f}"
    return True, f"val_loss plateau for {patience} epochs"


def gpu_foreign_apps(gpu_uuid):
    """Return list of compute-app records on the given GPU with full cmdline.

    Reads the cmdline of each pid from /proc so the caller can decide
    whether each app is a peer training that should be ignored.
    """
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
             "--format=csv,noheader"], text=True, timeout=15,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    apps = []
    for line in out.splitlines():
        if not line.strip():
            continue
        parts = [c.strip() for c in line.split(",")]
        if len(parts) < 2:
            continue
        if parts[0] != gpu_uuid:
            continue
        pid = parts[1]
        try:
            with open(f"/proc/{pid}/cmdline") as f:
                cmdline = f.read().replace("\x00", " ").strip()
        except (FileNotFoundError, PermissionError):
            cmdline = ""
        try:
            with open(f"/proc/{pid}/comm") as f:
                comm = f.read().strip()
        except (FileNotFoundError, PermissionError):
            comm = ""
        apps.append({"uuid": parts[0], "pid": pid,
                     "cmdline": cmdline, "comm": comm})
    return apps


_OWN_TRAIN_HINT = ("scripts/train_", "scripts/continue_identifier_training")


def wait_for_gpu(gpu_uuid, log_path, state, check_interval, ignore_self=True):
    """Wait until the GPU has no foreign compute apps.

    If ``ignore_self`` is True (the default), apps whose cmdline looks
    like one of our own training scripts (or this monitor itself) are
    not treated as foreign. This lets two monitors cooperate on the
    same GPU without deadlock: each one launches its own training and
    ignores the other's compute app.
    """
    while True:
        apps = gpu_foreign_apps(gpu_uuid)
        if apps is None:
            log("nvidia-smi failed; assuming GPU is free", log_path)
            return
        foreign = []
        for a in apps:
            cmd = a.get("cmdline", "")
            if ignore_self and any(h in cmd for h in _OWN_TRAIN_HINT):
                continue
            foreign.append(a)
        if not foreign:
            return
        state["status"] = "waiting_for_gpu"
        state["gpu_foreign_apps"] = foreign
        save_state(state, state["state_file"])
        log(f"GPU {gpu_uuid} has foreign apps {foreign}; waiting", log_path)
        time.sleep(check_interval)


def reconstruct_state(epoch, run_dir, config_path, log_path, log_handle):
    cmd = [
        DEFAULT_PYTHON, "-B",
        str(DEFAULT_RECONSTRUCT),
        "--run-dir", str(run_dir),
        "--epoch", str(epoch),
        "--config", str(config_path),
    ]
    log(f"reconstructing training_state.pt for epoch {epoch}: {shlex.join(cmd)}", log_path)
    proc = subprocess.run(cmd, stdout=log_handle, stderr=subprocess.STDOUT, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"reconstruct_training_state.py failed with code {proc.returncode}")


def launch_training(config_path, output_dir, resume_from, target_epochs, gpu_uuid,
                    log_path, run_number):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    cmd = [
        DEFAULT_PYTHON, "-u", "-B",
        str(DEFAULT_TRAIN_SCRIPT),
        "--config", str(config_path),
        "--output-dir", str(output_dir),
        "--resume", str(resume_from),
        "--epochs", str(target_epochs),
    ]
    log_path_run = Path(log_path).parent / f"run{run_number}.log"
    f = open(log_path_run, "w")
    f.write(f"# launched {datetime.now().isoformat(timespec='seconds')}\n")
    f.write("# cmd: " + " ".join(shlex.quote(c) for c in cmd) + "\n")
    f.write(f"# resume_from: {resume_from}\n")
    f.write(f"# target_epochs: {target_epochs}\n")
    f.flush()
    proc = subprocess.Popen(
        cmd, stdout=f, stderr=subprocess.STDOUT, env=env,
        cwd=str(REPO_ROOT), start_new_session=True,
    )
    return proc.pid, f


def save_state(state, state_file):
    tmp = str(state_file) + ".tmp"
    with open(tmp, "w") as handle:
        json.dump(state, handle, indent=2, default=str)
    os.replace(tmp, state_file)


def main():
    global DEFAULT_PYTHON, DEFAULT_TRAIN_SCRIPT, DEFAULT_RECONSTRUCT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-total-epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=2,
                        help="Stop after N consecutive epochs without val_loss decrease")
    parser.add_argument("--threshold", type=float, default=1e-4,
                        help="Minimum val_loss decrease to count as improvement")
    parser.add_argument("--gpu-uuid", required=True,
                        help="GPU UUID used by the training (env CUDA_VISIBLE_DEVICES)")
    parser.add_argument("--epochs-per-run", type=int, default=3,
                        help="How many more epochs to schedule per continuation chunk")
    parser.add_argument("--check-interval", type=int, default=60)
    parser.add_argument("--startup-grace", type=int, default=45,
                        help="Seconds to wait before assuming a launched training is healthy")
    parser.add_argument("--on-stopped-cmd", default=None,
                        help="Shell command to launch in the background when the monitor stops "
                             "normally (converged or max_total_epochs_reached). Not run on errors "
                             "or signals. Use this to chain the next training stage.")
    parser.add_argument("--python", default=DEFAULT_PYTHON)
    parser.add_argument("--train-script", default=DEFAULT_TRAIN_SCRIPT, type=Path)
    parser.add_argument("--reconstruct-script", default=DEFAULT_RECONSTRUCT, type=Path)
    args = parser.parse_args()

    DEFAULT_PYTHON = args.python
    DEFAULT_TRAIN_SCRIPT = args.train_script
    DEFAULT_RECONSTRUCT = args.reconstruct_script

    config_path = args.config.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    monitor_dir = output_dir.parent / (output_dir.name + MONITOR_DIR_SUFFIX)
    monitor_dir.mkdir(parents=True, exist_ok=True)
    state_file = monitor_dir / "state.json"
    log_path = monitor_dir / "monitor.log"

    state = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "config": str(config_path),
        "output_dir": str(output_dir),
        "max_total_epochs": args.max_total_epochs,
        "patience": args.patience,
        "threshold": args.threshold,
        "gpu_uuid": args.gpu_uuid,
        "epochs_per_run": args.epochs_per_run,
        "status": "starting",
        "completed_epochs": 0,
        "val_losses": [],
        "launch_count": 0,
        "state_file": str(state_file),
    }
    save_state(state, state_file)

    stopping = {"flag": False}

    def handle_signal(signum, frame):
        stopping["flag"] = True
        log(f"received signal {signum}, will stop after current iteration", log_path)

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    log(
        f"monitor started; max_total_epochs={args.max_total_epochs} "
        f"patience={args.patience} threshold={args.threshold} "
        f"gpu_uuid={args.gpu_uuid} epochs_per_run={args.epochs_per_run}",
        log_path,
    )

    try:
        while not stopping["flag"]:
            pid = find_running_pid(config_path, output_dir)
            if pid is not None:
                state["status"] = "monitoring_running_training"
                state["pid"] = pid
                save_state(state, state_file)
                time.sleep(args.check_interval)
                continue

            completed = get_completed_epochs(output_dir)
            state["completed_epochs"] = completed
            history = load_history(output_dir)
            state["val_losses"] = [round(h["val_loss"], 6) for h in history if "val_loss" in h]
            save_state(state, state_file)

            if completed == 0:
                state["status"] = "error_no_completed_epochs"
                save_state(state, state_file)
                log("no completed epochs found; cannot continue", log_path)
                break

            if completed >= args.max_total_epochs:
                state["status"] = "max_total_epochs_reached"
                save_state(state, state_file)
                log(
                    f"completed {completed} epochs >= max_total_epochs "
                    f"{args.max_total_epochs}; stopping",
                    log_path,
                )
                break

            converged, reason = check_convergence(history, args.patience, args.threshold)
            if converged:
                state["status"] = "converged"
                state["decision_reason"] = reason
                save_state(state, state_file)
                log(f"converged: {reason}", log_path)
                break

            wait_for_gpu(args.gpu_uuid, log_path, state, args.check_interval)
            if stopping["flag"]:
                break

            epoch_dir = output_dir / f"epoch-{completed:03d}"
            if not (epoch_dir / "training_state.pt").is_file():
                state["status"] = "reconstructing"
                save_state(state, state_file)
                log_handle = open(log_path, "a")
                try:
                    reconstruct_state(completed, output_dir, config_path, log_path, log_handle)
                except Exception as exc:
                    state["status"] = "error_reconstruction_failed"
                    state["error"] = str(exc)
                    save_state(state, state_file)
                    log(f"reconstruction failed: {exc}", log_path)
                    log_handle.close()
                    break
                log_handle.close()

            target_epochs = min(args.max_total_epochs, completed + args.epochs_per_run)
            run_number = state["launch_count"] + 1
            log(
                f"launching run #{run_number}: resume from epoch {completed}, "
                f"target_epochs={target_epochs}",
                log_path,
            )
            try:
                pid, log_handle = launch_training(
                    config_path, output_dir, epoch_dir, target_epochs,
                    args.gpu_uuid, log_path, run_number,
                )
            except Exception as exc:
                state["status"] = "error_launch_failed"
                state["error"] = str(exc)
                save_state(state, state_file)
                log(f"launch failed: {exc}", log_path)
                break

            state["status"] = "launched"
            state["pid"] = pid
            state["launch_count"] = run_number
            state["current_target_epochs"] = target_epochs
            state["current_resume_from"] = str(epoch_dir)
            save_state(state, state_file)
            log(f"launched training pid={pid}; waiting for startup grace", log_path)
            time.sleep(args.startup_grace)
            if not is_process_alive(pid):
                state["status"] = "error_training_died_during_startup"
                save_state(state, state_file)
                log(f"training pid={pid} died within {args.startup_grace}s; stopping", log_path)
                log_handle.close()
                break
            log_handle.close()
    finally:
        state["status"] = state.get("status", "stopped")
        state["stopped_at"] = datetime.now().isoformat(timespec="seconds")
        save_state(state, state_file)
        log(f"monitor stopped: status={state['status']}", log_path)
        if (args.on_stopped_cmd
                and state["status"] in ("converged", "max_total_epochs_reached")):
            log(f"running on-stopped-cmd: {args.on_stopped_cmd}", log_path)
            try:
                on_stopped_log = monitor_dir / "on-stopped.log"
                on_stopped_f = open(on_stopped_log, "a")
                on_stopped_f.write(f"\n# monitor stopped at {state['stopped_at']} "
                                   f"with status={state['status']}\n")
                on_stopped_f.write(f"# launching: {args.on_stopped_cmd}\n")
                on_stopped_f.flush()
                proc = subprocess.Popen(
                    args.on_stopped_cmd, shell=True,
                    stdout=on_stopped_f, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                log(f"on-stopped-cmd launched pid={proc.pid}", log_path)
            except Exception as exc:
                log(f"on-stopped-cmd failed to launch: {exc}", log_path)


if __name__ == "__main__":
    main()
