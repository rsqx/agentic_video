"""Lease any GPU below a memory-use threshold, then run one experiment command."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def write_state(path, **state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(state, indent=2) + "\n")
    temp.replace(path)


def query_devices():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=15)
    devices = []
    for line in output.splitlines():
        index, uuid, used = [part.strip() for part in line.split(",")]
        if used.isdigit():
            devices.append((int(used), index, uuid))
    return sorted(devices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--max-used-mib", type=int, default=10000)
    parser.add_argument("--gpu", help="Optional GPU index or UUID to wait for")
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--child-state", type=Path,
                        help="If this child is still waiting for the leased GPU, release it when busy")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if not command:
        parser.error("provide the experiment command after --")

    state_path = args.state if args.state.is_absolute() else ROOT / args.state
    log_path = args.log if args.log.is_absolute() else ROOT / args.log
    child_state_path = (args.child_state if args.child_state is None or args.child_state.is_absolute()
                        else ROOT / args.child_state)
    lock_dir = ROOT / "experiments" / ".gpu-wait-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    write_state(state_path, stage="waiting_gpu", pid=os.getpid(), name=args.name,
                max_used_mib=args.max_used_mib, started=time.time())
    print(f"{args.name}: waiting for any GPU with memory.used < {args.max_used_mib} MiB",
          flush=True)

    while True:
        selected = None
        for used_mib, index, uuid in query_devices():
            if args.gpu and args.gpu not in (index, uuid):
                continue
            if used_mib >= args.max_used_mib:
                continue
            lock = (lock_dir / f"{uuid}.lock").open("a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            try:
                current = {u: used for used, _, u in query_devices()}
                if current.get(uuid, args.max_used_mib) < args.max_used_mib:
                    selected = (index, uuid, lock)
                    break
            except Exception:
                lock.close()
                raise
            lock.close()
        if selected:
            index, uuid, lock = selected
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = uuid
            env["INNOV1_GPU_UUID"] = uuid
            log_path.parent.mkdir(parents=True, exist_ok=True)
            selected_used = {u: used for used, _, u in query_devices()}[uuid]
            write_state(state_path, stage="running", pid=os.getpid(), name=args.name,
                        gpu_index=index, gpu_uuid=uuid, memory_used_mib=selected_used,
                        child_command=command, started=time.time())
            print(f"{args.name}: selected GPU {index} ({uuid})", flush=True)
            try:
                with log_path.open("a") as stream:
                    child = subprocess.Popen(command, cwd=ROOT, env=env,
                                             stdout=stream, stderr=subprocess.STDOUT,
                                             start_new_session=True)
                    write_state(state_path, stage="running", pid=os.getpid(),
                                child_pid=child.pid, name=args.name, gpu_index=index,
                                gpu_uuid=uuid, max_used_mib=args.max_used_mib,
                                started=time.time())
                    release_and_retry = False
                    while child.poll() is None:
                        time.sleep(5)
                        if child_state_path and child_state_path.exists():
                            try:
                                child_state = json.loads(child_state_path.read_text())
                            except (OSError, json.JSONDecodeError):
                                continue
                            if (child_state.get("pid") == child.pid
                                    and child_state.get("stage") == "waiting_gpu"):
                                current = {u: used for used, _, u in query_devices()}
                                if current.get(uuid, args.max_used_mib) >= args.max_used_mib:
                                    print(f"{args.name}: GPU {index} became busy before inference; rescanning",
                                          flush=True)
                                    os.killpg(child.pid, signal.SIGTERM)
                                    child.wait()
                                    release_and_retry = True
                                    break
                    if release_and_retry:
                        write_state(state_path, stage="waiting_gpu", pid=os.getpid(),
                                    name=args.name, max_used_mib=args.max_used_mib,
                                    checked=time.time())
                        continue
                    rc = child.returncode
                write_state(state_path, stage="finished" if rc == 0 else "failed",
                            pid=os.getpid(), child_pid=child.pid, returncode=rc,
                            name=args.name, gpu_index=index, gpu_uuid=uuid,
                            finished=time.time())
                return rc
            finally:
                lock.close()
        write_state(state_path, stage="waiting_gpu", pid=os.getpid(), name=args.name,
                    max_used_mib=args.max_used_mib, checked=time.time())
        time.sleep(20)


if __name__ == "__main__":
    raise SystemExit(main())
