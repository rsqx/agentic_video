#!/usr/bin/env python
"""Monitor identifier-reds-v4-train14 and auto-continue for 3 more epochs.

Phase 1: wait until the current 3-epoch queue records stage=complete and
         epoch-003 checkpoint exists.
Phase 2: flip config epochs 3 -> 6, relaunch queue_identifier_v4.py (resumes
         from epoch-003 automatically) plus its watchdog, then monitor until
         epoch-006 completes.
"""
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
PY = "/data1/rrj/conda_envs/agentic_video/bin/python"
CFG = ROOT / "configs/train_identifier_reds_v4_train14.yaml"
OUT = ROOT / "experiments/identifier-reds-v4-train14"
STATUS = ROOT / "experiments/identifier-reds-v4-train14.status.json"
PROGRESS = OUT / "progress.jsonl"
LOG = ROOT / "experiments/identifier-reds-v4-train14.continue.log"
LOCK = ROOT / "experiments/identifier-reds-v4-train14.continue.lock"
QUEUE = "scripts/gpu/queue_identifier_v4.py"
WATCHDOG = "scripts/gpu/watchdog_identifier_v4.sh"
WAITLOG = ROOT / "experiments/identifier-reds-v4-train14.wait.log"
PHASE1_EPOCHS = 3
PHASE2_EPOCHS = 6


def log(msg):
    line = time.strftime("%FT%T%z ") + msg
    with LOG.open("a") as f:
        f.write(line + "\n")


def read_status():
    try:
        return json.loads(STATUS.read_text())
    except Exception:
        return {}


def last_progress():
    try:
        with PROGRESS.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 8192))
            data = f.read().decode(errors="replace")
        for line in reversed(data.strip().splitlines()):
            try:
                return json.loads(line)
            except Exception:
                pass
    except Exception:
        pass
    return None


def read_epochs():
    m = re.search(r"(?m)^\s*epochs:\s*(\d+)\s*$", CFG.read_text())
    if not m:
        raise RuntimeError(f"cannot find epochs in {CFG}")
    return int(m.group(1))


def set_epochs(new):
    text = CFG.read_text()
    new_text, n = re.subn(r"(?m)^(\s*epochs:\s*)\d+\s*$", rf"\g<1>{new}", text)
    if n != 1:
        raise RuntimeError(f"expected exactly 1 epochs line, got {n}")
    backup = OUT / f"config.epochs-{read_epochs()}.bak.yaml"
    if not backup.exists():
        backup.write_text(text)
    tmp = CFG.with_name(CFG.name + ".tmp")
    tmp.write_text(new_text)
    tmp.replace(CFG)
    # verify re-parse
    if read_epochs() != new:
        raise RuntimeError("epochs update verification failed")


def pgrep(pattern):
    try:
        r = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
        return [int(x) for x in r.stdout.split() if x.strip()]
    except Exception:
        return []


def launch_queue():
    with WAITLOG.open("a") as out:
        subprocess.Popen(
            [PY, "-Bu", QUEUE], cwd=ROOT, stdin=subprocess.DEVNULL,
            stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
        )


def launch_watchdog():
    with (ROOT / "experiments/identifier-reds-v4-train14.continue.watchdog.out").open("a") as out:
        subprocess.Popen(
            ["bash", WATCHDOG], cwd=ROOT, stdin=subprocess.DEVNULL,
            stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
        )


def main():
    lock = LOCK.open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return 0
    log(f"monitor start pid={os.getpid()} phase1_epochs={PHASE1_EPOCHS} phase2_epochs={PHASE2_EPOCHS}")
    state = "phase1"
    last_beat = 0.0
    while True:
        st = read_status()
        stage = st.get("stage")
        now = time.time()
        p = last_progress() or {}
        if now - last_beat >= 600:
            log(
                f"heartbeat state={state} stage={stage} epoch={p.get('epoch')} "
                f"samples={p.get('samples')}/{p.get('total_samples')} "
                f"updates={p.get('updates')} elapsed={p.get('elapsed_seconds')}"
            )
            last_beat = now
        if state == "phase1":
            if stage == "complete":
                ep = OUT / f"epoch-{PHASE1_EPOCHS:03d}"
                ok = False
                for _ in range(60):
                    if (ep / "training_state.pt").is_file() and (ep / "training.json").is_file():
                        ok = True
                        break
                    time.sleep(5)
                if not ok:
                    log("phase1 complete reported but epoch-003 checkpoint incomplete; waiting")
                    time.sleep(30)
                    continue
                cur = read_epochs()
                if cur == PHASE1_EPOCHS:
                    set_epochs(PHASE2_EPOCHS)
                    log(f"config epochs updated {PHASE1_EPOCHS} -> {PHASE2_EPOCHS} (backup kept in {OUT})")
                elif cur != PHASE2_EPOCHS:
                    log(f"unexpected epochs={cur}; setting to {PHASE2_EPOCHS}")
                    set_epochs(PHASE2_EPOCHS)
                # old watchdog exits on terminal stage; wait for its lock to release
                for _ in range(60):
                    if not pgrep(r"watchdog_identifier_v4\.sh"):
                        break
                    time.sleep(5)
                else:
                    log("warning: old watchdog still alive; launching anyway")
                launch_queue()
                time.sleep(3)
                launch_watchdog()
                log("phase2 queue+watchdog launched (resume from epoch-003, epochs=6)")
                state = "phase2"
                last_beat = 0.0
                time.sleep(10)
                continue
        else:  # phase2
            ep6 = OUT / f"epoch-{PHASE2_EPOCHS:03d}"
            if stage == "complete" and (ep6 / "training_state.pt").is_file() and (ep6 / "training.json").is_file():
                log("ALL DONE: epochs 1-6 complete")
                return 0
            # if the relaunched queue somehow never came up and nothing is running, relaunch
            if not pgrep(r"queue_identifier_v4\.py") and not pgrep(r"watchdog_identifier_v4\.sh"):
                log("phase2 queue+watchdog appear dead; relaunching")
                launch_queue()
                time.sleep(3)
                launch_watchdog()
        time.sleep(30)


if __name__ == "__main__":
    sys.exit(main())
