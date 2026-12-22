#!/usr/bin/env python
"""Monitor identifier-reds-v4-train14, evaluate, then always continue 3 epochs.

phases
------
phase1  wait for the current 3-epoch queue to record stage=complete and for
        epoch-003's checkpoint to be complete on disk.
eval    run a full generation evaluation (scripts/eval/evaluate_identifier.py)
        on the whole val14 manifest with the epoch-003 adapter: every one of the
        322 samples, no --max-samples, so it reports severity accuracy and
        ordinal MAE per degradation. The numbers are recorded for the record
        only -- they do not gate anything. It retries three times and skips the
        evaluation if no card frees up within EVAL_MAX_WAIT seconds.
phase2  flip config epochs 3 -> 6, relaunch queue + watchdog (resumes from
        epoch-003), monitor until epoch-006 completes. This runs no matter what
        the evaluation reported.
"""
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
import yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
PY = "/data1/rrj/conda_envs/agentic_video/bin/python"
BASE = ROOT / "experiments/identifier-reds-v4-train14"
CFG = ROOT / "configs/train_identifier_reds_v4_train14.yaml"
OUT = BASE
STATUS = ROOT / "experiments/identifier-reds-v4-train14.status.json"
PROGRESS = OUT / "progress.jsonl"
LOG = ROOT / "experiments/identifier-reds-v4-train14.continue.log"
LOCK = ROOT / "experiments/identifier-reds-v4-train14.continue.lock"
QUEUE = "scripts/gpu/queue_identifier_v4.py"
WATCHDOG = "scripts/gpu/watchdog_identifier_v4.sh"
WAITLOG = ROOT / "experiments/identifier-reds-v4-train14.wait.log"
EVAL_RUNNER = "scripts/eval/evaluate_identifier.py"
EVAL_DIR = BASE / "eval-val14-epoch003"
EVAL_LOG = BASE / "eval-val14-epoch003.log"
EVAL_RESERVE_GIB = "28"
EVAL_MAX_WAIT = 3600          # give up on the evaluation after this long without a card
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


def last_eval_line():
    try:
        with EVAL_LOG.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 4096))
            data = f.read().decode(errors="replace")
        for line in reversed(data.strip().splitlines()):
            if line.startswith('{"phase"'):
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
    if read_epochs() != new:
        raise RuntimeError("epochs update verification failed")


def pgrep(pattern):
    try:
        r = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
        return [int(x) for x in r.stdout.split() if x.strip()]
    except Exception:
        return []


def idle_gpus():
    """Mirror queue_identifier_v4.idle(): a card is free when it has no compute
    app and less than 512 MiB in use. IDENTIFIER_GPU_INDEX pins the choice."""
    def query(fields):
        return subprocess.check_output(
            ["nvidia-smi", "--query-" + fields, "--format=csv,noheader,nounits"],
            text=True, timeout=12).splitlines()
    try:
        busy = {x.strip() for x in query("compute-apps=gpu_uuid")}
        available = {}
        for row in query("gpu=index,uuid,memory.used,memory.total"):
            index, uuid, used, total = map(str.strip, row.split(","))
            target = os.environ.get("IDENTIFIER_GPU_INDEX")
            if target is not None and index != target:
                continue
            if uuid not in busy and int(used) < 512 and int(total) > 47000:
                available[uuid] = index
        return available
    except (ValueError, subprocess.SubprocessError, OSError) as exc:
        log(f"gpu query failed: {exc}")
        return {}


def wait_for_gpu(purpose, max_wait=None):
    """Return a free GPU uuid, or None when max_wait seconds pass without one."""
    last = 0.0
    started = time.monotonic()
    while True:
        free = idle_gpus()
        if free:
            time.sleep(1)
            common = sorted(set(free) & set(idle_gpus()))
            if common:
                uuid = common[0]
                log(f"{purpose}: claiming gpu {free[uuid]}")
                return uuid
        if max_wait is not None and time.monotonic() - started >= max_wait:
            log(f"{purpose}: no idle card after {max_wait/60:.0f} min; skipping")
            return None
        if time.monotonic() - last >= 600:
            log(f"{purpose}: waiting for an idle card")
            last = time.monotonic()
        time.sleep(15)


def run_eval(attempt):
    """Run the full generation evaluation once.

    Returns (metrics, status) where status is "ok", "failed" or "no_gpu".
    """
    if EVAL_DIR.exists():
        shutil.rmtree(EVAL_DIR)
    uuid = wait_for_gpu(f"eval attempt {attempt}", max_wait=EVAL_MAX_WAIT)
    if uuid is None:
        return None, "no_gpu"
    val_manifest = yaml.safe_load(CFG.read_text())["training"]["val_manifest"]
    checkpoint = OUT / f"epoch-{PHASE1_EPOCHS:03d}/identifier.yaml"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid,
               EVAL_RESERVE_GIB=EVAL_RESERVE_GIB, HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    cmd = [PY, "-Bu", EVAL_RUNNER, "--config", str(checkpoint),
           "--manifest", str(val_manifest), "--output", str(EVAL_DIR)]
    log(f"eval: launching {' '.join(cmd)}")
    with EVAL_LOG.open("a") as stream:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT)
        last_beat = 0.0
        while proc.poll() is None:
            now = time.monotonic()
            if now - last_beat >= 600:
                p = last_eval_line() or {}
                log(f"eval: heartbeat gpu={uuid} samples={p.get('samples')}/{p.get('total_samples')}")
                last_beat = now
            time.sleep(10)
    if proc.returncode != 0:
        log(f"eval: attempt {attempt} exited rc={proc.returncode}; see {EVAL_LOG}")
        return None, "failed"
    metrics_path = EVAL_DIR / "metrics.json"
    if not metrics_path.is_file():
        log(f"eval: attempt {attempt} produced no metrics.json")
        return None, "failed"
    return json.loads(metrics_path.read_text()), "ok"


def summarize(metrics):
    cats = metrics.get("per_category") or {}
    log(f"eval: samples={metrics.get('samples')} parse_failures={metrics.get('parse_failures')} "
        f"exact_match={metrics.get('exact_match'):.4f} severity_accuracy={metrics.get('severity_accuracy'):.4f}")
    for name in ("blur", "compression", "noise", "dark", "low resolution", "low frame rate", "rain", "haze"):
        row = cats.get(name)
        if not row:
            continue
        bacc = row.get("balanced_accuracy")
        mae = row.get("ordinal_mae_valid_only")
        bacc_text = f"{bacc:.4f}" if bacc is not None else "n/a"
        mae_text = f"{mae:.4f}" if mae is not None else "n/a"
        log(f"eval:   {name:16s} acc={row['accuracy']:.4f} balanced={bacc_text} ordinal_mae={mae_text}")


def val_trend():
    """Record the val_loss series so far. Informational only -- it decides nothing."""
    try:
        history = json.loads((OUT / "history.json").read_text())
    except Exception:
        log("trend: history.json unreadable; no val_loss trend available")
        return
    series = [(h.get("epoch"), h.get("val_loss")) for h in history if h.get("val_loss") is not None]
    if not series:
        log("trend: no val_loss entries yet")
        return
    log("trend: val_loss " + " -> ".join(f"ep{e}={v:.5f}" for e, v in series))
    if len(series) >= 2:
        (_, v_prev), (_, v_last) = series[-2], series[-1]
        drop = (v_prev - v_last) / v_prev if v_prev else 0.0
        log(f"trend: epoch {series[-2][0]} -> {series[-1][0]} val_loss change {drop*100:+.1f}% "
            f"(ep1 baseline {series[0][1]:.5f}); epochs 4-6 start regardless")


def launch_queue():
    with WAITLOG.open("a") as out:
        subprocess.Popen([PY, "-Bu", QUEUE], cwd=ROOT, stdin=subprocess.DEVNULL,
                         stdout=out, stderr=subprocess.STDOUT, start_new_session=True)


def launch_watchdog():
    with (BASE / ".continue.watchdog.out").open("a") as out:
        subprocess.Popen(["bash", WATCHDOG], cwd=ROOT, stdin=subprocess.DEVNULL,
                         stdout=out, stderr=subprocess.STDOUT, start_new_session=True)


def enter_phase2():
    cur = read_epochs()
    if cur == PHASE1_EPOCHS:
        set_epochs(PHASE2_EPOCHS)
        log(f"config epochs updated {PHASE1_EPOCHS} -> {PHASE2_EPOCHS} (backup in {OUT})")
    elif cur != PHASE2_EPOCHS:
        log(f"unexpected epochs={cur}; setting to {PHASE2_EPOCHS}")
        set_epochs(PHASE2_EPOCHS)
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
    return True


def checkpoint_done(epoch):
    d = OUT / f"epoch-{epoch:03d}"
    return (d / "training.json").is_file() and (d / "training_state.pt").is_file()


def infer_state():
    """Rebuild the phase from disk so a restarted monitor does not redo work."""
    if checkpoint_done(PHASE2_EPOCHS) and read_status().get("stage") == "complete":
        return "done"
    if read_epochs() >= PHASE2_EPOCHS:
        return "phase2"
    if checkpoint_done(PHASE1_EPOCHS):
        return "eval"
    return "phase1"


def main():
    lock = LOCK.open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return 0
    state = infer_state()
    log(f"monitor start pid={os.getpid()} state={state} "
        f"phase1_epochs={PHASE1_EPOCHS} phase2_epochs={PHASE2_EPOCHS}")
    if state == "done":
        log("epochs 1-6 already complete; nothing to do")
        return 0
    attempts = 0
    last_beat = 0.0
    while True:
        st = read_status()
        stage = st.get("stage")
        now = time.time()
        if state in ("phase1", "phase2") and now - last_beat >= 600:
            p = last_progress() or {}
            log(f"heartbeat state={state} stage={stage} epoch={p.get('epoch')} "
                f"samples={p.get('samples')}/{p.get('total_samples')} "
                f"updates={p.get('updates')} elapsed={p.get('elapsed_seconds')}")
            last_beat = now

        if state == "phase1":
            if stage == "complete":
                ok = False
                for _ in range(60):
                    if checkpoint_done(PHASE1_EPOCHS):
                        ok = True
                        break
                    time.sleep(5)
                if not ok:
                    log("phase1 complete reported but epoch-003 checkpoint incomplete; waiting")
                    time.sleep(30)
                    continue
                log("phase1 done: epoch-003 checkpoint complete -> full val14 evaluation")
                state = "eval"
                attempts = 0
                time.sleep(10)
                continue

        elif state == "eval":
            if EVAL_DIR.exists() and (EVAL_DIR / "metrics.json").is_file():
                log("eval: report already present; reusing it")
                metrics = json.loads((EVAL_DIR / "metrics.json").read_text())
            elif pgrep(r"evaluate_identifier\.py"):
                # A previous monitor may have spawned it, or someone ran it by hand.
                log("eval: an evaluate_identifier process is already running; waiting")
                time.sleep(60)
                continue
            else:
                attempts += 1
                metrics, status = run_eval(attempts)
                if status == "no_gpu":
                    log("eval: no free card within the wait budget; skipping the evaluation "
                        "and continuing to epochs 4-6 as instructed")
                    metrics = None
                elif status == "failed":
                    if attempts < 3:
                        log(f"eval: attempt {attempts} failed; retrying in 60s")
                        time.sleep(60)
                        continue
                    log("eval: three failed attempts; skipping the evaluation and continuing "
                        "to epochs 4-6 as instructed")
                    metrics = None
            if metrics:
                summarize(metrics)
            val_trend()
            enter_phase2()
            state = "phase2"
            last_beat = 0.0
            time.sleep(10)
            continue

        elif state == "phase2":
            ep6 = OUT / f"epoch-{PHASE2_EPOCHS:03d}"
            if stage == "complete" and checkpoint_done(PHASE2_EPOCHS):
                log("ALL DONE: epochs 1-6 complete")
                return 0
            if not pgrep(r"queue_identifier_v4\.py") and not pgrep(r"watchdog_identifier_v4\.sh"):
                log("phase2 queue+watchdog appear dead; relaunching")
                launch_queue()
                time.sleep(3)
                launch_watchdog()
        time.sleep(30)


if __name__ == "__main__":
    sys.exit(main())
