#!/usr/bin/env python3
"""Watch the server GPUs and launch assessor training as soon as a card frees up.

The script implements the GPU rules from ``CLAUDE.md``:

* rule 5 — never start on a card somebody else is using: a card is only
  eligible when it has no foreign compute app, enough free memory and a low
  utilisation reading;
* rule 6 — a long training run (>30 min) must keep one card above half of its
  memory (>24 GiB on a 48 GiB card) and above 25% utilisation in a 5-minute
  sliding window; otherwise the configuration is adjusted and the run restarted;
* rule 7 — when a single process cannot reach the 24 GiB floor, a second
  process is stacked on the same card; once the card total exceeds 2/3
  (32 GiB) the single-card memory rule is waived;
* convergence — when a run reaches its epoch target, the validation history
  decides what happens next: if the metric is still improving the run is
  extended by ``--extend-epochs`` epochs (repeatedly, up to ``--max-epochs``);
  only a clear plateau stops it;
* adoption — ``--adopt-existing`` attaches the watcher to a training that is
  already running against ``--output-dir`` (started by hand or by another
  agent) instead of starting a new one. The watcher supervises that process,
  keeps its exact config variant for every later resume, and never kills it;
* stop mode — ``--stop-mode converged`` (default) ends the job on a plateau,
  while ``--stop-mode epochs`` ignores the plateau and keeps extending the run
  until ``--max-epochs`` epochs are saved.

Everything the script does is logged to ``<output-dir>-monitor/monitor.log``
and to ``gpu_samples.jsonl`` next to it, and the live state is mirrored into
``state.json`` so another agent can follow along.

Usage:
    python scripts/gpu/gpu_watch_launch_assessor.py --dry-run
    python scripts/gpu/gpu_watch_launch_assessor.py \
        --config configs/train_assessor_finevd_run2.yaml \
        --epochs 3 --poll 30

Run it with ``nohup ... &`` for unattended operation; the launched training
processes get their own session and keep running if the watcher exits.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
import re
import signal
import subprocess
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PYTHON = "/data1/rrj/conda_envs/agentic_video/bin/python"
DEFAULT_TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train_assessor.py"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "train_assessor_finevd_run2.yaml"

# rule 6: "more than half of the card" — the server cards are 48 GiB.
MEM_HALF_MIB = 24 * 1024
# rule 7: "more than 2/3 of the card" exempts the half-memory rule.
MEM_RULE7_MIB = 32 * 1024
UTIL_MIN_PCT = 25.0

MAX_CONFIG_STEP = 4  # ladder depth; beyond this the script stacks (rule 7)

STOPPING = {"flag": False}


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Logger:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, message: str) -> None:
        line = f"[{timestamp()}] {message}"
        print(line, flush=True)
        with self.path.open("a") as handle:
            handle.write(line + "\n")


def save_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str))
    os.replace(temporary, path)


def is_alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    return True


def run_csv(cmd: list[str]) -> list[list[str]] | None:
    """Run an ``nvidia-smi --format=csv,noheader`` query and split the rows."""
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except (subprocess.SubprocessError, OSError):
        return None
    if result.returncode != 0:
        return None
    rows = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        rows.append([cell.strip() for cell in line.split(",")])
    return rows


def gpu_cards() -> list[dict] | None:
    rows = run_csv(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total,"
                    "utilization.gpu", "--format=csv,noheader,nounits"])
    if rows is None:
        return None
    cards = []
    for row in rows:
        if len(row) < 5:
            continue
        try:
            cards.append({
                "index": int(row[0]),
                "uuid": row[1],
                "mem_used": int(float(row[2])),
                "mem_total": int(float(row[3])),
                "util": float(row[4]),
            })
        except ValueError:
            continue
    return cards


def app_cmdline(pid: str) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()


def compute_apps() -> dict[str, list[dict]] | None:
    """Map GPU uuid -> compute apps, with the /proc cmdline of each pid."""
    rows = run_csv(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                    "--format=csv,noheader"])
    if rows is None:
        return None
    apps: dict[str, list[dict]] = {}
    for row in rows:
        if len(row) < 2:
            continue
        uuid, pid = row[0], row[1]
        apps.setdefault(uuid, []).append({"pid": pid, "cmdline": app_cmdline(pid)})
    return apps


def card_by_uuid(cards: list[dict], uuid: str) -> dict | None:
    for card in cards:
        if card["uuid"] == uuid:
            return card
    return None


def _collect(flags: list[str], text: str) -> list[str]:
    """Values that follow any of ``flags`` in a shell-ish command line."""
    values = []
    for flag in flags:
        for match in re.finditer(rf"(?:^|\s){re.escape(flag)}[=\s]+(\S+)", text):
            values.append(match.group(1).strip("'\""))
    return values


def find_running_training(output_dir: Path) -> dict | None:
    """Locate an already running assessor training that writes into ``output_dir``.

    Returns the pid, the ``--config`` variant, the ``--epochs`` target and the
    resolved ``--output-dir`` of the oldest matching process (the parent of a
    dataloader worker tree), or None. Relative paths are resolved against the
    repo root, which is where the launcher starts the process.
    """
    try:
        result = subprocess.run(["ps", "-eo", "pid=,args=", "--no-headers"],
                                capture_output=True, text=True, timeout=20)
    except (subprocess.SubprocessError, OSError):
        return None
    if result.returncode != 0:
        return None
    wanted = output_dir.resolve()
    matches = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if "train_assessor.py" not in line or "gpu_watch_launch_assessor" in line:
            continue
        try:
            pid = int(line.split(None, 1)[0])
        except (ValueError, IndexError):
            continue
        outs = _collect(["--output-dir"], line)
        if not outs:
            continue
        out = Path(outs[-1]).expanduser()
        if not out.is_absolute():
            out = REPO_ROOT / out
        if out.resolve() != wanted:
            continue
        cfgs = _collect(["--config"], line)
        resumes = _collect(["--resume"], line)
        epochs = _collect(["--epochs"], line)
        matches.append({"pid": pid, "config": cfgs[-1] if cfgs else None,
                        "resume": resumes[-1] if resumes else None,
                        "epochs": int(epochs[-1]) if epochs and epochs[-1].isdigit() else None})
    if not matches:
        return None
    matches.sort(key=lambda m: m["pid"])
    chosen = dict(matches[0])
    chosen["all_pids"] = [m["pid"] for m in matches]
    return chosen


def gpu_of_pid(apps: dict[str, list[dict]], pid: int) -> str | None:
    for uuid, entries in apps.items():
        for entry in entries:
            if str(entry["pid"]) == str(pid):
                return uuid
    return None


# --------------------------------------------------------------------------- #
# configuration handling
# --------------------------------------------------------------------------- #
def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text())
    if not isinstance(cfg, dict) or "training" not in cfg:
        raise SystemExit(f"not an assessor training config: {path}")
    return cfg


def apply_step(cfg: dict, step: int, seed: int | None) -> dict:
    """Return a copy of ``cfg`` with the cumulative tuning changes for ``step``.

    The ladder trades IO overlap first (cheap), then memory/compute
    (checkpointing off, wider LoRA), then precision. Each step keeps the
    previous ones so the footprint only ever grows.
    """
    tuned = copy.deepcopy(cfg)
    training = tuned.setdefault("training", {})
    assessor = tuned.setdefault("assessor", {})
    if step >= 1:
        workers = int(training.get("dataloader_workers", 0) or 0)
        prefetch = int(training.get("dataloader_prefetch", 2) or 2)
        training["dataloader_workers"] = max(6, 2 * workers)
        training["dataloader_prefetch"] = max(3, prefetch + 2)
    if step >= 2:
        # Recompute activations instead of storing them: more compute, more
        # activation memory resident, better GPU occupancy.
        training["gradient_checkpointing"] = False
    if step >= 3:
        training["lora_rank"] = max(32, int(training.get("lora_rank", 16)))
        training["lora_alpha"] = 2 * int(training["lora_rank"])
        for key in ("language_target_modules", "spatial_target_modules"):
            training[key] = ["q_proj", "k_proj", "v_proj", "o_proj"]
    if step >= 4:
        assessor["dtype"] = "float32"
    if seed is not None:
        training["seed"] = seed
    tuned["project_root"] = str(REPO_ROOT)
    return tuned


def write_variant(cfg: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def cache_status(cfg: dict) -> tuple[bool, str]:
    """Check that every cache-backed manifest entry has its precomputed tensor.

    Rows may opt out (``"cache": false``) or point at their own cache root
    (``"cache_dir"``); both are honoured here. A mixed validation manifest that
    pools a cached corpus with an uncached one would otherwise wait forever for
    entries that are never meant to exist.
    """
    training = cfg.get("training", {})
    cache_dir = training.get("cache_dir")
    if not cache_dir:
        return True, "no cache_dir configured"
    cache = Path(cache_dir).expanduser()
    if not cache.is_absolute():
        cache = (REPO_ROOT / cache).resolve()
    total = present = skipped = 0
    checked = set()
    for key in ("train_manifest", "val_manifest"):
        manifest = training.get(key)
        if not manifest:
            continue
        path = Path(manifest).expanduser()
        if not path.is_absolute():
            path = REPO_ROOT / path
        if not path.is_file():
            return False, f"manifest missing: {path}"
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("cache", True):
                skipped += 1
                continue
            root = Path(row["cache_dir"]).expanduser() if row.get("cache_dir") else cache
            if not root.is_absolute():
                root = path.parent / root
            total += 1
            checked.add(str(root))
            if (root / f"{Path(row['video']).stem}.pt").is_file():
                present += 1
    if not total:
        return True, f"no cached rows ({skipped} opted out)"
    missing = f", {skipped} rows opted out" if skipped else ""
    return present == total, (f"cache {present}/{total} entries in "
                              f"{', '.join(sorted(checked))}{missing}")


# --------------------------------------------------------------------------- #
# job bookkeeping
# --------------------------------------------------------------------------- #
class Job:
    def __init__(self, card: dict, config_path: Path, output_dir: Path,
                 epochs: int | None, monitor_dir: Path, adopted: dict | None = None):
        self.card = card
        self.uuid = card["uuid"]
        self.config_path = config_path
        self.output_dir = output_dir
        self.epochs = epochs
        self.monitor_dir = monitor_dir
        self.base_cfg = load_config(config_path)
        # Resolve the epoch target once so the completion check always has a
        # concrete number, even when the config carries it.
        if self.epochs is None:
            self.epochs = int(self.base_cfg.get("training", {}).get("epochs", 1) or 1)
        # An adopted job is a training this watcher did not start: its pid, its
        # config variant and its output dir come from the command line, and
        # every later resume must reuse that same variant (the trainer rejects
        # a resume whose config signature differs from the checkpoint).
        self.adopted = adopted is not None
        self.adopted_pids: list[int] = []
        # A continuation always resumes from the highest saved epoch instead of
        # starting a fresh run: a fresh run would be renamed to "<dir>-r<ts>"
        # and silently throw away every epoch already on disk.
        self.resume_latest = False
        # Variant to reuse instead of deriving one from the tuning ladder.
        self.forced_variant: Path | None = None
        # These two are read by launch() and by the tuning ladder, so they must
        # exist for a freshly started job too — not only for an adopted one.
        self.procs: list[dict] = []
        self.step = 0
        if adopted:
            self.adopted_pids = adopted.get("pids") or []
            self.resume_latest = True
            if adopted.get("epochs"):
                self.epochs = int(adopted["epochs"])
            if adopted.get("config"):
                self.forced_variant = Path(adopted["config"])
            self.procs = [{"pid": pid, "suffix": "a",
                           "out_dir": str(adopted.get("output_dir") or output_dir),
                           "log": None, "variant": adopted.get("config"),
                           "seed": 0}
                          for pid in self.adopted_pids]
            self.step = int(adopted.get("step", 0))
        self.attempt = 0
        self.output_dirs: list[Path] = []
        self.samples: deque = deque()
        self.started_at = time.time()
        self.bad_judgements = 0
        self.good_judgements = 0
        self.deaths = 0
        self.extend_count = 0
        self.stacked = False
        self.compliant = False
        self.non_compliant = False
        self.finished = False
        self.status = "starting"
        self.verdicts: list[dict] = []
        self.last_metrics: dict = {}

    def summary(self) -> dict:
        return {
            "gpu_index": self.card["index"],
            "gpu_uuid": self.uuid,
            "config": str(self.config_path),
            "output_dir": str(self.output_dir),
            "epochs": self.epochs,
            "step": self.step,
            "attempt": self.attempt,
            "deaths": self.deaths,
            "extend_count": self.extend_count,
            "stacked": self.stacked,
            "adopted": self.adopted,
            "compliant": self.compliant,
            "non_compliant": self.non_compliant,
            "finished": self.finished,
            "status": self.status,
            "pids": [p["pid"] for p in self.procs if is_alive(p["pid"])],
            "output_dirs": [str(p) for p in self.output_dirs],
            "started_at": datetime.fromtimestamp(self.started_at).isoformat(timespec="seconds"),
            "last_metrics": self.last_metrics,
            "verdicts": self.verdicts[-8:],
        }


def completed_epochs(run_dir: Path) -> int:
    best = 0
    if not run_dir.is_dir():
        return 0
    for child in run_dir.glob("epoch-*"):
        if child.is_dir() and list(child.glob("**/adapter_config.json")):
            try:
                best = max(best, int(child.name.split("-")[-1]))
            except ValueError:
                continue
    return best


def progress_tail(run_dir: Path) -> dict:
    path = run_dir / "progress.jsonl"
    if not path.is_file():
        return {}
    try:
        last = [line for line in path.read_text().splitlines() if line.strip()][-1]
        return json.loads(last)
    except (OSError, IndexError, json.JSONDecodeError):
        return {}


def latest_epoch_dir(run_dir: Path) -> Path | None:
    """Path of the highest completed epoch checkpoint, or None."""
    best = 0
    latest = None
    if not run_dir.is_dir():
        return None
    for child in run_dir.glob("epoch-*"):
        if child.is_dir() and list(child.glob("**/adapter_config.json")):
            try:
                n = int(child.name.split("-")[-1])
            except ValueError:
                continue
            if n > best:
                best, latest = n, child
    return latest


def selection_dataset(run_dir: Path):
    """The corpus the run selects checkpoints on, from its frozen config.yaml."""
    path = run_dir / "config.yaml"
    if not path.is_file():
        return None
    try:
        config = yaml.safe_load(path.read_text()) or {}
    except (OSError, yaml.YAMLError):
        return None
    value = (config.get("training") or {}).get("selection_dataset")
    return value if isinstance(value, str) else None


def load_epoch_metrics(run_dir: Path, dataset=None) -> list[float]:
    """Per-epoch quality metric from history.json (val MOS MAE, else train loss).

    When the validation manifest pools several corpora the run selects on one
    of them (``training.selection_dataset``); reading the pooled MAE instead
    would judge a plateau against a number the trainer never optimizes toward.
    """
    path = run_dir / "history.json"
    if not path.is_file():
        return []
    try:
        history = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    dataset = dataset or selection_dataset(run_dir)
    metrics = []
    for entry in history:
        val = entry.get("validation") or {}
        groups = val.get("by_dataset") if isinstance(val, dict) else None
        if dataset and isinstance(groups, dict) and dataset in groups:
            metrics.append(float(groups[dataset]["mos_mae"]))
        elif isinstance(val, dict) and "mos_mae" in val:
            metrics.append(float(val["mos_mae"]))
        elif isinstance(entry.get("train"), dict) and "loss" in entry["train"]:
            metrics.append(float(entry["train"]["loss"]))
    return metrics


def epoch_noise(metrics: list[float]) -> float:
    """Robust epoch-to-epoch spread of the validation metric.

    The median absolute first difference is insensitive to the single large
    drop a run makes early on, so it estimates the jitter of a plateau rather
    than the size of the improvement it is still capable of making.
    """
    if len(metrics) < 3:
        return 0.0
    steps = sorted(abs(b - a) for a, b in zip(metrics, metrics[1:]))
    middle = len(steps) // 2
    median = steps[middle] if len(steps) % 2 else (steps[middle - 1] + steps[middle]) / 2
    return median


def convergence_report(run_dir: Path, patience: int, min_improve: float,
                       noise_factor: float = 0.0) -> tuple[bool, str, list[float]]:
    """Decide whether the run shows a clear sign of convergence.

    Converged means the last ``patience`` epochs brought no meaningful
    improvement of the validation metric (or the training loss when the run
    has no validation data). A metric that is still dropping is *not*
    converged, so the caller should extend the run.

    ``noise_factor`` scales the observed epoch-to-epoch jitter into the
    threshold: with a 1016-sample validation set the MAE moves by several
    hundredths between identical models, so a fixed 0.05 threshold can call a
    genuine slow descent a plateau. The effective threshold is the larger of
    ``min_improve`` and ``noise_factor`` times the median absolute step.
    """
    metrics = load_epoch_metrics(run_dir)
    if len(metrics) < patience + 1:
        return False, (f"only {len(metrics)} epoch metric(s) recorded; "
                       f"need more than {patience} to judge"), metrics
    recent = metrics[-(patience + 1):]
    improvement = recent[0] - min(recent[1:])
    threshold = min_improve
    noise = epoch_noise(metrics)
    if noise_factor > 0 and noise > 0:
        threshold = max(threshold, noise_factor * noise)
    if improvement <= threshold:
        return True, (f"plateau: metric improved only {improvement:.4f} "
                      f"(<= {threshold:.4f}, epoch noise {noise:.4f}) over the "
                      f"last {patience} epochs "
                      f"({recent[0]:.4f} -> {min(recent[1:]):.4f})"), metrics
    return False, (f"metric still improving by {improvement:.4f} "
                   f"(> {threshold:.4f}, epoch noise {noise:.4f}) "
                   f"({recent[0]:.4f} -> {min(recent[1:]):.4f}) over the "
                   f"last {patience} epochs"), metrics


# --------------------------------------------------------------------------- #
# launching / stopping
# --------------------------------------------------------------------------- #
def launch(job: Job, cfg: dict, seed: int, suffix: str, args, log) -> dict:
    """Start one training process for ``job`` and register it."""
    job.attempt += 1
    # An adopted run keeps the exact variant it was started with: the trainer
    # pins the config signature into training_state.pt and rejects a resume
    # whose signature differs, so re-deriving it from the tuning ladder would
    # make every extension fail.
    if job.forced_variant and Path(job.forced_variant).is_file():
        variant = Path(job.forced_variant)
    else:
        variant = write_variant(
            cfg, job.monitor_dir / "configs" / f"step{job.step}-{suffix}.yaml")
    out_dir = job.output_dir if suffix == "a" else job.output_dir.with_name(
        f"{job.output_dir.name}-{suffix}")
    # Resume only makes sense for the first (unstacked) process. After a
    # convergence extension the resume point moves to the latest checkpoint;
    # the original --resume value is only used for the very first launch.
    resume = None
    if suffix == "a":
        if job.resume_latest or job.extend_count > 0:
            resume = latest_epoch_dir(out_dir)
            if resume is None:
                resume = args.resume
        elif job.step == 0:
            resume = args.resume
    if out_dir.exists() and not (resume and Path(resume).parent == out_dir):
        # The trainer refuses a reused output dir unless --resume points into
        # it; drop only directories this job created and only when they hold
        # no completed epoch.
        if completed_epochs(out_dir) == 0:
            subprocess.run(["rm", "-rf", str(out_dir)], check=False)
        else:
            out_dir = out_dir.with_name(f"{out_dir.name}-r{int(time.time())}")
    run_log = job.monitor_dir / f"run{job.attempt:02d}-{suffix}.log"
    cmd = [args.python, "-u", "-B", str(args.train_script),
           "--config", str(variant), "--output-dir", str(out_dir)]
    if job.epochs:
        cmd += ["--epochs", str(job.epochs)]
    if resume:
        cmd += ["--resume", str(resume)]
        log(f"  resume from: {resume}")

    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": job.uuid,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    })
    log(f"  launch cmd: {subprocess.list2cmdline(cmd)}")
    log(f"  log: {run_log}")
    if args.dry_run:
        log("  --dry-run: not starting the process")
        return {"pid": None, "suffix": suffix, "out_dir": str(out_dir),
                "log": str(run_log), "variant": str(variant), "dry_run": True}

    handle = run_log.open("w")
    handle.write(f"# launched {timestamp()} on {job.uuid} (step {job.step}, {suffix})\n")
    handle.write(f"# {subprocess.list2cmdline(cmd)}\n")
    handle.flush()
    proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, env=env,
                            cwd=str(REPO_ROOT), start_new_session=True)
    handle.close()
    record = {"pid": proc.pid, "suffix": suffix, "out_dir": str(out_dir),
              "log": str(run_log), "variant": str(variant), "seed": seed}
    job.procs.append(record)
    job.output_dirs.append(out_dir)
    # From here the process is ours: retune/stop may manage it, while the
    # variant and resume-path overrides stay in place for the next extension.
    job.adopted = False
    log(f"  started pid={proc.pid} out={out_dir}")
    return record


def stop_processes(job: Job, log) -> None:
    """Terminate the processes this job started (never anybody else's)."""
    if job.adopted:
        # The process belongs to whoever started it; taking it down to retune
        # would throw away somebody else's work.
        log("  refusing to stop an adopted training (not started by this watcher)")
        return
    for record in job.procs:
        pid = record.get("pid")
        if not is_alive(pid):
            continue
        log(f"  stopping pid={pid}")
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(os.getpgid(int(pid)), sig)
            except (OSError, ValueError):
                try:
                    os.kill(int(pid), sig)
                except (OSError, ValueError):
                    break
            for _ in range(30):
                if not is_alive(pid):
                    break
                time.sleep(1)
            if not is_alive(pid):
                break
    job.procs = []


# --------------------------------------------------------------------------- #
# judging
# --------------------------------------------------------------------------- #
def judge(job: Job, card: dict, args) -> dict:
    """Evaluate the 5-minute sliding window against rules 6 and 7."""
    now = time.time()
    window = [s for s in job.samples if now - s[0] <= args.util_window]
    if not window:
        return {"ready": False}
    mean_util = sum(s[1] for s in window) / len(window)
    mean_mem = sum(s[2] for s in window) / len(window)
    alive = [p for p in job.procs if is_alive(p["pid"])]
    card_total = card["mem_used"]
    util_ok = mean_util >= args.util_min
    # rule 6 wants a single card above half; rule 7 waives that when several
    # processes push the card total past 2/3.
    mem_ok = mean_mem >= args.mem_half_mib or (
        len(alive) >= 2 and card_total >= args.mem_rule7_mib)
    verdict = {
        "t": timestamp(),
        "gpu_index": card["index"],
        "samples": len(window),
        "mean_util_pct": round(mean_util, 1),
        "mean_mem_mib": int(mean_mem),
        "card_mem_mib": card_total,
        "processes": len(alive),
        "step": job.step,
        "stacked": job.stacked,
        "util_ok": util_ok,
        "mem_ok": mem_ok,
        "compliant": util_ok and mem_ok,
        # True when the half-memory rule was satisfied through the rule-7
        # exemption rather than by the card's own footprint.
        "rule7_waiver": mean_mem < args.mem_half_mib and len(alive) >= 2
        and card_total >= args.mem_rule7_mib,
        "ready": True,
    }
    return verdict


# --------------------------------------------------------------------------- #
# main loop
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="assessor training config to launch (default: FineVD 540p run2)")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="experiment directory (default: experiments/<config>-auto)")
    parser.add_argument("--epochs", type=int, default=None, help="override the config epochs")
    parser.add_argument("--resume", type=Path, default=None, help="resume from an epoch dir")
    parser.add_argument("--python", default=DEFAULT_PYTHON)
    parser.add_argument("--train-script", type=Path, default=DEFAULT_TRAIN_SCRIPT)

    parser.add_argument("--poll", type=float, default=30.0,
                        help="seconds between GPU scans while waiting for a card")
    parser.add_argument("--sample-interval", type=float, default=10.0,
                        help="seconds between GPU samples while a run is active")
    parser.add_argument("--idle-util", type=float, default=10.0,
                        help="a card counts as idle below this utilisation")
    parser.add_argument("--idle-samples", type=int, default=1,
                        help="consecutive idle readings required before launching")
    parser.add_argument("--min-free-mib", type=int, default=20000,
                        help="free memory a card must have before it is used")
    parser.add_argument("--gpu-index", type=int, action="append", default=None,
                        help="restrict to these card indices (repeatable)")
    parser.add_argument("--gpu-uuid", default=None, help="pin to one card uuid")

    parser.add_argument("--util-window", type=float, default=300.0,
                        help="sliding window for the rule-6 utilisation check")
    parser.add_argument("--util-min", type=float, default=UTIL_MIN_PCT,
                        help="rule 6: minimum mean utilisation in the window")
    parser.add_argument("--mem-half-mib", type=int, default=MEM_HALF_MIB,
                        help="rule 6: minimum card memory usage")
    parser.add_argument("--mem-rule7-mib", type=int, default=MEM_RULE7_MIB,
                        help="rule 7: combined memory that waives the half rule")
    parser.add_argument("--warmup", type=float, default=300.0,
                        help="seconds to ignore after launch (model load, cache warm-up)")
    parser.add_argument("--grace", type=int, default=2,
                        help="consecutive failing verdicts before retuning")
    parser.add_argument("--startup-grace", type=float, default=120.0,
                        help="seconds a fresh process must survive")
    parser.add_argument("--max-attempts", type=int, default=6,
                        help="restarts allowed per job before giving up")
    parser.add_argument("--patience", type=int, default=2,
                        help="epochs of metric history examined by the convergence check")
    parser.add_argument("--min-improve", type=float, default=0.05,
                        help="metric improvement below this over the patience window "
                             "counts as convergence")
    parser.add_argument("--noise-factor", type=float, default=0.0,
                        help="raise the convergence threshold to this multiple of the "
                             "observed median epoch-to-epoch metric step; 0 disables. "
                             "Use ~3 on a small validation set where the metric jitters "
                             "by more than --min-improve between identical models")
    parser.add_argument("--extend-epochs", type=int, default=3,
                        help="epochs added to the target each time the run is not converged")
    parser.add_argument("--max-epochs", type=int, default=30,
                        help="hard epoch ceiling; the convergence loop never extends past it")
    parser.add_argument("--max-jobs", type=int, default=1,
                        help="logical training jobs this watcher launches")
    parser.add_argument("--adopt-existing", action="store_true",
                        help="supervise a training already running against --output-dir "
                             "instead of starting a new one; when nothing is running but "
                             "epochs are saved, resume from the latest checkpoint")
    parser.add_argument("--stop-mode", choices=("converged", "epochs"), default="converged",
                        help="converged: stop on a metric plateau (default); "
                             "epochs: ignore the plateau and keep extending until --max-epochs")
    parser.add_argument("--keep-watching", action="store_true",
                        help="after a job finishes keep scanning for free cards")
    parser.add_argument("--dry-run", action="store_true",
                        help="report decisions without launching anything")
    parser.add_argument("--check-cache", dest="check_cache", action="store_true",
                        default=True, help="wait until the precomputed cache is complete")
    parser.add_argument("--no-check-cache", dest="check_cache", action="store_false")
    parser.add_argument("--status-every", type=int, default=10,
                        help="log a full card table every N polls while waiting")
    args = parser.parse_args()

    config_path = args.config.expanduser().resolve()
    if not config_path.is_file():
        raise SystemExit(f"config not found: {config_path}")
    if args.output_dir:
        output_dir = args.output_dir.expanduser().resolve()
    else:
        stem = config_path.stem
        if stem.startswith("train_"):
            stem = stem[len("train_"):]
        output_dir = REPO_ROOT / "experiments" / f"{stem.replace('_', '-')}-auto"

    monitor_dir = output_dir.parent / f"{output_dir.name}-monitor"
    monitor_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(monitor_dir / "monitor.log")
    state_file = monitor_dir / "state.json"
    samples_file = monitor_dir / "gpu_samples.jsonl"

    lock_handle = (monitor_dir / "monitor.lock").open("w")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"another watcher already holds {monitor_dir / 'monitor.lock'}")

    def handle_signal(signum, frame):
        STOPPING["flag"] = True
        log(f"received signal {signum}; stopping after this iteration "
            f"(launched trainings keep running)")

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    state = {
        "started_at": timestamp(),
        "config": str(config_path),
        "output_dir": str(output_dir),
        "monitor_dir": str(monitor_dir),
        "dry_run": args.dry_run,
        "status": "starting",
        "rules": {
            "util_min_pct": args.util_min,
            "util_window_s": args.util_window,
            "mem_half_mib": args.mem_half_mib,
            "mem_rule7_mib": args.mem_rule7_mib,
            "min_free_mib": args.min_free_mib,
            "idle_util": args.idle_util,
            "patience": args.patience,
            "min_improve": args.min_improve,
            "noise_factor": args.noise_factor,
            "extend_epochs": args.extend_epochs,
            "max_epochs": args.max_epochs,
        },
        "jobs": [],
    }
    save_json(state_file, state)
    log(f"watcher started (pid {os.getpid()}) dry_run={args.dry_run} "
        f"config={config_path.name} output={output_dir}")
    log(f"rules: util >= {args.util_min}% over {args.util_window}s, "
        f"mem >= {args.mem_half_mib} MiB or card >= {args.mem_rule7_mib} MiB with 2 procs; "
        f"convergence: patience={args.patience} min_improve={args.min_improve} "
        f"noise_factor={args.noise_factor} "
        f"extend_epochs={args.extend_epochs} max_epochs={args.max_epochs}")

    base_cfg = load_config(config_path)
    cache_ok, cache_msg = (True, "cache check disabled")
    if args.check_cache:
        cache_ok, cache_msg = cache_status(base_cfg)
    log(f"cache: {cache_msg}")

    idle_streak: dict[str, int] = {}
    wait_polls = 0
    jobs_launched = 0
    job: Job | None = None

    # ---------------- adopt a training that is already running --------------- #
    if args.adopt_existing:
        found = find_running_training(output_dir)
        if found:
            cards_now = gpu_cards() or []
            apps_now = compute_apps() or {}
            uuid = gpu_of_pid(apps_now, found["pid"])
            card = card_by_uuid(cards_now, uuid) if uuid else None
            if card is None:
                log(f"found training pid {found['pid']} but cannot map it to a card; "
                    f"falling back to starting a new run")
            else:
                variant = found.get("config")
                if variant and not Path(variant).is_absolute():
                    variant = str((REPO_ROOT / variant).resolve())
                adopted = {
                    # Only the parent: forked dataloader workers repeat the same
                    # cmdline and would inflate the process count in the
                    # rule-6/7 verdict.
                    "pids": [found["pid"]],
                    "config": variant,
                    "epochs": found.get("epochs"),
                    "output_dir": str(output_dir),
                    "step": 0,
                }
                job = Job(card, config_path, output_dir, found.get("epochs"),
                          monitor_dir, adopted=adopted)
                jobs_launched += 1
                job.status = "adopted_running"
                save_json(state_file, {**state, "jobs": [job.summary()],
                                       "status": job.status})
                log(f"adopted running training pid={found['pid']} on GPU "
                    f"{card['index']} ({card['uuid']}) target {job.epochs} epochs")
                log(f"  resume chain: {found.get('resume')}")
                log(f"  config kept for extensions: {job.forced_variant}")
                log(f"  stop mode: {args.stop_mode}, hard ceiling: {args.max_epochs} epochs")
                log(f"  startup grace {args.startup_grace:.0f}s before judging")
                time.sleep(min(args.startup_grace, 30.0))
        else:
            done_now = completed_epochs(output_dir)
            latest = latest_epoch_dir(output_dir)
            if latest is None:
                log("--adopt-existing: no running training and no completed epoch; "
                    "will start a fresh run on the first free card")
            else:
                log(f"--adopt-existing: nothing running, {done_now} epoch(s) saved; "
                    f"will resume from {latest} on the first free card")

    try:
        while not STOPPING["flag"]:
            cards = gpu_cards()
            apps = compute_apps()
            if cards is None or apps is None:
                log("nvidia-smi query failed; retrying")
                time.sleep(args.poll)
                continue

            # ---------------- active job: sample, judge, retune -------------- #
            if job is not None and not job.finished:
                card = card_by_uuid(cards, job.uuid)
                if card is None:
                    log(f"card {job.uuid} disappeared; stopping the job")
                    job.finished = True
                    job.status = "gpu_lost"
                else:
                    job.samples.append((time.time(), card["util"], card["mem_used"]))
                    with samples_file.open("a") as handle:
                        handle.write(json.dumps({
                            "t": timestamp(), "gpu_index": card["index"],
                            "util_pct": card["util"], "mem_used_mib": card["mem_used"],
                            "mem_total_mib": card["mem_total"], "step": job.step,
                            "stacked": job.stacked,
                        }) + "\n")

                    alive = [p for p in job.procs if is_alive(p["pid"])]
                    if not alive:
                        tail = progress_tail(Path(job.procs[-1]["out_dir"])) if job.procs else {}
                        done = sum(completed_epochs(Path(p["out_dir"])) for p in job.procs)
                        if job.epochs and done >= job.epochs:
                            # The epoch target is reached; the convergence
                            # check decides whether this is really the end. It
                            # reads the run dir the training process actually
                            # wrote to, which carries the full history after a
                            # resume (the original output dir may only hold the
                            # pre-resume epochs).
                            run_dir = Path(job.procs[-1]["out_dir"]) if job.procs \
                                else job.output_dir
                            converged, reason, _ = convergence_report(
                                run_dir, args.patience, args.min_improve,
                                noise_factor=args.noise_factor)
                            log(f"epoch target {job.epochs} reached ({done} saved); "
                                f"convergence check: {reason}")
                            if args.stop_mode == "epochs":
                                converged = False
                                if done >= args.max_epochs:
                                    log(f"--stop-mode epochs: hard limit --max-epochs "
                                        f"{args.max_epochs} reached; stopping")
                                    job.finished = True
                                    job.status = "finished_max_epochs"
                                    job.epochs = done
                            if not job.finished and converged:
                                log(f"converged -> job finished ({done} epoch(s) saved)")
                                job.finished = True
                                job.status = "finished_converged"
                            elif not job.finished and done >= args.max_epochs:
                                log(f"metric still improving but hard limit "
                                    f"--max-epochs {args.max_epochs} reached; stopping")
                                job.finished = True
                                job.status = "finished_max_epochs"
                            elif not job.finished:
                                new_target = min(done + args.extend_epochs, args.max_epochs)
                                log(f"extending target to {new_target} epochs "
                                    f"(+{args.extend_epochs}, stop_mode={args.stop_mode})")
                                job.epochs = new_target
                                job.extend_count += 1
                                job.status = "extending"
                                # Extending is a planned continuation, not a
                                # crash: relaunch right away from the latest
                                # checkpoint instead of routing through the
                                # death counter, which would eventually mark
                                # the job failed mid-way through a long run.
                                resume = latest_epoch_dir(run_dir)
                                if resume is None:
                                    log("no completed epoch to resume from; stopping")
                                    job.finished = True
                                    job.status = "failed_no_checkpoint"
                                else:
                                    log(f"resuming from {resume} for target {job.epochs}")
                                    job.procs = []
                                    launch(job, apply_step(job.base_cfg, job.step, 0), 0,
                                           "a", args, log)
                                    job.deaths = 0
                                    job.samples.clear()
                                    job.bad_judgements = 0
                                    job.started_at = time.time()
                                    save_json(state_file, {**state,
                                                           "jobs": [job.summary()],
                                                           "status": job.status})
                                    time.sleep(args.sample_interval)
                                    continue
                        elif job.deaths >= args.max_attempts:
                            log(f"job failed: process keeps exiting (deaths={job.deaths}); "
                                f"last progress {tail}")
                            job.finished = True
                            job.status = "failed"
                        else:
                            job.deaths += 1
                            log(f"process exited early (death {job.deaths}); last progress {tail}")
                            job.procs = []
                            log(f"relaunching with tuning step {job.step}"
                                + (" (stacked)" if job.stacked else ""))
                            launch(job, apply_step(job.base_cfg, job.step, 0), 0, "a",
                                   args, log)
                            if job.stacked:
                                launch(job, apply_step(job.base_cfg, job.step, 1), 1, "b",
                                       args, log)
                            job.samples.clear()
                            job.bad_judgements = 0
                            job.started_at = time.time()
                            job.status = "relaunched"
                        save_json(state_file, {**state, "jobs": [job.summary()],
                                               "status": job.status})
                        time.sleep(args.sample_interval)
                        continue

                    if time.time() - job.started_at < args.warmup:
                        job.status = "warming_up"
                        save_json(state_file, {**state, "jobs": [job.summary()],
                                               "status": job.status})
                        time.sleep(args.sample_interval)
                        continue

                    verdict = judge(job, card, args)
                    if not verdict.get("ready"):
                        time.sleep(args.sample_interval)
                        continue
                    job.last_metrics = verdict
                    job.verdicts.append(verdict)
                    log(f"verdict: util={verdict['mean_util_pct']}% "
                        f"mem={verdict['mean_mem_mib']} MiB card={verdict['card_mem_mib']} MiB "
                        f"procs={verdict['processes']} step={job.step} stacked={job.stacked} "
                        f"util_ok={verdict['util_ok']} mem_ok={verdict['mem_ok']}"
                        + (" (rule 7 waiver)" if verdict.get("rule7_waiver") else ""))

                    if verdict["compliant"]:
                        job.good_judgements += 1
                        job.bad_judgements = 0
                        if not job.compliant:
                            log("compliant: rules 6/7 satisfied; monitoring only")
                        job.compliant = True
                        job.status = "running_compliant"
                    else:
                        job.compliant = False
                        job.bad_judgements += 1
                        if job.bad_judgements >= args.grace and not job.non_compliant:
                            retune(job, verdict, args, log)
                        job.status = "running_below_target"
                    save_json(state_file, {**state, "jobs": [job.summary()],
                                           "status": job.status})
                    time.sleep(args.sample_interval)
                    continue

            # ---------------- no active job: look for a free card ------------- #
            if job is not None and job.finished:
                if jobs_launched >= args.max_jobs and not args.keep_watching:
                    log(f"job ended with status={job.status}; watcher exiting")
                    break

            if jobs_launched >= args.max_jobs:
                state["status"] = "all_jobs_launched"
                save_json(state_file, {**state, "jobs": [job.summary()] if job else []})
                time.sleep(args.poll)
                continue

            if args.check_cache and not cache_ok:
                cache_ok, cache_msg = cache_status(base_cfg)
                if not cache_ok:
                    log(f"waiting for cache: {cache_msg}")
                    time.sleep(args.poll)
                    continue
                log(f"cache ready: {cache_msg}")

            chosen = None
            for card in cards:
                if args.gpu_index and card["index"] not in args.gpu_index:
                    continue
                if args.gpu_uuid and card["uuid"] != args.gpu_uuid:
                    continue
                own_pids = {str(p["pid"]) for p in (job.procs if job else [])}
                foreign = [a for a in apps.get(card["uuid"], [])
                           if a["pid"] not in own_pids]
                free_mib = card["mem_total"] - card["mem_used"]
                busy = bool(foreign) or card["util"] > args.idle_util or free_mib < args.min_free_mib
                if busy:
                    idle_streak[card["uuid"]] = 0
                    continue
                idle_streak[card["uuid"]] = idle_streak.get(card["uuid"], 0) + 1
                if idle_streak[card["uuid"]] >= max(1, args.idle_samples):
                    chosen = card
                    break
            if chosen is None:
                state["status"] = "waiting_for_gpu"
                wait_polls += 1
                if wait_polls % max(1, args.status_every) == 1:
                    log("cards: " + " | ".join(
                        f"gpu{c['index']} {c['mem_used']}/{c['mem_total']}MiB "
                        f"util={c['util']:.0f}% apps={len(apps.get(c['uuid'], []))}"
                        for c in cards))
                save_json(state_file, {**state, "jobs": [job.summary()] if job else []})
                time.sleep(args.poll)
                continue

            free_mib = chosen["mem_total"] - chosen["mem_used"]
            log(f"GPU {chosen['index']} ({chosen['uuid']}) is free: "
                f"{free_mib} MiB free, util {chosen['util']}%")
            if args.dry_run:
                log("--dry-run: would launch the assessor here; exiting")
                break

            done_now = completed_epochs(output_dir)
            latest = latest_epoch_dir(output_dir)
            if args.adopt_existing and latest is not None:
                # Continue the saved run instead of discarding it: keep the
                # config recorded next to the checkpoints (its signature must
                # match training_state.pt) and resume from the newest epoch.
                job = Job(chosen, config_path, output_dir, None, monitor_dir)
                job.resume_latest = True
                saved_cfg = output_dir / "config.yaml"
                if saved_cfg.is_file():
                    job.forced_variant = saved_cfg
                job.step = MAX_CONFIG_STEP
                job.extend_count = 1  # keep launch() on the resume path
                job.epochs = min(done_now + args.extend_epochs, args.max_epochs)
                jobs_launched += 1
                launch(job, apply_step(job.base_cfg, job.step, 0), 0, "a", args, log)
                job.status = "resumed"
                log(f"resuming {done_now} epoch(s) from {latest} on GPU "
                    f"{chosen['index']} with target {job.epochs} epochs")
            else:
                job = Job(chosen, config_path, output_dir, args.epochs, monitor_dir)
                jobs_launched += 1
                launch(job, apply_step(job.base_cfg, 0, 0), 0, "a", args, log)
                job.status = "launched"
            save_json(state_file, {**state, "jobs": [job.summary()], "status": job.status})
            log(f"startup grace {args.startup_grace:.0f}s before the compliance checks begin")
            time.sleep(args.startup_grace)
            alive = [p for p in job.procs if is_alive(p["pid"])]
            if not alive:
                log("process died during startup; see the run log")
                log_dir = Path(job.procs[0]["log"]) if job.procs else None
                if log_dir and log_dir.is_file():
                    log("--- last 20 lines ---")
                    for line in log_dir.read_text().splitlines()[-20:]:
                        log(f"  | {line}")
                job.finished = True
                job.status = "failed_startup"
                save_json(state_file, {**state, "jobs": [job.summary()],
                                       "status": job.status})
                if jobs_launched >= args.max_jobs and not args.keep_watching:
                    break
                job = None
            continue
    finally:
        state["stopped_at"] = timestamp()
        state["status"] = state.get("status", "stopped")
        save_json(state_file, {**state, "jobs": [job.summary()] if job else []})
        log("watcher stopped")
        lock_handle.close()
    return 0


def retune(job: Job, verdict: dict, args, log) -> None:
    """Adjust the run so the card reaches the rule-6/7 targets."""
    if job.adopted:
        # Only supervision was requested for this run; starting a tuned sibling
        # on the same card would contend with a process we do not own.
        job.non_compliant = True
        job.status = "below_target_keeping_run"
        log(f"adopted run is below target (util={verdict['mean_util_pct']}%, "
            f"mem={verdict['mean_mem_mib']} MiB); monitoring only, not retuning")
        return
    done = sum(completed_epochs(Path(p["out_dir"])) for p in job.procs)
    if done > 0:
        log(f"below target but {done} epoch(s) already saved; not retuning "
            f"(would discard progress)")
        job.non_compliant = True
        job.status = "below_target_keeping_run"
        return

    if job.step < MAX_CONFIG_STEP:
        job.step += 1
        log(f"below target -> restarting with tuning step {job.step} "
            f"(util={verdict['mean_util_pct']}% mem={verdict['mean_mem_mib']} MiB)")
        stop_processes(job, log)
        job.samples.clear()
        job.bad_judgements = 0
        job.started_at = time.time()
        launch(job, apply_step(job.base_cfg, job.step, 0), 0, "a", args, log)
        job.status = "retuned"
        return

    if not job.stacked:
        # rule 7: a second process on the same card lifts the card total past
        # 2/3, which waives the single-process half-memory rule and adds util.
        job.stacked = True
        log("config ladder exhausted -> stacking a second process on the same card "
            f"(rule 7: card total >= {args.mem_rule7_mib} MiB waives the half rule)")
        job.bad_judgements = 0
        job.started_at = time.time()
        job.samples.clear()
        launch(job, apply_step(job.base_cfg, job.step, 1), 1, "b", args, log)
        job.status = "stacked"
        return

    job.non_compliant = True
    log(f"still below target after the full ladder and stacking "
        f"(util={verdict['mean_util_pct']}%, mem={verdict['mean_mem_mib']} MiB); "
        f"leaving the run in place and monitoring only")
    job.status = "below_target_keeping_run"


if __name__ == "__main__":
    raise SystemExit(main())
