"""Compare VRT spatial tiles using the production worker and fixed REDS clips."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from baseline.media import read_media
from baseline.evaluation import METRICS, evaluate_frames
from baseline.iqa import IQAMetrics
from baseline.tools.local import _worker_env, resolve_path

MANIFEST = ROOT / "data/benchmark/identifier-reds-v4/test_temporal_same_geometry.jsonl"
CONFIG = ROOT / "configs/ablations/innovation1/A.yaml"
CASES = [
    ("vrt_deblur", "179-v4-test-00-temporal", 48, "blur"),
    ("vrt_denoise", "066-v4-test-14-temporal", 12, "noise"),
    ("vrt_deblur", "043-v4-test-08-temporal", 8, "blur"),
    ("vrt_denoise", "115-v4-test-12-temporal", 56, "noise"),
]
TILES = (64, 96, 128, 160, 192)
COUNT = 12
MIN_FREE_MIB = 30000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def psnr(frames, reference):
    return statistics.fmean(
        -10 * np.log10(float(np.mean(np.square(np.subtract(f, g, dtype=np.float32)),
                                     dtype=np.float64)) / 65025.0 + 1e-8)
        for f, g in zip(frames, reference, strict=True))


def tile_count(n, tile, overlap):
    return len(range(0, max(0, n - tile), tile - overlap)) + 1


def inventory():
    rows = {r["id"]: r for r in map(json.loads, MANIFEST.read_text().splitlines())}
    models = yaml.safe_load(CONFIG.read_text())["toolbox"]["models"]
    cases = []
    for tool, case_id, start, degradation in CASES:
        row = rows[case_id]
        assert row["same_geometry"] and row["input_shape"] == [720, 1280, 3] and row["fps"] == 24
        end = start + COUNT
        severity = next(s["severities"][degradation] for s in row["segments"]
                        if s["input_start"] <= start and end <= s["input_end"])
        case = dict(tool=tool, id=case_id, start=start, end=end, active_severity=severity)
        for key, folder in (("input", row["input"]), ("gt", row["gt"])):
            paths = sorted(Path(folder).glob("*.png"))
            assert len(paths) == 100, folder
            case[key] = [str(p.resolve()) for p in paths[start:end]]
        for path in ("repo", "python", "checkpoint", "spynet_checkpoint"):
            assert resolve_path(models[tool][path]).exists(), models[tool][path]
        cases.append(case)
    return cases, models


def smi(*args):
    return subprocess.check_output(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                                   text=True, timeout=12).splitlines()


def available(preferred, allow_shared=False, max_used_mib=None, min_free_mib=MIN_FREE_MIB):
    devices = smi("--query-gpu=index,uuid,memory.free,utilization.gpu,memory.used")
    users = smi("--query-compute-apps=gpu_uuid,pid")
    occupied = {line.split(",")[0].strip() for line in users if "," in line}
    for line in devices:
        index, uuid, free, util, used = [x.strip() for x in line.split(",")]
        if preferred and preferred not in (index, uuid):
            continue
        if max_used_mib is not None and used.isdigit():
            if int(used) < max_used_mib:
                return uuid
            continue
        if free.isdigit() and util.isdigit():
            if int(free) >= min_free_mib and (
                    (allow_shared and int(util) <= 50) or
                    (not allow_shared and uuid not in occupied and int(util) <= 10)):
                return uuid
    return None


@contextmanager
def reserve_gpu(preferred, wait, allow_shared=False, max_used_mib=None,
                min_free_mib=MIN_FREE_MIB):
    # This lock coordinates concurrent sweeps in this workspace only.
    locks = ROOT / "experiments" / ".gpu-wait-locks"
    locks.mkdir(exist_ok=True)
    while True:
        try:
            gpu = available(preferred, allow_shared=allow_shared,
                            max_used_mib=max_used_mib, min_free_mib=min_free_mib)
        except (OSError, subprocess.SubprocessError) as exc:
            if not wait:
                raise
            print(f"GPU query failed: {exc}", flush=True)
            gpu = None
        if gpu:
            with (locks / (gpu + ".lock")).open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    time.sleep(3)
                    if available(gpu, allow_shared=allow_shared,
                                 max_used_mib=max_used_mib,
                                 min_free_mib=min_free_mib) == gpu:
                        yield gpu
                        return
        if not wait:
            raise RuntimeError("No GPU satisfies the configured memory availability rule")
        print("Waiting for an idle GPU", time.strftime("%Y-%m-%dT%H:%M:%S%z"), flush=True)
        time.sleep(30)


def group_mib(gpu, pgid):
    used = 0
    for line in smi("-i", gpu, "--query-compute-apps=pid,used_memory"):
        if "," not in line:
            continue
        pid, mib = [s.strip() for s in line.split(",")]
        try:
            if os.getpgid(int(pid)) == pgid:
                used += int(mib)
        except (ValueError, ProcessLookupError):
            continue
    return used


def foreign_compute(gpu, pgid):
    for line in smi("-i", gpu, "--query-compute-apps=pid,used_memory"):
        if "," not in line:
            continue
        try:
            if os.getpgid(int(line.split(",")[0].strip())) != pgid:
                return True
        except (ValueError, ProcessLookupError):
            continue
    return False


def run_worker(case, cfg, tile, gpu, log, scorer, metric_device):
    cfg = dict(cfg, tile=[40, tile, tile], tile_overlap=[2, 8, 8])
    worker = ROOT / "src/baseline/tools/worker.py"
    env = _worker_env(cfg)
    env.update(CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    with TemporaryDirectory(prefix="vrt-tile-sweep-") as temp:
        folder = Path(temp)
        source, output = folder / "input", folder / "output"
        source.mkdir()
        for index, fname in enumerate(case["input"]):
            (source / f"{index:06d}.png").symlink_to(fname)
        save(source / "metadata.json", {"fps": 24})
        cmd = [str(resolve_path(cfg["python"])), "-Bu", str(worker), "--name", case["tool"],
               "--config", json.dumps(cfg), "--input", str(source), "--output", str(output)]
        peak, shared, timed_out = 0, False, False
        print("Running", case["tool"], case["id"], tile, flush=True)
        started = time.monotonic()
        with log.open("w") as stream:
            proc = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=stream,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while proc.poll() is None:
                    try:
                        peak = max(peak, group_mib(gpu, proc.pid))
                        shared = shared or foreign_compute(gpu, proc.pid)
                    except (OSError, subprocess.SubprocessError):
                        pass
                    if time.monotonic() - started > cfg.get("timeout", 1800):
                        timed_out = True
                        break
                    time.sleep(1)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
        inference_seconds = time.monotonic() - started
        result = dict(tool=case["tool"], id=case["id"], tile=tile, gpu=gpu,
                      model_calls=tile_count(720, tile, 8) * tile_count(1280, tile, 8),
                      seconds=inference_seconds, inference_seconds=inference_seconds,
                      peak_worker_mib=peak or None,
                      foreign_compute_seen=shared, log=str(log), status="error")
        if timed_out or proc.returncode:
            result["error"] = "timeout" if timed_out else log.read_text(errors="replace")[-3000:]
            return result
        try:
            frames, fps = read_media(output)
            gt = [cv2.imread(f) for f in case["gt"]]
            original = [cv2.imread(f) for f in case["input"]]
            if len(frames) != COUNT or fps != 24 or frames[0].shape != (720, 1280, 3):
                raise ValueError("output geometry changed")
            # Optional pyiqa metrics must never trigger an implicit checkpoint
            # download during a long VRT sweep. Compute the locally available
            # full-reference metrics and record unavailable metrics as null.
            import baseline.evaluation as evaluation_module
            from baseline.iqa import OPTIONAL_METRICS, weights_present
            optional_names = set(METRICS) - {"psnr", "ssim"}
            available_metrics = tuple(name for name in METRICS
                                      if name not in optional_names or
                                      (name in OPTIONAL_METRICS and weights_present(name)))
            missing_metrics = [name for name in METRICS if name not in available_metrics]
            original_metric_names = evaluation_module.METRICS
            evaluation_module.METRICS = available_metrics
            metric_started = time.monotonic()
            try:
                evaluated = evaluate_frames(frames, gt, device=metric_device, scorer=scorer,
                                            alignment="strict", sample_stride=1)
            finally:
                evaluation_module.METRICS = original_metric_names
            metric_seconds = time.monotonic() - metric_started
            computed = evaluated["metrics"]
            complete_metrics = {name: computed.get(name) for name in METRICS}
            result.update(status="ok", metrics=complete_metrics,
                          metrics_available=list(available_metrics), metrics_unavailable=missing_metrics,
                          metric_seconds=metric_seconds, metric_device=metric_device,
                          psnr_db=evaluated["metrics"]["psnr"],
                          raw_input_psnr_db=psnr(original, gt),
                          metric_aggregation=evaluated["aggregation"],
                          metric_frame_count=evaluated["frame_count"])
        except ValueError as exc:
            result["error"] = str(exc)
        return result


def summarize(output, results):
    report = {}
    for tool in sorted({r["tool"] for r in results}):
        by_tile = {tile: {r["id"]: r for r in results
                          if r["tool"] == tool and r["tile"] == tile and r["status"] == "ok"}
                   for tile in TILES}
        common = set.intersection(*(set(group) for group in by_tile.values()))
        groups = []
        for tile, records in by_tile.items():
            matched_64 = sorted(records.keys() & by_tile[64].keys())
            pairs = [(records[k], by_tile[64][k]) for k in matched_64]
            timed = [(r, base) for r, base in pairs
                     if not r["foreign_compute_seen"] and not base["foreign_compute_seen"]]
            metric_means = {}
            metric_deltas = {}
            for metric in METRICS:
                values = [records[k]["metrics"].get(metric) for k in sorted(common)]
                values = [value for value in values if value is not None]
                deltas = [(r["metrics"].get(metric), base["metrics"].get(metric))
                          for r, base in pairs]
                deltas = [after - before for after, before in deltas
                          if after is not None and before is not None]
                metric_means[metric] = statistics.fmean(values) if values else None
                metric_deltas[metric] = statistics.fmean(deltas) if deltas else None
            groups.append(dict(tile=tile, succeeded=len(records),
                               failed=sum(r["tool"] == tool and r["tile"] == tile and
                                          r["status"] != "ok" for r in results),
                               common_cases=len(common),
                               common_mean_metrics=metric_means,
                               paired_vs_64=len(pairs), paired_delta_vs_64=metric_deltas,
                               uncontended_speed_pairs=len(timed),
                               paired_mean_inference_seconds=statistics.fmean(r["inference_seconds"] for r, b in timed)
                               if timed else None,
                               speedup_vs_64=sum(b["inference_seconds"] for r, b in timed) /
                               sum(r["inference_seconds"] for r, b in timed) if timed else None,
                               peak_worker_mib=max((r["peak_worker_mib"] or 0 for r in records.values()),
                                                   default=0) or None))
        report[tool] = groups
    save(output / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--gpu", help="GPU index or UUID. Default searches all cards.")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--metric-device", choices=("cpu", "cuda:0"), default="cpu",
                        help="Device used for the six per-frame quality metrics")
    parser.add_argument("--allow-shared-gpu", action="store_true",
                        help="Allow other compute processes when the selected card has free memory and <=50%% utilization")
    parser.add_argument("--max-used-mib", type=int,
                        help="Treat any card using less than this many MiB as available")
    parser.add_argument("--min-free-mib", type=int, default=MIN_FREE_MIB,
                        help="Minimum free memory for normal/shared GPU leasing")
    parser.add_argument("--tile", dest="selected_tiles", type=int, choices=TILES, action="append",
                        help="Run only this spatial tile size. Repeat to select several sizes.")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cases, models = inventory()
    info = dict(cases=[{k: v for k, v in c.items() if k not in ("input", "gt")} for c in cases],
                frame_count=COUNT, spatial_resolution=[720, 1280], fps=24,
                spatial_tiles=list(TILES), temporal_tile=40, overlap=[2, 8, 8],
                manifest_sha256=sha(MANIFEST), config_sha256=sha(CONFIG),
                denoise_note="Production VRT CLI adds fixed-seed sigma=10 noise to the supplied degraded clip.",
                metrics=list(METRICS),
                metric_directions={name: ("lower" if name == "lpips" else "higher") for name in METRICS},
                metric_aggregation="arithmetic mean over every output frame, using the shared baseline evaluator",
                metric_device=args.metric_device,
                allow_shared_gpu=args.allow_shared_gpu,
                max_used_mib=args.max_used_mib,
                min_free_mib=args.min_free_mib,
                psnr="mean per-frame PSNR, full 720p frames, aligned against original REDS GT")
    print(json.dumps(info, indent=2), flush=True)
    for c in cases:
        for key in ("input", "gt"):
            arr = cv2.imread(c[key][0])
            assert arr is not None and arr.shape == (720, 1280, 3), c["id"]
    if args.check:
        return
    if args.out is None:
        parser.error("--out is required except for --check")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        existing = out / "protocol.json"
        preferred = args.gpu
        if existing.exists():
            old = json.loads(existing.read_text())
            resource_fields = {"gpu", "max_used_mib", "min_free_mib", "allow_shared_gpu"}
            old_comparable = {k: v for k, v in old.items() if k not in resource_fields}
            new_comparable = {k: v for k, v in info.items() if k not in resource_fields}
            if old_comparable != new_comparable:
                raise RuntimeError("Existing run uses a different benchmark protocol")
            if args.gpu:
                preferred = args.gpu
            elif args.max_used_mib is not None:
                preferred = None  # a resumed dynamic-card run may use any idle card
            else:
                preferred = old["gpu"]
        save(out / "state.json", {"status": "waiting_gpu", "pid": os.getpid()})
        with reserve_gpu(preferred, args.wait, allow_shared=args.allow_shared_gpu,
                         max_used_mib=args.max_used_mib,
                         min_free_mib=args.min_free_mib) as gpu:
            save(existing, dict(info, gpu=gpu))
            scorer = IQAMetrics(device=args.metric_device)
            results = []
            run_tiles = tuple(dict.fromkeys(args.selected_tiles or TILES))
            for case in cases:
                for tile in run_tiles:
                    stem = f'{case["tool"]}_{case["id"]}_{tile}'
                    record = out / (stem + ".json")
                    save(out / "state.json", dict(status="running", pid=os.getpid(), gpu=gpu,
                                                  case=case["id"], tool=case["tool"], tile=tile,
                                                  finished=len(results), total=len(cases) * len(run_tiles)))
                    result = json.loads(record.read_text()) if record.exists() else run_worker(
                        case, models[case["tool"]], tile, gpu, out / (stem + ".log"),
                        scorer, args.metric_device)
                    save(record, result)
                    print(json.dumps(result), flush=True)
                    results.append(result)
                    persisted = []
                    for path in out.glob("*.json"):
                        if path.name in {"protocol.json", "state.json", "summary.json"}:
                            continue
                        try:
                            row = json.loads(path.read_text())
                        except (OSError, json.JSONDecodeError):
                            continue
                        if {"tool", "id", "tile", "status"}.issubset(row):
                            persisted.append(row)
                    summarize(out, persisted)
            save(out / "state.json", dict(status="finished", pid=os.getpid(), gpu=gpu,
                                          total=len(results), succeeded=sum(r["status"] == "ok" for r in results),
                                          tile_sizes=list(run_tiles)))


if __name__ == "__main__":
    main()
