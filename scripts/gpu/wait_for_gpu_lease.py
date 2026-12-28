#!/usr/bin/env python3
"""Standalone stronger GPU waiter for the all-video-restoration benchmark.

It owns the GPU lease (workspace per-uuid flock, persistent state, JSON-lines
log) and then launches the benchmark with ``CUDA_VISIBLE_DEVICES`` pinned to
the leased UUID. If the benchmark exits non-zero, the lease is released and the
waiter goes back to waiting, so a lost card or transient failure does not need
an operator at 3am.

State / log files default to ``<output>/gpu-waiter-state.json`` and
``<output>/gpu-waiter.log`` so the run directory is self-describing.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from baseline.gpu_lease import (GpuLease, GpuQueryError, LeaseCriteria,  # noqa: E402
                                LeaseTimeout, NoGpuAvailable)

DEFAULT_PYTHON = "/data1/rrj/conda_envs/agentic_video/bin/python"
BENCHMARK = ROOT / "scripts/run/test_all_video_restoration_models.py"
TIER_DEFAULTS = {
    "light": {"min_free_mib": 12288, "allow_shared": True},
    "heavy": {"min_free_mib": 24576, "allow_shared": False},
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", default="experiments/all-video-restoration-v1")
    p.add_argument("--gpu", default=None,
                   help="Optional GPU index or UUID; default waits for any card")
    p.add_argument("--tier", choices=("light", "heavy", "all"), default="all",
                   help="Run light models first (shared card, >=12 GiB free), then "
                        "heavy models (empty card, >=24 GiB free). 'light'/'heavy' "
                        "restricts the run to one tier")
    p.add_argument("--min-free-mib", type=int, default=None,
                   help="Override the tier's free-memory threshold")
    p.add_argument("--poll-seconds", type=float, default=30.0)
    p.add_argument("--idle-confirmations", type=int, default=2)
    p.add_argument("--max-wait-seconds", type=float, default=None)
    p.add_argument("--allow-shared", action="store_true")
    p.add_argument("--shared-max-utilization", type=float, default=50.0)
    p.add_argument("--no-wait", action="store_true",
                   help="Exit 3 instead of waiting if no card is available")
    p.add_argument("--max-restarts", type=int, default=3,
                   help="How many times to re-acquire after a non-zero child exit")
    p.add_argument("--python", default=DEFAULT_PYTHON)
    p.add_argument("--benchmark", default=str(BENCHMARK))
    p.add_argument("benchmark_args", nargs=argparse.REMAINDER,
                   help="Arguments forwarded to the benchmark after --")
    return p.parse_args()


def run_tier(args, tier, output, forwarded, lease):
    defaults = TIER_DEFAULTS[tier]
    criteria = LeaseCriteria(
        min_free_mib=args.min_free_mib if args.min_free_mib is not None else defaults["min_free_mib"],
        allow_shared=args.allow_shared or defaults["allow_shared"],
        shared_max_utilization=args.shared_max_utilization,
        gpu=str(args.gpu) if args.gpu is not None else None,
        idle_confirmations=args.idle_confirmations,
        poll_seconds=args.poll_seconds,
    )
    lease.criteria = criteria
    attempt = 0
    while True:
        attempt += 1
        try:
            acquired = lease.acquire(no_wait=args.no_wait,
                                     max_wait_seconds=args.max_wait_seconds)
        except (NoGpuAvailable, LeaseTimeout, GpuQueryError) as error:
            print(json.dumps({"stage": "no_gpu", "tier": tier, "error": str(error)}),
                  flush=True)
            return 3
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = acquired.uuid
        env["LEASED_GPU_UUID"] = acquired.uuid
        command = [args.python, "-u", args.benchmark, "--output", str(output),
                   "--gpu", str(acquired.index), "--tier", tier, *forwarded]
        log_path = output / "benchmark.log"
        print(json.dumps({"stage": "launching", "tier": tier,
                          "gpu_index": acquired.index, "gpu_uuid": acquired.uuid,
                          "attempt": attempt, "command": command}), flush=True)
        with log_path.open("a") as stream:
            child = subprocess.Popen(command, cwd=ROOT, env=env,
                                     stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            returncode = child.wait()
        lease.release(reason=f"benchmark exit {returncode}")
        if returncode == 0:
            lease.finish("tier_done", tier=tier, attempts=attempt)
            print(json.dumps({"stage": "tier_done", "tier": tier,
                              "returncode": 0}), flush=True)
            return 0
        if attempt >= args.max_restarts:
            lease.finish("failed", tier=tier, attempts=attempt, returncode=returncode)
            print(json.dumps({"stage": "failed", "tier": tier,
                              "returncode": returncode, "attempts": attempt}), flush=True)
            return returncode
        print(json.dumps({"stage": "retry", "tier": tier,
                          "returncode": returncode, "attempt": attempt}), flush=True)
        time.sleep(10)


def main():
    args = parse_args()
    forwarded = args.benchmark_args
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    lease = GpuLease(
        LeaseCriteria(),
        name="wait-for-gpu-lease",
        state_path=output / "gpu-waiter-state.json",
        log_path=output / "gpu-waiter.log",
    )
    tiers = ["light", "heavy"] if args.tier == "all" else [args.tier]
    for tier in tiers:
        code = run_tier(args, tier, output, forwarded, lease)
        if code != 0:
            lease.finish("failed", tier=tier, returncode=code)
            return code
    lease.finish("finished", tiers=tiers)
    print(json.dumps({"stage": "finished", "tiers": tiers}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
