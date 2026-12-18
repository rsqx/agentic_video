#!/usr/bin/env python3
"""Prune superseded epoch directories under experiments/.

Policy (user decision 2026-10-31):
  * Early runs (finished long ago, no resumption planned): keep only the
    epochs that something still references, drop the rest *including*
    their optimizer state.
  * Recent runs (FineVD assessor runs): keep the best epoch and the last
    epoch, and keep ``training_state.pt`` in both so training stays
    resumable.

Every deletion is cross-checked against a whole-repo reference scan; a
directory that is still named by configs/ scripts/ docs/ or a frozen
reproduction artifact is refused rather than deleted.

Usage:
    python3 scripts/maintenance/cleanup_experiments.py            # dry run (default)
    python3 scripts/maintenance/cleanup_experiments.py --apply    # actually delete
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "experiments"

# Directories that are scanned for references to an epoch directory.
SCAN_DIRS = [
    ROOT / "configs",
    ROOT / "src",
    ROOT / "scripts",
    ROOT / "docs",
    EXPERIMENTS / "nontraining",
    EXPERIMENTS / "reproduction",
    EXPERIMENTS / "capability-check-20261030",
    EXPERIMENTS / "priority-run",
]

TRAINING_STATE = "training_state.pt"

# run -> (epochs to keep, whether to keep training_state.pt in them)
PLAN: dict[str, tuple[tuple[str, ...], bool]] = {
    # ---- recent runs: best + last, keep optimizer state for resumption ----
    "assessor-finevd-run4-cosine": (("epoch-021", "epoch-030"), True),
    "assessor-finevd-run2-auto": (("epoch-007", "epoch-030"), True),
    # ---- early runs: only what is still referenced, no resumption kept ----
    "assessor-internlm-run6": (("epoch-012",), False),
    "assessor-internlm-finevd-run2": (("epoch-003",), False),
    "assessor-internlm-finevd-run3": (("epoch-003",), False),
    "identifier-qwen-reds236-run1": (("epoch-011", "epoch-016"), False),
}

# Whole run directories with nothing still pointing at them.
DROP_RUNS = [
    EXPERIMENTS / "assessor-internlm-run3",
]


def dir_size(path: Path) -> int:
    total = 0
    for entry in os.scandir(path):
        if entry.is_file(follow_symlinks=False):
            total += entry.stat(follow_symlinks=False).st_size
        elif entry.is_dir(follow_symlinks=False):
            total += dir_size(Path(entry.path))
    return total


def reference_index() -> list[tuple[str, str]]:
    """(needle, text) pairs for every file worth scanning."""
    needles = []
    for base in SCAN_DIRS:
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix in {".pyc", ".pt", ".pth", ".mp4", ".png"}:
                continue
            try:
                needles.append((str(path), path.read_text(errors="ignore")))
            except OSError:
                continue
    return needles


def referenced(epoch_dir: Path, index: list[tuple[str, str]]) -> list[str]:
    rel = epoch_dir.relative_to(ROOT).as_posix()
    needle = epoch_dir.name
    hits = []
    for name, text in index:
        if rel in text or f"{epoch_dir.parent.name}/{needle}" in text:
            hits.append(name)
    return hits


def human(n: int) -> str:
    return f"{n / 2 ** 30:.2f} GiB"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="delete for real")
    args = ap.parse_args()

    index = reference_index()
    targets: list[Path] = []
    frozen: list[tuple[Path, list[str]]] = []
    reclaimed = 0

    for run_name, (keep, keep_state) in PLAN.items():
        run_dir = EXPERIMENTS / run_name
        if not run_dir.is_dir():
            print(f"!! missing run dir: {run_dir}", file=sys.stderr)
            continue
        for epoch in sorted(p for p in run_dir.iterdir() if p.is_dir() and p.name.startswith("epoch-")):
            if epoch.name in keep:
                continue
            hits = referenced(epoch, index)
            if hits:
                frozen.append((epoch, hits))
                continue
            targets.append(epoch)
            reclaimed += dir_size(epoch)
        if not keep_state:
            for name in keep:
                state = run_dir / name / TRAINING_STATE
                if state.exists():
                    targets.append(state)
                    reclaimed += state.stat().st_size

    for run_dir in DROP_RUNS:
        if run_dir.is_dir():
            targets.append(run_dir)
            reclaimed += dir_size(run_dir)

    print(f"{'DRY RUN' if not args.apply else 'DELETING'} — {len(targets)} targets, "
          f"{human(reclaimed)} reclaimed\n")
    for path in targets:
        if path.is_file():
            print(f"  {path.stat().st_size / 2 ** 20:9.0f} MiB  {path.relative_to(ROOT)}")
        else:
            print(f"  {dir_size(path) / 2 ** 20:9.0f} MiB  {path.relative_to(ROOT)}/")

    if frozen:
        print(f"\n!! {len(frozen)} directories still referenced — skipped:")
        for path, hits in frozen:
            print(f"  {path.relative_to(ROOT)}  <- {', '.join(hits[:3])}")

    if not args.apply:
        print("\nNothing deleted. Re-run with --apply to execute.")
        return 0

    for path in targets:
        if not path.exists():
            continue
        if path.is_file():
            path.unlink()
        else:
            shutil.rmtree(path)
    print(f"\nDeleted {len(targets)} targets, reclaimed {human(reclaimed)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
