#!/usr/bin/env python3
"""Delete datasets under /data0/rrj/datasets that nothing in the project reads.

The list below was agreed after a per-dataset reference scan.  Every entry is
re-checked before deletion: if any file under the project still names the
absolute dataset path, that entry is refused rather than deleted.

REDS4 is deliberately NOT in the list -- docs/IDENTIFIER_TRAINING.md and
scripts/data/prepare_identifier_data.py reserve sequences 000/011/015/020 as a
held-out external test set, so it is kept even though no code reads it.

    python3 scripts/maintenance/cleanup_unreferenced_datasets.py            # dry run
    python3 scripts/maintenance/cleanup_unreferenced_datasets.py --apply    # delete
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASETS = Path("/data0/rrj/datasets")

TARGETS = [
    "DF2K_raw",            # SR training sets -- the pipeline only infers
    "vimeo90k_triplet",    # VFI benchmark, parquet shards
    "DIV2K_Flicker2K",     # SR benchmark
    "reds-val-test",       # REDS SR test zips, never extracted
    "_vrt_testsets",       # VRT preprocessed REDS4/UDM10/Vid4/DVD10 tarballs
    "lol",                 # low-light set, plus a duplicate zip of its own tree
    "udm10",               # VSR BDx4 benchmark
    "vid4",                # VSR benchmark, plus a duplicate zip
]

SCAN = ["configs", "data", "scripts", "src", "docs", "tests", "external"]


def dir_size(path: Path) -> int:
    total = 0
    for entry in os.scandir(path):
        if entry.is_file(follow_symlinks=False):
            total += entry.stat(follow_symlinks=False).st_size
        elif entry.is_dir(follow_symlinks=False):
            total += dir_size(Path(entry.path))
    return total


def still_referenced(path: Path) -> list[str]:
    result = subprocess.run(
        ["grep", "-rl", str(path)] + [str(ROOT / d) for d in SCAN if (ROOT / d).exists()],
        capture_output=True, text=True,
    )
    return [line for line in result.stdout.splitlines() if line]


def human(n: int) -> str:
    return f"{n / 2 ** 30:.2f} GiB"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    going: list[tuple[Path, int]] = []
    refused: list[tuple[Path, list[str]]] = []

    for name in TARGETS:
        path = DATASETS / name
        if not path.is_dir():
            print(f"!! missing: {path}")
            continue
        hits = still_referenced(path)
        if hits:
            refused.append((path, hits))
            continue
        going.append((path, dir_size(path)))

    total = sum(size for _p, size in going)
    print(f"{'DRY RUN' if not args.apply else 'DELETING'}: {len(going)} dataset(s), "
          f"{human(total)}\n")
    for path, size in going:
        print(f"  {size / 2 ** 30:7.2f} GiB  {path}")

    if refused:
        print(f"\n!! {len(refused)} refused (still referenced):")
        for path, hits in refused:
            print(f"  {path.name}  <- {', '.join(hits[:3])}")

    if not args.apply:
        print("\nNothing deleted. Re-run with --apply.")
        return 0

    for path, _size in going:
        shutil.rmtree(path)
    print(f"\nDeleted {len(going)} dataset(s), reclaimed {human(total)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())