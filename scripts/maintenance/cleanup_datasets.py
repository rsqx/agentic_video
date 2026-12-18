#!/usr/bin/env python3
"""Reclaim redundant dataset archives under /data0/rrj/datasets.

Two categories, each verified per-item rather than by sampling:

1. lsvq/*.tar.gz -- the extracted tree lives in lsvq/videos/<batch>/.
   For every archive the member list (relative path + byte size) must
   match the on-disk tree exactly; any mismatch skips that archive.

2. uvg/*_RAW.7z -- the extracted .yuv must exist with the same byte size
   the 7z header reports as unpacked size.

Nothing is deleted unless its own verification passes.  Usage:

    python3 scripts/maintenance/cleanup_datasets.py              # dry run
    python3 scripts/maintenance/cleanup_datasets.py --apply      # delete
"""

from __future__ import annotations

import argparse
import os
import tarfile
from pathlib import Path

LSVQ = Path("/data0/rrj/datasets/lsvq")
UVG = Path("/data0/rrj/datasets/uvg")


def index_tree(root: Path) -> dict[str, int]:
    """Every file under ``root`` keyed by path relative to it."""
    index: dict[str, int] = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            full = Path(dirpath) / name
            index[full.relative_to(root).as_posix()] = full.stat().st_size
    return index


def verify_tarball(archive: Path, on_disk: dict[str, int]) -> tuple[bool, str, int]:
    """Compare archive members against the extracted tree index.

    Member names look like ``ia-batch1/x.mp4``; ``on_disk`` is keyed the same
    way (relative to ``lsvq/videos``).
    """
    members = {}
    try:
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                if member.isfile():
                    members[member.name] = member.size
    except Exception as exc:  # corrupt or truncated archive
        return False, f"read error: {exc}", 0

    if not members:
        return False, "archive has no files", 0
    missing = [n for n in members if n not in on_disk]
    if missing:
        return False, f"{len(missing)} member(s) not extracted, e.g. {missing[0]}", 0
    differing = [n for n in members if on_disk[n] != members[n]]
    if differing:
        return False, f"{len(differing)} size mismatch, e.g. {differing[0]}", 0
    return True, f"{len(members)} files match", archive.stat().st_size


def verify_7z(archive: Path) -> tuple[bool, str, int]:
    import py7zr

    with py7zr.SevenZipFile(archive, mode="r") as z:
        entries = z.list()
    if not entries:
        return False, "archive has no entries", 0
    for entry in entries:
        if entry.is_directory:
            continue
        target = UVG / entry.filename
        if not target.exists():
            return False, f"missing {target.name}", 0
        if target.stat().st_size != entry.uncompressed:
            return False, f"{target.name} size {target.stat().st_size} != {entry.uncompressed}", 0
    return True, f"{sum(1 for e in entries if not e.is_directory)} file(s) match", archive.stat().st_size


def human(n: int) -> str:
    return f"{n / 2 ** 30:.2f} GiB"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    work: list[tuple[Path, int, str]] = []
    skipped: list[tuple[Path, str]] = []

    archives = sorted(LSVQ.glob("*.tar.gz"))
    tree_index = index_tree(LSVQ / "videos")
    print(f"indexed {len(tree_index)} extracted files; verifying {len(archives)} archives...")
    for archive in archives:
        batch = archive.name[: -len(".tar.gz")]
        if not any(key.startswith(batch + "/") for key in tree_index):
            skipped.append((archive, f"no extracted files under videos/{batch}/"))
            continue
        ok, note, size = verify_tarball(archive, tree_index)
        if ok:
            work.append((archive, note, size))
        else:
            skipped.append((archive, note))
        print(f"  {'OK ' if ok else 'SKIP'} {archive.name:24s} {note}")

    print(f"\nverifying {len(list(UVG.glob('*.7z')))} uvg archives...")
    for archive in sorted(UVG.glob("*.7z")):
        ok, note, size = verify_7z(archive)
        if ok:
            work.append((archive, note, size))
        else:
            skipped.append((archive, note))
        print(f"  {'OK ' if ok else 'SKIP'} {archive.name:46s} {note}")

    total = sum(size for _path, _note, size in work)
    print(f"\n{'DRY RUN' if not args.apply else 'DELETING'}: {len(work)} archive(s), "
          f"{human(total)} reclaimable")
    for path, note, size in work:
        print(f"  {size / 2 ** 20:9.0f} MiB  {path.name}")
    if skipped:
        print(f"\n!! {len(skipped)} skipped (verification failed):")
        for path, note in skipped:
            print(f"  {path.name}  <- {note}")

    if not args.apply:
        print("\nNothing deleted. Re-run with --apply.")
        return 0

    for path, _note, _size in work:
        path.unlink()
    print(f"\nDeleted {len(work)} archive(s), reclaimed {human(total)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())