"""Independent GT composite dataset (``gt_composite_v1``).

A clean source clip is paired with a synthetically degraded copy of *the same
frames*, so a restoration result can be scored against an exact reference. This
is a separate protocol: it does not touch the ``video8`` Identifier data, its
manifests or any historical experiment snapshot.

Order of operations, fixed by design
------------------------------------
1. sources are grouped by content (``source_sha256``) and split into
   train/val/test **before any frame is synthesized**;
2. the combination pool is folded into seen/unseen from the seed, also before
   synthesis;
3. only then are cases materialized and degraded, with a per-case seed derived
   from the dataset seed, the source hash, the operations and the severity.

The audit recomputes steps 1 and 2 from the seed instead of trusting
``split``/``source_split.json``. A split chosen after generation therefore
cannot pass.

What v1 covers
--------------
Same resolution and same FPS only: ``noise``, ``compression``, ``blur``,
``dark``, ``rain``, ``haze``. ``low resolution`` (super-resolution) and
``low frame rate`` (frame interpolation) change size or the time axis; mixing
them into a PSNR comparison would silently absorb resize or retiming error into
the score, so they are rejected here and belong to separate protocols.

Degradation order matters to the Identifier
-------------------------------------------
``max_side`` is opt-in and must be set when the dataset is meant to drive the
Identifier. Its training data resizes clean frames to ``max_side`` *first* and
degrades *second*; this module's default degrades at native resolution. The
difference is not cosmetic: the Identifier's Qwen processor downsamples to a
fixed pixel budget, so noise added at 854x480 is largely averaged away before
the model sees it, while noise added at 512x280 survives. Measured on the same
clips and parameters, the post-processor residual noise sigma is 8.85 dB at
training order versus 6.04 dB at native order, and the model reports the latter
as "low" -- below the ``>= medium`` agenda threshold, so no tool runs at all.
Pass ``--max-side 512`` (the value in the Identifier's protocol) to reproduce
the training order. GT is then a resized -- not resampled-twice -- copy of the
source, recorded under ``alignment``/``max_side`` in every case.

GT is never re-encoded
----------------------
GT frames are written as lossless PNG straight from the decoded source (at most
trimmed to even width/height, which H.264 requires, or one area resize when
``max_side`` is set). The degraded copy is generated first and transported
losslessly. JPEG is never used as a container, because it would add a second,
uncontrolled compression to every sample.
"""
import hashlib
import json
import math
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

from baseline.agents.identifier import LEVELS, VIDEO_DEGRADATIONS
from baseline.data.degradations import PARAMETERS, synthesize_video
from baseline.data.identifier import source_digest
from baseline.data.unseen_combinations import (
    TEST_CELLS, TRAIN_CELLS, all_combinations, combo_set, combo_sequence,
    fold_combinations,
)
from baseline.media import read_media, write_frames

PROTOCOL_VERSION = "gt_composite_v1"
CELLS = ("train", "val") + TEST_CELLS

#: Degradations that keep resolution and the time axis intact.
ALLOWED_OPERATIONS = ("noise", "compression", "blur", "dark", "rain", "haze")
#: Rejected on purpose; each needs its own protocol.
EXCLUDED_OPERATIONS = {
    "low resolution": "super-resolution changes the spatial size; PSNR alignment "
                      "would absorb resize error",
    "low frame rate": "frame interpolation changes the time axis; PSNR alignment "
                      "would absorb retiming error",
}

PROTOCOL = "protocol.json"
PROVENANCE = "provenance.json"
MANIFEST = "manifest.jsonl"
SOURCE_SPLIT = "source_split.json"
COMBO_SPLIT = "combination_split.json"
AUDIT = "audit.json"

#: Default fraction of the combination pool held out as unseen.
DEFAULT_UNSEEN_FRACTION = 0.2
#: The ``max_side`` value the Identifier's own data was built with. ``prepare``
#: defaults to ``None`` (native resolution, the historical v1 behaviour) because
#: changing it silently would alter every existing benchmark's inputs; pass this
#: value explicitly when the dataset is meant to drive the Identifier.
#:
#: The distinction matters because ``baseline.data.identifier`` area-resizes
#: every clean source to ``max_side`` *before* it degrades. Degrading at a
#: source's native 854x480 instead makes the very same parameter values look
#: milder, because the Qwen processor then downsamples to its pixel budget and
#: averages the added high-frequency energy away. Measured on the shipped
#: ``gt_composite_v1``: noise sigma 8.85 at training order vs 6.04 at native
#: order after the processor, and the model calls the latter "low".
IDENTIFIER_MAX_SIDE = 512
#: Below this loss the "degraded" input is not actually degraded; the sample is
#: still written but reported as a warning instead of silently becoming a
#: near-perfect baseline.
PSNR_LOSS_WARNING_DB = 40.0


class DatasetError(RuntimeError):
    """A dataset problem that must stop generation or fail the audit."""


# --- splits ----------------------------------------------------------------


def _require_operations(operations):
    unknown = [op for op in operations if op not in VIDEO_DEGRADATIONS]
    if unknown:
        raise DatasetError(f"Unknown degradation(s): {unknown}")
    excluded = [op for op in operations if op in EXCLUDED_OPERATIONS]
    if excluded:
        raise DatasetError(
            f"{excluded} are outside the {PROTOCOL_VERSION} same-geometry protocol: "
            + "; ".join(EXCLUDED_OPERATIONS[op] for op in excluded))


def combination_pool(combo_sizes=(2, 3)):
    """All ordered combinations of the allowed operations, before data exists."""
    _require_operations(ALLOWED_OPERATIONS)
    return all_combinations(tuple(combo_sizes), ALLOWED_OPERATIONS)


def fold_pool(pool, seed, *, unseen_fraction=DEFAULT_UNSEEN_FRACTION, identity="set"):
    """Wrap ``fold_combinations`` with validation and a stable return type."""
    if identity not in ("set", "sequence"):
        raise DatasetError(f"combo identity must be 'set' or 'sequence', not {identity!r}")
    return fold_combinations(pool, seed, unseen_fraction=unseen_fraction, identity=identity)


def source_groups(sources):
    """Collapse identical content to one group; ids stay as aliases.

    Two files that decode to the same frames are one source even under different
    names. Splitting them across cells would leak content while passing a
    name-based check, so the group, not the name, is the unit of the split.
    """
    by_digest = {}
    for source in sources:
        digest = source["source_sha256"]
        by_digest.setdefault(digest, []).append(source)
    groups = []
    for digest, members in sorted(by_digest.items()):
        ids = sorted(member["source_id"] for member in members)
        groups.append({"source_sha256": digest, "source_id": ids[0], "aliases": ids,
                       "source_path": sorted(members, key=lambda m: m["source_id"])[0]["video"]})
    return groups


def split_sources(sources, *, seed, counts):
    """Deterministic source split, computed from content hashes.

    ``counts`` names train/val and the held-out test pool. ``test_seen_combo``
    and ``test_unseen_combo`` must draw the **same** sources: that is what makes
    the seen/unseen comparison about the combination axis rather than about a
    different set of videos.

    Sources beyond the requested totals are recorded as ``unused`` rather than
    dropped. ``--source-limit`` truncates the candidate list *before* this
    function runs, so the declaration stores exactly the pool that was split and
    the audit can re-derive the whole map from the seed.
    """
    for name in ("train", "val", "test_seen_combo", "test_unseen_combo"):
        if name not in counts:
            raise DatasetError(f"--splits is missing {name}")
    if counts["test_seen_combo"] != counts["test_unseen_combo"]:
        raise DatasetError(
            "test_seen_combo and test_unseen_combo must use the same number of sources "
            f"({counts['test_seen_combo']} != {counts['test_unseen_combo']}); otherwise the "
            "seen/unseen comparison also changes the source population")
    groups = source_groups(sources)
    n_test = counts["test_seen_combo"]
    total = counts["train"] + counts["val"] + n_test
    if total > len(groups):
        raise DatasetError(f"{total} sources requested but only {len(groups)} distinct sources exist")
    ordered = sorted(groups, key=lambda group: group["source_id"])
    random.Random(seed).shuffle(ordered)
    assignment, index = {}, 0
    for name, size in (("train", counts["train"]), ("val", counts["val"]), ("test", n_test)):
        for group in ordered[index:index + size]:
            for alias in group["aliases"]:
                assignment[alias] = name
        index += size
    for group in ordered[index:]:
        for alias in group["aliases"]:
            assignment[alias] = "unused"
    return {
        "protocol_version": PROTOCOL_VERSION,
        "split_seed": seed,
        "counts": {"train": counts["train"], "val": counts["val"], "test": n_test},
        "test_cells_share_sources": True,
        "sources": [{"source_id": alias, "source_sha256": group["source_sha256"],
                     "source_path": group["source_path"], "split": assignment[alias],
                     "group": group["source_id"]}
                    for group in sorted(groups, key=lambda g: g["source_id"])
                    for alias in group["aliases"]],
    }


def _recompute_source_split(declaration):
    """Re-derive the source split from its seed; never trust the stored map."""
    sources = declaration.get("sources") or []
    counts = declaration.get("counts") or {}
    seed = declaration.get("split_seed")
    if not sources or not isinstance(seed, int):
        raise DatasetError("source_split.json is missing sources or split_seed")
    expected = split_sources(
        [{"source_id": row["source_id"], "source_sha256": row["source_sha256"],
          "video": row["source_path"]} for row in sources],
        seed=seed, counts={"train": counts.get("train", 0), "val": counts.get("val", 0),
                           "test_seen_combo": counts.get("test", 0),
                           "test_unseen_combo": counts.get("test", 0)})
    stored = {row["source_id"]: row["split"] for row in sources}
    recomputed = {row["source_id"]: row["split"] for row in expected["sources"]}
    if stored != recomputed:
        changed = sorted(name for name in stored if stored[name] != recomputed.get(name))
        raise DatasetError(f"Declared source split does not reproduce from the seed: {changed[:5]}")
    return recomputed


# --- planning --------------------------------------------------------------


def _order_for(key, identity, *, seed, source_sha256, severity):
    """The order actually applied, recorded per case.

    Under ``set`` identity the split says nothing about order, so it is drawn
    from a seed that includes the source and severity: reproducible, varied, and
    still audited at the sequence level.
    """
    if identity == "sequence":
        return tuple(key)
    order = list(key)
    random.Random(f"{seed}:order:{source_sha256}:{severity}:{'|'.join(key)}").shuffle(order)
    return tuple(order)


def _case_seed(seed, source_sha256, operations, severity):
    payload = f"{seed}:{source_sha256}:{'|'.join(operations)}:{severity}"
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], "big")


def parameter_record(operations, severity):
    """The concrete strength applied by each operation, per sample."""
    rank = LEVELS.index(severity)
    names = {"noise": "noise_sigma", "compression": "h264_crf", "blur": "gaussian_sigma",
             "dark": "light_multiplier", "rain": "rain_density", "haze": "haze_opacity"}
    return {op: {"parameter": names[op], "value": PARAMETERS[names[op]][rank],
                 "severity": severity} for op in operations}


def is_seen_combination(operations, seen, key_of):
    """Singles are always "seen": they are controls, not part of the held-out pool.

    The combination pool only contains sizes >= 2. A single degradation is the
    baseline every model has seen, so it is exempt from the unseen-combination
    claim and appears in train, val and test_seen_combo alike.
    """
    return len(operations) == 1 or key_of(operations) in seen


def _check_combo_declaration(declaration, seen, unseen, *, seed, unseen_fraction, identity,
                             combo_sizes):
    """Refuse a resume whose stored fold differs from the one being planned."""
    for field, expected in (("split_seed", seed), ("combination_identity", identity),
                            ("combo_sizes", sorted(combo_sizes)),
                            ("unseen_combo_fraction", unseen_fraction)):
        if declaration.get(field) != expected:
            raise DatasetError(
                f"Resume would change {field}: stored {declaration.get(field)!r}, "
                f"requested {expected!r}. Re-create the dataset instead of re-folding it.")
    stored_seen = sorted(list(key) for key in declaration.get("seen_combinations") or [])
    stored_unseen = sorted(list(key) for key in declaration.get("unseen_combinations") or [])
    if stored_seen != sorted(list(key) for key in seen) or \
            stored_unseen != sorted(list(key) for key in unseen):
        raise DatasetError("Resume would change the combination split; re-create the dataset")


def _stored_declarations(output):
    """The split files of an existing dataset, or ``None`` when none exist."""
    source_path, combo_path = Path(output) / SOURCE_SPLIT, Path(output) / COMBO_SPLIT
    if not source_path.is_file() or not combo_path.is_file():
        return None
    source_split = json.loads(source_path.read_text())
    combo_split = json.loads(combo_path.read_text())
    _recompute_source_split(source_split)
    _recompute_combo_split(combo_split)
    return source_split, combo_split


def _keys_by_size(pool):
    grouped = defaultdict(list)
    for key in pool:
        grouped[len(key)].append(tuple(key))
    return {size: sorted(keys) for size, keys in grouped.items()}


def plan_dataset(sources, *, seed, counts, combo_sizes=(2, 3), severities=("medium",),
                 combos_per_size=1, unseen_fraction=DEFAULT_UNSEEN_FRACTION,
                 identity="set", frames=16, fps=24.0, limit=None, source_limit=None,
                 max_side=None, source_split_declaration=None, combo_declaration=None):
    """Decide every case before a single frame is synthesized.

    ``source_split_declaration``/``combo_declaration`` are the stored split
    files when an existing dataset is being resumed: the plan is then required
    to reuse that exact split rather than deriving a fresh one.
    """
    if not severities or any(s not in LEVELS[1:] for s in severities):
        raise DatasetError("Severities must be active levels (low..very high)")
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 2:
        raise DatasetError("frames must be an integer >= 2")
    if isinstance(combos_per_size, bool) or not isinstance(combos_per_size, int) or combos_per_size < 1:
        raise DatasetError("combos_per_size must be a positive integer")
    if not math.isfinite(fps) or fps <= 0:
        raise DatasetError("fps must be positive and finite")
    if max_side is not None and (isinstance(max_side, bool) or not isinstance(max_side, int) or max_side < 16):
        raise DatasetError(f"max_side must be an integer >= 16, got {max_side!r}")
    _require_operations(ALLOWED_OPERATIONS)

    ordered_sources = sorted(sources, key=lambda row: row["source_id"])
    if source_split_declaration is not None:
        # Resume: reuse the split fixed when the dataset was created. Re-deriving
        # it from the current (possibly smaller) source list would assign
        # different sources to the cells and collide with existing cases.
        _recompute_source_split(source_split_declaration)
        stored_counts = source_split_declaration.get("counts") or {}
        expected_counts = {"train": counts["train"], "val": counts["val"],
                           "test": counts["test_seen_combo"]}
        if {key: stored_counts.get(key) for key in expected_counts} != expected_counts:
            raise DatasetError(
                f"Resume would change the source split counts: stored {stored_counts} vs "
                f"requested {expected_counts}. Re-create the dataset instead.")
        source_split = source_split_declaration
        full_split_of = {row["source_id"]: row["split"]
                         for row in source_split_declaration["sources"]}
        # Sources outside the stored pool stay outside: they were never planned
        # for, and adding them here would create cases the stored split cannot
        # audit. ``prepare`` reports how many were ignored.
        ordered_sources = [row for row in ordered_sources
                           if row["source_id"] in full_split_of]
    else:
        if source_limit:
            # Truncate *before* the split so the candidate pool is exactly the
            # recorded ``sources`` list; the audit then re-derives the same map.
            ordered_sources = ordered_sources[:int(source_limit)]
        source_split = split_sources(ordered_sources, seed=seed, counts=counts)
        full_split_of = {row["source_id"]: row["split"] for row in source_split["sources"]}
    split_of = {name: cell for name, cell in full_split_of.items() if cell != "unused"}
    ordered_sources = [row for row in ordered_sources if row["source_id"] in split_of]

    pool = combination_pool(combo_sizes)
    seen, unseen = fold_pool(pool, seed, unseen_fraction=unseen_fraction, identity=identity)
    if combo_declaration is not None:
        # Planning against an already-fixed declaration (a resume) must not
        # silently re-fold: a changed combination split would move cases across
        # the held-out boundary while keeping the old name.
        _check_combo_declaration(combo_declaration, seen, unseen, seed=seed,
                                 unseen_fraction=unseen_fraction, identity=identity,
                                 combo_sizes=combo_sizes)
    key_of = combo_set if identity == "set" else combo_sequence
    seen_by_size, unseen_by_size = _keys_by_size(seen), _keys_by_size(unseen)

    singles = [(op,) for op in sorted(ALLOWED_OPERATIONS)]
    plan, per_source_count = [], defaultdict(int)
    for cell in CELLS:
        if cell == "train":
            members = [s for s in ordered_sources if split_of[s["source_id"]] == "train"]
        elif cell == "val":
            members = [s for s in ordered_sources if split_of[s["source_id"]] == "val"]
        else:
            members = [s for s in ordered_sources if split_of[s["source_id"]] == "test"]
        candidate_sizes = list(combo_sizes) if cell == "test_unseen_combo" else [None] + list(combo_sizes)
        for size in candidate_sizes:
            if size is None:
                keys = singles
            else:
                pool_by_size = unseen_by_size if cell == "test_unseen_combo" else seen_by_size
                keys = pool_by_size.get(size, [])
                if not keys:
                    raise DatasetError(
                        f"Cell {cell} has no {identity}-distinct combination of size {size}; "
                        f"adjust --combo-sizes or --unseen-fraction")
            keys = list(keys)
            random.Random(f"{seed}:cell:{cell}:{size}").shuffle(keys)
            for position, source in enumerate(members):
                for offset in range(combos_per_size):
                    key = keys[(position * combos_per_size + offset) % len(keys)]
                    for severity in severities:
                        operations = list(_order_for(
                            key, identity, seed=seed,
                            source_sha256=source["source_sha256"], severity=severity))
                        case_seed = _case_seed(seed, source["source_sha256"], operations, severity)
                        safe_source = source["source_id"].replace("/", "_").replace(" ", "_")
                        index = per_source_count[source["source_id"]]
                        per_source_count[source["source_id"]] += 1
                        combo = "+".join(operations)
                        plan.append({
                            "case_id": f"{safe_source}_{combo}_{severity.replace(' ', '_')}_{index:03d}",
                            "source_id": source["source_id"],
                            "source_path": source["video"],
                            "source_sha256": source["source_sha256"],
                            "split": cell,
                            "source_split": split_of[source["source_id"]],
                            "operations": operations,
                            "combo_set": list(combo_set(operations)),
                            "combo_sequence": list(combo_sequence(operations)),
                            "combo_seen": is_seen_combination(operations, seen, key_of),
                            "severity": severity,
                            "seed": case_seed,
                            "parameters": parameter_record(operations, severity),
                            "frames": frames,
                            "fps": fps,
                            "max_side": max_side,
                            "control": len(operations) == 1,
                        })
                        if limit is not None and len(plan) >= int(limit):
                            break
                    if limit is not None and len(plan) >= int(limit):
                        break
                if limit is not None and len(plan) >= int(limit):
                    break
            if limit is not None and len(plan) >= int(limit):
                break
        if limit is not None and len(plan) >= int(limit):
            break

    declaration = {
        "protocol_version": PROTOCOL_VERSION,
        "combination_identity": identity,
        "combo_sizes": sorted(combo_sizes),
        "combination_pool_size": len(pool),
        "split_seed": seed,
        "unseen_combo_fraction": unseen_fraction,
        "distinct_combinations": len(seen) + len(unseen),
        "seen_combinations": sorted(list(key) for key in seen),
        "unseen_combinations": sorted(list(key) for key in unseen),
    }
    return plan, source_split, declaration


def _recompute_combo_split(declaration):
    """Re-derive the combination split from its seed; never trust the file."""
    identity = declaration.get("combination_identity")
    sizes = tuple(declaration.get("combo_sizes") or ())
    seed = declaration.get("split_seed")
    fraction = declaration.get("unseen_combo_fraction")
    if identity not in ("set", "sequence") or not sizes or not isinstance(seed, int):
        raise DatasetError("combination_split.json is incomplete")
    seen, unseen = fold_pool(combination_pool(sizes), seed,
                             unseen_fraction=fraction, identity=identity)
    stored_seen = sorted(list(key) for key in declaration.get("seen_combinations") or [])
    stored_unseen = sorted(list(key) for key in declaration.get("unseen_combinations") or [])
    if stored_seen != sorted(list(key) for key in seen):
        raise DatasetError("Declared seen combinations do not reproduce from the seed")
    if stored_unseen != sorted(list(key) for key in unseen):
        raise DatasetError("Declared unseen combinations do not reproduce from the seed")
    return seen, unseen


# --- frame preparation -----------------------------------------------------


def _even_align(frames):
    """Trim at most one row/column so H.264 (yuv420p) accepts the clip.

    Cropping is the only modification applied to GT. It is recorded, and the
    audit re-derives it, so GT pixels are never resampled.
    """
    height, width = frames[0].shape[:2]
    even_h, even_w = height - height % 2, width - width % 2
    if min(even_h, even_w) < 16:
        raise DatasetError(f"Source too small after even alignment: {width}x{height}")
    if (even_h, even_w) == (height, width):
        return frames, {"cropped": False, "original_hw": [height, width],
                        "output_hw": [height, width]}
    return ([frame[:even_h, :even_w].copy() for frame in frames],
            {"cropped": True, "original_hw": [height, width],
             "output_hw": [even_h, even_w]})


def load_clip(source_path, *, frames, fps, max_side=None):
    """Decode the fixed window used by every case of a source.

    ``max_side`` reproduces the Identifier's training order: the clean clip is
    area-resized *before* any degradation is applied, so a given severity looks
    to the Identifier the way it did during training. ``None`` keeps the
    historical native-resolution behaviour.
    """
    decoded, source_fps = read_media(source_path, fps=fps)
    if not math.isclose(source_fps, fps, rel_tol=1e-6):
        raise DatasetError(f"Source FPS {source_fps} does not match requested {fps}: {source_path}")
    if len(decoded) < frames:
        raise DatasetError(f"Source has {len(decoded)} frames, need {frames}: {source_path}")
    if max_side is not None:
        decoded, resize = _resize_clean(decoded[:frames], max_side)
        return decoded, source_fps, resize
    clip, alignment = _even_align(decoded[:frames])
    return clip, source_fps, alignment


def _resize_clean(frames, max_side):
    """Area resize to ``max_side`` with sides rounded down to multiples of 8.

    Same rule as ``baseline.data.identifier``: it must produce the geometry the
    Identifier was trained on, not an approximation of it.
    """
    import cv2
    if isinstance(max_side, bool) or not isinstance(max_side, int) or max_side < 16:
        raise DatasetError(f"max_side must be an integer >= 16, got {max_side!r}")
    height, width = frames[0].shape[:2]
    scale = min(1.0, max_side / max(height, width))
    out_w, out_h = int(width * scale) // 8 * 8, int(height * scale) // 8 * 8
    if min(out_w, out_h) < 16:
        raise DatasetError(f"Clip too small after max_side resize: {out_w}x{out_h}")
    resized = [cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
               for frame in frames]
    return resized, {"cropped": False, "resized": True,
                     "original_hw": [height, width], "output_hw": [out_h, out_w],
                     "interpolation": "area", "max_side": max_side}



def input_quality(ground_truth, degraded, *, device="cpu"):
    """PSNR/SSIM of the degraded input against GT, before any restoration.

    Uses the same pyiqa wrapper as the rest of the project. pyiqa clamps PSNR at
    80 dB, so an exact or near-exact copy is reported as ``ceiling_reached``
    rather than being read as a real 80 dB measurement.
    """
    from baseline.iqa import IQAMetrics
    scorer = IQAMetrics(device)
    psnr, ssim, infinite = [], [], False
    for reference, frame in zip(ground_truth, degraded):
        value = scorer.score("psnr", frame, reference)
        if not math.isfinite(value):
            infinite = True
            continue
        psnr.append(value)
        ssim.append(scorer.score("ssim", frame, reference))
    mean_psnr = sum(psnr) / len(psnr) if psnr else None
    return {
        "psnr": mean_psnr,
        "ssim": (sum(ssim) / len(ssim)) if ssim else None,
        "psnr_infinite": infinite,
        "ceiling_reached": bool(mean_psnr is not None and mean_psnr >= 79.99),
        "frames_scored": len(psnr) + (1 if infinite else 0),
        "aggregation": "per-frame PSNR -> within-video mean; same rule as baseline.evaluation",
    }


# --- generation ------------------------------------------------------------


def _asset_hash(path):
    from baseline.benchmark.protocol import file_sha256, tree_sha256
    path = Path(path)
    return tree_sha256(path) if path.is_dir() else file_sha256(path)


def _read_metadata(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _verify_written(case_dir, case, source_path):
    """Re-decode what was written and compare it with the source clip."""
    import numpy as np
    gt_frames, gt_fps = read_media(case_dir / "gt")
    input_frames, input_fps = read_media(case_dir / "input")
    # Compare what was actually written against the source, not against the
    # in-memory copy used for synthesis: a wrong window or a swapped axis would
    # otherwise pass both checks together.
    original, _fps = read_media(source_path, fps=case["fps"])
    window = original[:len(gt_frames)]
    if case.get("max_side"):
        # GT was resized, so the source goes through the same resize before the
        # comparison; the resulting geometry is checked below with the rest.
        trimmed, _ = _resize_clean(window, case["max_side"])
    else:
        height, width = gt_frames[0].shape[:2]
        trimmed = [frame[:height, :width] for frame in window]
    problems = []
    for name, frames, fps_value in (("gt", gt_frames, gt_fps), ("input", input_frames, input_fps)):
        if len(frames) != len(trimmed):
            problems.append(f"{name}: {len(frames)} frames != {len(trimmed)}")
        if tuple(frames[0].shape) != tuple(trimmed[0].shape):
            problems.append(f"{name}: shape {frames[0].shape} != {tuple(trimmed[0].shape)}")
        if not math.isclose(fps_value, case["fps"], rel_tol=1e-6):
            problems.append(f"{name}: fps {fps_value} != {case['fps']}")
    if problems:
        raise DatasetError(f"Written case {case['case_id']} failed re-decode checks: {problems}")
    for index, (written, clean) in enumerate(zip(gt_frames, trimmed)):
        if not np.array_equal(written, clean):
            raise DatasetError(f"GT frame {index} differs from the clean source in {case['case_id']}")
    if all(np.array_equal(a, b) for a, b in zip(gt_frames, input_frames)):
        raise DatasetError(f"Degraded input is identical to GT in {case['case_id']}")


def _write_case(case_dir, case, clip, degraded, alignment, *, device):
    quality = input_quality(clip, degraded, device=device)
    write_frames(case_dir / "gt", clip, case["fps"])
    write_frames(case_dir / "input", degraded, case["fps"])
    metadata = {
        "case_id": case["case_id"],
        "protocol_version": PROTOCOL_VERSION,
        "partition": case["split"],
        "source": {"source_id": case["source_id"], "path": case["source_path"],
                   "sha256": case["source_sha256"]},
        "operations": case["operations"],
        "combo_set": case["combo_set"],
        "combo_sequence": case["combo_sequence"],
        "combo_seen": case["combo_seen"],
        "severity": case["severity"],
        "seed": case["seed"],
        "parameters": case["parameters"],
        "has_gt": True,
        "frame_count": len(clip),
        "fps": case["fps"],
        "height": int(clip[0].shape[0]),
        "width": int(clip[0].shape[1]),
        "retained_indices": list(range(len(clip))),
        "max_side": case.get("max_side"),
        "alignment": alignment,
        "storage": {"gt": "lossless PNG frames", "input": "lossless PNG frames",
                    "intermediate_codec": "libx264 yuv420p for the compression operation only",
                    "jpeg": False},
        "gt_sha256": _asset_hash(case_dir / "gt"),
        "input_sha256": _asset_hash(case_dir / "input"),
        "input_quality": quality,
    }
    (case_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
    return metadata


def generate_cases(cases, output, *, resume=False, device="cpu", progress=None):
    """Synthesize every planned case, atomically, and return manifest rows.

    A case is skipped only when its directory, metadata and content hashes are
    all intact. A directory whose metadata or hashes disagree with the plan is
    never overwritten: that would silently mix two datasets in one tree.
    """
    output = Path(output).expanduser().resolve()
    cases_dir = output / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    cache, manifest, skipped = {}, [], []
    for number, case in enumerate(cases, 1):
        key = (case["source_sha256"], case.get("max_side"))
        if key not in cache:
            cache[key] = load_clip(case["source_path"], frames=case["frames"],
                                   fps=case["fps"], max_side=case.get("max_side"))
        clip, _fps, alignment = cache[key]
        target = cases_dir / case["case_id"]
        if target.exists():
            if not resume:
                raise DatasetError(
                    f"Case directory already exists: {target}. Pass --resume to reuse a "
                    "complete case, or choose a fresh output")
            metadata = _read_metadata(target / "metadata.json")
            problems = _resume_problems(case, metadata, target)
            if problems:
                raise DatasetError(
                    f"Existing case {case['case_id']} cannot be resumed: {problems}. "
                    "Refusing to overwrite it.")
            manifest.append(_manifest_row(case, target, metadata))
            skipped.append(case["case_id"])
            if progress:
                progress({"phase": "generate", "case": case["case_id"], "status": "skipped",
                          "done": number, "total": len(cases)})
            continue
        staging = cases_dir / f".{case['case_id']}.tmp-{os.getpid()}"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        try:
            degraded, degraded_fps, timing = synthesize_video(
                clip, case["fps"], case["operations"], case["severity"], case["seed"])
            if not math.isclose(degraded_fps, case["fps"]) or len(degraded) != len(clip):
                raise DatasetError(
                    f"{case['operations']} changed FPS/frame count in {case['case_id']}; "
                    "that recipe belongs to a separate protocol")
            metadata = _write_case(staging, case, clip, degraded, alignment, device=device)
            _verify_written(staging, case, case["source_path"])
            metadata["transport"] = {"source_fps": timing["source_fps"],
                                     "output_fps": timing["fps"], "operations": timing["operations"]}
            (staging / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
            os.replace(staging, target)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        manifest.append(_manifest_row(case, target, metadata))
        if progress:
            progress({"phase": "generate", "case": case["case_id"], "status": "written",
                      "done": number, "total": len(cases)})
    return manifest, skipped


def _resume_problems(case, metadata, target):
    """Why an existing case cannot be reused; empty means it is intact."""
    if metadata is None:
        return ["metadata.json missing or unreadable"]
    problems = []
    # ``partition`` is the metadata name; the plan calls the same value ``split``.
    for field, expected in (
            ("case_id", case["case_id"]), ("partition", case["split"]),
            ("operations", case["operations"]), ("combo_set", case["combo_set"]),
            ("combo_sequence", case["combo_sequence"]), ("severity", case["severity"]),
            ("seed", case["seed"]), ("parameters", case["parameters"]),
            ("frame_count", case["frames"]), ("fps", case["fps"]),
            ("max_side", case.get("max_side"))):
        if metadata.get(field) != expected:
            problems.append(f"{field} differs")
    source = metadata.get("source") or {}
    if source.get("sha256") != case["source_sha256"]:
        problems.append("source hash differs")
    if not (target / "gt").is_dir() or not (target / "input").is_dir():
        problems.append("frame directories missing")
        return problems
    if _asset_hash(target / "gt") != metadata.get("gt_sha256"):
        problems.append("GT content hash differs")
    if _asset_hash(target / "input") != metadata.get("input_sha256"):
        problems.append("input content hash differs")
    return problems


def _manifest_row(case, case_dir, metadata):
    row = {
        "case_id": case["case_id"],
        "source_id": case["source_id"],
        "source_path": case["source_path"],
        "source_sha256": case["source_sha256"],
        "gt_path": str((case_dir / "gt").relative_to(case_dir.parents[1])),
        "degraded_path": str((case_dir / "input").relative_to(case_dir.parents[1])),
        "split": case["split"],
        "frame_count": metadata["frame_count"],
        "fps": metadata["fps"],
        "height": metadata["height"],
        "width": metadata["width"],
        "operations": case["operations"],
        "combo_set": case["combo_set"],
        "combo_sequence": case["combo_sequence"],
        "combo_seen": case["combo_seen"],
        "severity": case["severity"],
        "seed": case["seed"],
        "retained_indices": metadata["retained_indices"],
        "max_side": case.get("max_side"),
        "protocol_version": PROTOCOL_VERSION,
        "has_gt": True,
        "parameters": case["parameters"],
        "control": case["control"],
        "gt_sha256": metadata["gt_sha256"],
        "input_sha256": metadata["input_sha256"],
        "input_quality": metadata["input_quality"],
    }
    return row


# --- audit -----------------------------------------------------------------


def audit_dataset(root, *, verify_pixels=False, verify_sources=True, device="cpu"):
    """Recompute splits, hashes and alignment; never trust the stored files.

    ``verify_pixels`` re-decodes every case and compares GT to the clean source;
    ``verify_sources`` re-hashes every source clip. Both are on for ``--verify``.
    """
    root = Path(root).expanduser().resolve()
    errors, warnings = [], []
    report = {"dataset": str(root), "protocol_version": PROTOCOL_VERSION,
              "ready": False, "errors": errors, "warnings": warnings,
              "verify_pixels": verify_pixels, "verify_sources": verify_sources}
    try:
        for name in (PROTOCOL, MANIFEST, SOURCE_SPLIT, COMBO_SPLIT):
            if not (root / name).is_file():
                errors.append(f"missing {name}")
        if errors:
            return report
        protocol = json.loads((root / PROTOCOL).read_text())
        if protocol.get("protocol_version") != PROTOCOL_VERSION:
            errors.append(f"protocol.json names {protocol.get('protocol_version')!r}")
        for operation in protocol.get("operations") or []:
            if operation in EXCLUDED_OPERATIONS:
                errors.append(f"protocol.json includes excluded operation {operation!r}")
        if set(protocol.get("operations") or []) - set(ALLOWED_OPERATIONS):
            errors.append("protocol.json declares an operation outside the v1 allow-list")
        if protocol.get("storage", {}).get("jpeg"):
            errors.append("protocol.json permits JPEG storage")

        source_split = json.loads((root / SOURCE_SPLIT).read_text())
        combo_split = json.loads((root / COMBO_SPLIT).read_text())
        split_of = _recompute_source_split(source_split)
        report["source_split_reproduced"] = True
        seen, unseen = _recompute_combo_split(combo_split)
        report["combination_split_reproduced"] = True
        identity = combo_split["combination_identity"]
        key_of = combo_set if identity == "set" else combo_sequence

        rows = [json.loads(line) for line in (root / MANIFEST).read_text().splitlines() if line.strip()]
        if not rows:
            errors.append("manifest.jsonl is empty")
            return report
        report["counts"] = {cell: sum(row["split"] == cell for row in rows) for cell in CELLS}
        declared_counts = protocol.get("counts") or {}
        for cell in CELLS:
            if declared_counts.get(cell) != report["counts"][cell]:
                errors.append(f"protocol count {declared_counts.get(cell)} != manifest {report['counts'][cell]} for {cell}")

        # --- per-row structure and re-derivation ---------------------------
        for row in rows:
            _audit_row(row, root, errors, split_of=split_of, seen=seen,
                       key_of=key_of, identity=identity, protocol=protocol)

        # --- isolation -----------------------------------------------------
        report["source_isolation"] = _source_isolation(rows, errors)
        report["combo_isolation"] = _combo_isolation(rows, errors, warnings, identity)
        report["balance"] = _balance(rows, errors)
        report["parameters"] = _parameter_audit(rows, errors)
        report["input_quality"] = _quality_audit(rows, warnings)
        if verify_sources:
            report["sources_verified"] = _verify_sources(rows, errors)
        if verify_pixels:
            report["cases_verified"] = _verify_cases(rows, root, errors, device=device)
        report["ready"] = not errors
    except DatasetError as error:
        errors.append(str(error))
        report["ready"] = False
    except Exception as error:  # noqa: BLE001 - an unreadable dataset is a finding
        errors.append(f"{type(error).__name__}: {error}")
        report["ready"] = False
    return report


def _audit_row(row, root, errors, *, split_of, seen, key_of, identity, protocol):
    case_id = row.get("case_id")
    if row.get("protocol_version") != PROTOCOL_VERSION:
        errors.append(f"{case_id}: protocol_version mismatch")
    operations = row.get("operations")
    if not isinstance(operations, list) or not operations:
        errors.append(f"{case_id}: operations must be a nonempty list")
        return
    excluded = [op for op in operations if op in EXCLUDED_OPERATIONS]
    if excluded:
        errors.append(f"{case_id}: excluded operation(s) {excluded}")
    if len(set(operations)) != len(operations):
        errors.append(f"{case_id}: duplicate operations")
    if list(row.get("combo_set") or []) != list(combo_set(operations)):
        errors.append(f"{case_id}: combo_set disagrees with operations")
    if list(row.get("combo_sequence") or []) != list(combo_sequence(operations)):
        errors.append(f"{case_id}: combo_sequence disagrees with operations")
    if row.get("severity") not in LEVELS[1:]:
        errors.append(f"{case_id}: severity {row.get('severity')!r} is not an active level")
    # The split must be re-derivable, not merely present.
    source_split = split_of.get(row.get("source_id"))
    if source_split is None:
        errors.append(f"{case_id}: source not in source_split.json")
    else:
        if row["split"] == "test_unseen_combo":
            if source_split in ("train", "val"):
                errors.append(f"{case_id}: a training source may not appear in test_unseen_combo")
            if is_seen_combination(operations, seen, key_of):
                errors.append(f"{case_id}: a seen combination may not appear in test_unseen_combo")
        elif row["split"] == "test_seen_combo":
            if source_split != "test":
                errors.append(f"{case_id}: test_seen_combo needs a test source, "
                              f"got {source_split!r}")
            if not is_seen_combination(operations, seen, key_of):
                errors.append(f"{case_id}: an unseen combination may not appear in test_seen_combo")
        elif row["split"] in ("train", "val"):
            if source_split != row["split"]:
                errors.append(f"{case_id}: split {row['split']!r} but source_split is "
                              f"{source_split!r}")
            if not is_seen_combination(operations, seen, key_of):
                errors.append(f"{case_id}: an unseen combination may not appear in {row['split']}")
        else:
            errors.append(f"{case_id}: unknown split {row['split']!r}")
        if bool(row.get("combo_seen")) != is_seen_combination(operations, seen, key_of):
            errors.append(f"{case_id}: combo_seen disagrees with the recomputed split")
    expected_seed = _case_seed(protocol.get("seed"), row.get("source_sha256"),
                               operations, row.get("severity"))
    if row.get("seed") != expected_seed:
        errors.append(f"{case_id}: seed {row.get('seed')} != recomputed {expected_seed}")
    if row.get("parameters") != parameter_record(operations, row.get("severity")):
        errors.append(f"{case_id}: parameters disagree with severity")
    if row.get("frame_count") != protocol.get("frames"):
        errors.append(f"{case_id}: frame_count {row.get('frame_count')} != {protocol.get('frames')}")
    if not math.isclose(row.get("fps") or 0, protocol.get("fps") or 0, rel_tol=1e-6):
        errors.append(f"{case_id}: fps disagrees with protocol")
    for key, field in (("gt_path", "gt"), ("degraded_path", "input")):
        path = row.get(key)
        if not path or not (root / path).is_dir():
            errors.append(f"{case_id}: {field} directory missing: {path}")
    if row.get("has_gt") is not True:
        errors.append(f"{case_id}: has_gt must be true in this dataset")


def _source_isolation(rows, errors):
    """A source may not appear on both sides of the train/test boundary.

    Checked by declared id *and* by content hash, so renaming a file does not
    hide the same clip in two cells.
    """
    owners = defaultdict(set)
    digests = defaultdict(set)
    for row in rows:
        cell = "train" if row["split"] in ("train", "val") else "test"
        owners[row.get("source_id")].add(cell)
        digests[row.get("source_sha256")].add(cell)
    leaked_ids = {key: sorted(v) for key, v in owners.items() if len(v) > 1}
    leaked_sha = {key: sorted(v) for key, v in digests.items() if len(v) > 1}
    for key, cells in leaked_ids.items():
        errors.append(f"source_id leak: {key!r} appears in {cells}")
    for key, cells in leaked_sha.items():
        errors.append(f"source content leak: {key!r} appears in {cells}")
    return {"distinct_source_ids": len(owners), "distinct_contents": len(digests),
            "id_leaks": len(leaked_ids), "content_leaks": len(leaked_sha)}


def _combo_isolation(rows, errors, warnings, identity):
    """Unseen-combination cells, and only those, must be combination-disjoint.

    ``test_seen_combo`` is a control cell: its combinations are deliberately
    ones the training cells also saw, so train/test overlap there is expected
    and is not leakage — the per-row audit separately proves each such row was
    actually drawn from the seen fold. What must never happen is a
    ``test_unseen_combo`` combination also appearing in train/val, or the same
    combination appearing in both test cells (which would erase the contrast).
    Only the declared held-out axis is a hard failure; the other is reported.
    """
    seen_set, seen_seq = defaultdict(set), defaultdict(set)
    unseen_set, unseen_seq = defaultdict(set), defaultdict(set)
    test_seen_keys, test_unseen_keys = defaultdict(set), defaultdict(set)
    train_cells, test_cells = {"train", "val"}, set(TEST_CELLS)
    for row in rows:
        cell = row["split"]
        if cell not in train_cells | test_cells:
            errors.append(f"{row.get('case_id')}: unknown split {cell!r}")
            continue
        if len(row["operations"]) < 2:
            # Singles are controls, not members of the held-out pool: the same
            # single operation is deliberately repeated in every cell.
            continue
        key_set, key_seq = combo_set(row["operations"]), combo_sequence(row["operations"])
        if cell == "test_unseen_combo":
            unseen_set[key_set].add("test_unseen_combo")
            unseen_seq[key_seq].add("test_unseen_combo")
            test_unseen_keys["set"].add(key_set)
            test_unseen_keys["sequence"].add(key_seq)
        elif cell == "test_seen_combo":
            test_seen_keys["set"].add(key_set)
            test_seen_keys["sequence"].add(key_seq)
        else:
            seen_set[key_set].add("train/val")
            seen_seq[key_seq].add("train/val")
    leaked_set = sorted(k for k in unseen_set if k in seen_set)
    leaked_seq = sorted(k for k in unseen_seq if k in seen_seq)
    for key in leaked_set:
        message = (f"unseen-combination set also appears in train/val: {list(key)} "
                   "(the cell cannot claim an unseen combination)")
        (warnings if identity == "sequence" else errors).append(message)
    for key in leaked_seq:
        message = (f"unseen-combination sequence also appears in train/val: {list(key)} "
                   "(the cell cannot claim an unseen combination)")
        (warnings if identity == "set" else errors).append(message)
    in_both_set = sorted(test_seen_keys["set"] & test_unseen_keys["set"])
    in_both_seq = sorted(test_seen_keys["sequence"] & test_unseen_keys["sequence"])
    for key in in_both_set:
        errors.append(f"combination set appears in both test cells: {list(key)}")
    for key in in_both_seq:
        errors.append(f"combination sequence appears in both test cells: {list(key)}")
    return {"held_out_axis": identity, "set_leaks": len(leaked_set),
            "sequence_leaks": len(leaked_seq),
            "test_seen_overlapping_train_sets": len(test_seen_keys["set"] & set(seen_set)),
            "combined_in_both_test_cells": {"set": len(in_both_set),
                                            "sequence": len(in_both_seq)}}


def _balance(rows, errors):
    """Per-source case counts must be equal across size classes and across cells.

    Counts per cell are not comparable on their own: ``train`` may hold four
    times as many sources as ``val``. Normalising by the cell's source count is
    what makes "single, double and triple each get the same number of samples"
    a real claim.
    """
    counts = defaultdict(lambda: defaultdict(int))
    sources = defaultdict(set)
    for row in rows:
        counts[row["split"]][len(row["operations"])] += 1
        sources[row["split"]].add(row["source_id"])
    per_cell = {cell: dict(sorted(sizes.items())) for cell, sizes in counts.items()}
    per_source = {cell: {size: count / max(1, len(sources[cell]))
                         for size, count in sizes.items()}
                  for cell, sizes in counts.items()}
    for cell, sizes in per_source.items():
        values = [value for value in sizes.values() if value]
        if len(values) > 1 and max(values) - min(values) > 1e-9:
            errors.append(f"{cell}: per-source single/double/triple counts are unbalanced: "
                          f"{ {size: round(value, 3) for size, value in sizes.items()} }")
    for size in (2, 3):
        rates = {cell: per_source[cell][size] for cell in per_source if size in per_source[cell]}
        if len(set(rates.values())) > 1:
            errors.append(f"{size}-operation cases per source differ across cells: {rates}")
    return {"counts": per_cell, "per_source": per_source,
            "sources": {cell: len(names) for cell, names in sources.items()}}


def _parameter_audit(rows, errors):
    ranks = {level: index for index, level in enumerate(LEVELS)}
    checked = 0
    for row in rows:
        rank = ranks.get(row["severity"])
        if rank is None:
            continue
        for operation, entry in (row.get("parameters") or {}).items():
            name = entry.get("parameter")
            if name not in PARAMETERS:
                errors.append(f"{row['case_id']}: unknown parameter {name!r}")
                continue
            if entry.get("value") != PARAMETERS[name][rank]:
                errors.append(f"{row['case_id']}: {operation} value {entry.get('value')} does "
                              f"not match severity {row['severity']}")
            if entry.get("severity") != row["severity"]:
                errors.append(f"{row['case_id']}: {operation} parameter severity disagrees")
            checked += 1
    return {"parameters_checked": checked}


def _quality_audit(rows, warnings):
    values = [row.get("input_quality") or {} for row in rows]
    losses = [value.get("psnr") for value in values if value.get("psnr") is not None]
    weak = [row["case_id"] for row in rows
            if (row.get("input_quality") or {}).get("psnr") is not None
            and row["input_quality"]["psnr"] >= PSNR_LOSS_WARNING_DB]
    for case_id in weak:
        warnings.append(f"{case_id}: input PSNR >= {PSNR_LOSS_WARNING_DB:g} dB; the degraded "
                        "input is nearly identical to GT")
    return {"cases_with_quality": len(losses),
            "input_psnr_min": min(losses) if losses else None,
            "input_psnr_mean": (sum(losses) / len(losses)) if losses else None,
            "weak_degradation_cases": weak}


def _verify_sources(rows, errors):
    verified = 0
    for path, digest in sorted({row["source_path"]: row["source_sha256"] for row in rows}.items()):
        try:
            actual = source_digest(path)
        except Exception as error:  # noqa: BLE001
            errors.append(f"source unreadable {path}: {type(error).__name__}")
            continue
        if actual != digest:
            errors.append(f"source hash mismatch for {path}: manifest records {digest[:12]}, "
                          f"content is {actual[:12]}")
        verified += 1
    return verified


def _verify_cases(rows, root, errors, *, device):
    verified = 0
    for row in rows:
        gt_dir, input_dir = root / row["gt_path"], root / row["degraded_path"]
        if not gt_dir.is_dir() or not input_dir.is_dir():
            continue
        gt_frames, gt_fps = read_media(gt_dir)
        input_frames, input_fps = read_media(input_dir)
        if len(gt_frames) != row["frame_count"] or len(input_frames) != row["frame_count"]:
            errors.append(f"{row['case_id']}: frame count mismatch after re-decode")
            continue
        if gt_frames[0].shape[:2] != (row["height"], row["width"]):
            errors.append(f"{row['case_id']}: GT shape disagrees with the manifest")
        if not math.isclose(gt_fps, row["fps"], rel_tol=1e-6):
            errors.append(f"{row['case_id']}: GT fps disagrees with the manifest")
        if not math.isclose(input_fps, row["fps"], rel_tol=1e-6):
            errors.append(f"{row['case_id']}: input fps disagrees with the manifest")
        if _asset_hash(gt_dir) != row.get("gt_sha256"):
            errors.append(f"{row['case_id']}: GT content hash differs from the manifest")
        if _asset_hash(input_dir) != row.get("input_sha256"):
            errors.append(f"{row['case_id']}: input content hash differs from the manifest")
        clip, _fps, _alignment = load_clip(row["source_path"], frames=row["frame_count"],
                                           fps=row["fps"], max_side=row.get("max_side"))
        import numpy as np
        if any(not np.array_equal(a, b) for a, b in zip(gt_frames, clip)):
            errors.append(f"{row['case_id']}: GT pixels differ from the clean source")
        verified += 1
    return verified


# --- provenance ------------------------------------------------------------


def _code_hash():
    import baseline.benchmark.gt_dataset as module
    from baseline.data import degradations, unseen_combinations
    return {
        "gt_dataset": _asset_hash(module.__file__),
        "degradations": _asset_hash(degradations.__file__),
        "unseen_combinations": _asset_hash(unseen_combinations.__file__),
    }


def _versions():
    import cv2
    import numpy
    versions = {"numpy": numpy.__version__, "opencv": cv2.__version__}
    try:
        import av
        versions["pyav"] = av.__version__
        versions["libavcodec"] = list(av.library_versions["libavcodec"])
    except Exception:  # noqa: BLE001 - compression cases will fail loudly later
        versions["pyav"] = None
    return versions


def build_provenance(protocol, manifest_path):
    from baseline.benchmark.protocol import file_sha256
    return {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": file_sha256(protocol),
        "manifest_sha256": file_sha256(manifest_path),
        "code": _code_hash(),
        "versions": _versions(),
        "training": False,
        "downloads": False,
    }


# --- orchestration ---------------------------------------------------------


def prepare(*, sources, output, counts, frames=16, fps=24.0, combo_sizes=(2, 3),
            severities=("medium",), seed=0, identity="set", combos_per_size=1,
            unseen_fraction=DEFAULT_UNSEEN_FRACTION, limit=None, source_limit=None,
            max_side=None, resume=False, plan_only=False, device="cpu", progress=None):
    """Plan, synthesize, write the manifest and audit. Returns a small summary.

    ``plan_only`` writes the fixed split and manifest but no frames, so the
    protocol can be reviewed before spending storage on video.
    """
    output = Path(output).expanduser().resolve()
    if output.exists() and not resume and not plan_only:
        raise DatasetError(f"Choose a fresh output directory: {output}")
    stored = _stored_declarations(output) if resume else None
    if stored is not None:
        # A resume must reuse the split that was fixed when the dataset was
        # created. Re-planning from the current source list would silently move
        # sources between cells whenever a source was added or removed since.
        source_split, combo_decl = stored
        known = {row["source_id"] for row in source_split["sources"]}
        ignored = sorted(row["source_id"] for row in sources if row["source_id"] not in known)
        if ignored and progress:
            progress({"phase": "plan", "status": "sources_ignored", "sources": ignored[:10],
                      "count": len(ignored)})
        cases, _planned_split, _planned_combos = plan_dataset(
            sources, seed=source_split["split_seed"], counts=counts,
            combo_sizes=tuple(combo_decl.get("combo_sizes") or combo_sizes),
            severities=list(severities),
            combos_per_size=combos_per_size,
            unseen_fraction=combo_decl.get("unseen_combo_fraction", unseen_fraction),
            identity=combo_decl.get("combination_identity", identity),
            frames=frames, fps=fps, limit=limit, source_limit=source_limit,
            max_side=max_side,
            source_split_declaration=source_split, combo_declaration=combo_decl)
    else:
        cases, source_split, combo_decl = plan_dataset(
            sources, seed=seed, counts=counts, combo_sizes=combo_sizes,
            severities=list(severities),
            combos_per_size=combos_per_size, unseen_fraction=unseen_fraction, identity=identity,
            frames=frames, fps=fps, limit=limit, source_limit=source_limit, max_side=max_side)
    if not cases:
        raise DatasetError("The plan is empty")
    output.mkdir(parents=True, exist_ok=True)
    if stored is None:
        (output / SOURCE_SPLIT).write_text(json.dumps(source_split, indent=2))
        (output / COMBO_SPLIT).write_text(json.dumps(combo_decl, indent=2))
    protocol = {
        "protocol_version": PROTOCOL_VERSION,
        "same_resolution": True,
        # None = degrade at the source's native resolution (v1 behaviour).
        # 512 = area-resize first, the order the Identifier was trained on.
        "max_side": max_side,
        "degradation_order": ("resize_then_degrade" if max_side else "degrade_native"),
        "same_fps": True,
        "has_gt": True,
        "operations": list(ALLOWED_OPERATIONS),
        "excluded_operations": EXCLUDED_OPERATIONS,
        "severities": list(severities),
        "frames": frames,
        "fps": fps,
        "seed": seed,
        "combination_identity": identity,
        "combo_sizes": sorted(combo_sizes),
        "combos_per_size": combos_per_size,
        "unseen_combo_fraction": unseen_fraction,
        "split_counts": {"train": counts["train"], "val": counts["val"],
                         "test": counts["test_seen_combo"]},
        "storage": {"gt": "PNG frames (lossless)", "degraded": "PNG frames (lossless)",
                    "jpeg": False,
                    "note": "H.264 is an intermediate of the compression degradation only; "
                            "every stored frame is lossless"},
        "frame_metrics": {"psnr": "RGB, per-frame -> within-video mean, reference = GT",
                          "input_side_only": True},
        "counts": {},
    }
    if plan_only:
        counts = {cell: sum(case["split"] == cell for case in cases) for cell in CELLS}
        protocol["counts"] = counts
        protocol["planned_only"] = True
        (output / PROTOCOL).write_text(json.dumps(protocol, indent=2))
        manifest_rows = [{"case_id": case["case_id"], "split": case["split"],
                          "operations": case["operations"], "severity": case["severity"],
                          "seed": case["seed"], "planned_only": True} for case in cases]
        (output / MANIFEST).write_text("".join(json.dumps(row) + "\n" for row in manifest_rows))
        return {"planned": len(cases), "counts": counts, "plan_only": True,
                "output": str(output)}

    manifest_rows, skipped = generate_cases(cases, output, resume=resume,
                                            device=device, progress=progress)
    (output / MANIFEST).write_text("".join(json.dumps(row) + "\n" for row in manifest_rows))
    counts = {cell: sum(row["split"] == cell for row in manifest_rows) for cell in CELLS}
    protocol["counts"] = counts
    (output / PROTOCOL).write_text(json.dumps(protocol, indent=2))
    provenance = build_provenance(output / PROTOCOL, output / MANIFEST)
    provenance["sources"] = sorted({row["source_id"]: row["source_sha256"]
                                    for row in manifest_rows}.items())
    (output / PROVENANCE).write_text(json.dumps(provenance, indent=2))
    report = audit_dataset(output, verify_pixels=False, verify_sources=False)
    (output / AUDIT).write_text(json.dumps(report, indent=2))
    return {"generated": len(manifest_rows), "skipped": skipped, "counts": counts,
            "ready": report["ready"], "errors": report["errors"],
            "output": str(output)}


def load_manifest(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise DatasetError(f"Empty manifest: {path}")
    return rows
