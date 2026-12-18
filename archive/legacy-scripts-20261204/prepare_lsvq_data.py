"""Publish LSVQ manifests for the InternLM Assessor.

Why a separate adapter
----------------------
LSVQ stores MOS on a pairwise-ranking-fitted 0-100 scale whose spread differs
sharply from the corpora the Assessor already trains on:

    corpus     n       mean    sd     p5      p95
    FineVD     4056    56.57   18.58  23.86   85.00
    KoNViD-1k   960    50.55   16.24  21.08   74.00
    LSVQ      28056    59.78   10.67  41.32   76.06

Concatenating the raw scores teaches the model the dataset identity: "tight
around 60" means LSVQ, "wide 0-100" means FineVD. The ordering inside LSVQ is
what carries quality information, so we keep it exactly and only fix the scale.

Normalization
-------------
``quantile`` (default) maps each LSVQ score onto the empirical quantile of a
reference corpus and then through that corpus' value axis. The map is monotone
non-decreasing, so no two LSVQ videos swap order, while matching the reference
distribution's mean, sd and tails. It cannot be strictly increasing: the
reference corpus has ties, so neighbour scores that land inside a tied stretch
of the reference share one output value and their pairwise order is lost.
``prepare`` measures that loss (``mapping_check`` in ``provenance.json``) and
fails if any pair is actually reversed. ``minmax`` is the naive alternative
(affine to [0,100]) and exists only so the two policies can be compared in an
ablation. ``raw`` keeps the published numbers untouched.

The chosen policy is written to the manifest as ``mos`` and the untouched
value is kept as ``mos_original``, mirroring the KoNViD/FineVD adapters.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline.data.assessor import sha256

SPLITS = ("train", "val", "test")


def read_labels(path):
    """Parse ``relative/video.mp4, -1, -1, mos`` into validated rows."""
    rows, seen = [], set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 4:
            raise ValueError(f"{path}:{number}: expected 4 comma-separated fields")
        name, score = parts[0], float(parts[3])
        if Path(name).name != name.split("/")[-1] or not name.endswith(".mp4"):
            raise ValueError(f"{path}:{number}: unsafe video name {name!r}")
        if name in seen:
            raise ValueError(f"{path}:{number}: duplicate video {name}")
        if not math.isfinite(score) or not 0 <= score <= 100:
            raise ValueError(f"{path}:{number}: MOS must be finite in [0,100], got {score}")
        seen.add(name)
        rows.append(dict(filename=name, mos_original=score))
    if not rows:
        raise ValueError(f"Empty annotation file: {path}")
    return rows


def reference_distribution(manifests):
    """Sorted pool of the already-published MOS values used as the target scale."""
    values = []
    for manifest in manifests:
        for line in Path(manifest).read_text(encoding="utf-8").splitlines():
            if line.strip():
                values.append(float(json.loads(line)["mos"]))
    if not values:
        raise ValueError("Reference manifests contain no MOS values")
    return sorted(values)


def empirical_quantile_map(scores, reference):
    """Map every distinct LSVQ score onto the reference's quantile function.

    Rank-based, not value-based: LSVQ scores are pairwise-fit, so their absolute
    level is not comparable across corpora, but their ordering is. Each distinct
    score takes the mid-rank of its tied group, which becomes a quantile ``p`` in
    [0, 1]; the output is the reference distribution read at ``p``, linearly
    interpolated between neighbouring order statistics.

    Interpolating rather than snapping to the nearest reference value matters:
    LSVQ has more distinct scores than the reference has values, so snapping
    would collapse neighbours into ties and quietly perturb the ranking.

    Interpolation cannot make the map *strictly* increasing, because the
    reference corpus itself has ties (6272 values, ~1600 distinct). Wherever
    two neighbouring order statistics are equal the map is flat, and LSVQ
    scores landing in that flat stretch stay tied. That is faithful to the
    target distribution rather than a bug: forcing strictness would mean
    bending the reference scale by adding jitter. The resulting SRCC loss is
    measured and reported, not assumed (see ``mapping_check`` in provenance).
    """
    distinct = sorted(set(scores))
    n = len(reference)
    if len(distinct) == 1:
        return {distinct[0]: statistics.median(reference)}

    # Mid-rank of each distinct score inside the full score list, so tied
    # scores share one output instead of being split arbitrarily.
    position, start = {}, 0
    counts = {}
    for score in scores:
        counts[score] = counts.get(score, 0) + 1
    for score in distinct:
        count = counts[score]
        position[score] = start + (count - 1) / 2
        start += count
    total = max(len(scores) - 1, 1)

    mapping = {}
    for score in distinct:
        p = position[score] / total
        low = p * (n - 1)
        left, right = int(math.floor(low)), min(int(math.floor(low)) + 1, n - 1)
        weight = low - left
        mapping[score] = reference[left] * (1 - weight) + reference[right] * weight
    return mapping


def _midranks(values):
    """Ranks with ties averaged, so a score tie is not broken arbitrarily."""
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start
        while stop + 1 < len(order) and values[order[stop + 1]] == values[order[start]]:
            stop += 1
        average = (start + stop) / 2 + 1
        for position in range(start, stop + 1):
            ranks[order[position]] = average
        start = stop + 1
    return ranks


def mapping_check(scores, transform):
    """Measure how much of LSVQ's own ordering the rescale actually keeps.

    Reported instead of asserted: the reference distribution has ties, so the
    map must be flat on some intervals and SRCC cannot reach exactly 1. What we
    need to know is by how much, and whether any pair is ever *reversed*.
    """
    mapped = [transform(score) for score in scores]
    pairs = sorted({(score, value) for score, value in zip(scores, mapped)})
    steps = [right[1] - left[1] for left, right in zip(pairs, pairs[1:])]
    # A decrease below this is float rounding in the interpolation, not an
    # ordering change; the observed noise floor is ~1.4e-14 on a 0-100 scale.
    tolerance = 1e-9
    real_reversals = [step for step in steps if step < -tolerance]
    flat = [step for step in steps if abs(step) <= tolerance]
    rank_x, rank_y = _midranks(scores), _midranks(mapped)
    n = len(scores)
    mean_x, mean_y = sum(rank_x) / n, sum(rank_y) / n
    cov = sum((a - mean_x) * (b - mean_y) for a, b in zip(rank_x, rank_y))
    var_x = sum((a - mean_x) ** 2 for a in rank_x)
    var_y = sum((b - mean_y) ** 2 for b in rank_y)
    return dict(
        srcc=round(cov / math.sqrt(var_x * var_y), 12) if var_x and var_y else None,
        distinct_input=len({score for score, _ in pairs}),
        distinct_output=len({value for _, value in pairs}),
        reversed_pairs=len(real_reversals),
        max_decrease=max((abs(step) for step in real_reversals), default=0.0),
        collapsed_neighbours=len(flat),
        tolerance=tolerance)


def prepare(root, output, *, test_manifest, reference_manifests, policy="quantile",
            limit=None, seed=0):
    root, output = Path(root).expanduser().resolve(), Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Choose a fresh manifest output directory: {output}")
    if policy not in ("quantile", "minmax", "raw"):
        raise ValueError("policy must be quantile, minmax or raw")
    labels_dir = root / "labels"
    videos_dir = root / "videos"
    if test_manifest not in ("labels_test.txt", "labels_1080p.txt"):
        raise ValueError("test_manifest must be labels_test.txt or labels_1080p.txt")
    # ``val`` is the split used for model selection; the other test split is
    # published as ``test`` and must never be trained on or selected against.
    val_source, test_source = test_manifest, (
        "labels_1080p.txt" if test_manifest == "labels_test.txt" else "labels_test.txt")
    sources = {"train": "train_labels.txt", "val": val_source, "test": test_source}
    parsed = {split: read_labels(labels_dir / sources[split]) for split in SPLITS}

    # The published splits are disjoint; assert it rather than trusting the docs,
    # because a leak here silently inflates every reported number.
    names = {split: {row["filename"] for row in rows} for split, rows in parsed.items()}
    for left in SPLITS:
        for right in SPLITS:
            if left < right and names[left] & names[right]:
                raise ValueError(f"LSVQ splits {left} and {right} overlap")

    reference = reference_distribution(reference_manifests)
    reference_stats = dict(
        n=len(reference), mean=statistics.fmean(reference),
        sd=statistics.pstdev(reference), min=reference[0], max=reference[-1],
        p5=reference[len(reference) // 20], p95=reference[len(reference) * 19 // 20])

    # Fit the map on every published LSVQ score, not just the training split:
    # the transform must be identical for train/val/test, otherwise the splits
    # land on different scales and validation measures something else.
    all_scores = [row["mos_original"] for rows in parsed.values() for row in rows]
    if policy == "quantile":
        mapping = empirical_quantile_map(all_scores, reference)
        transform = lambda score: mapping[score]
        check = mapping_check(all_scores, transform)
        # The reference corpus has ties, so the map is flat on some intervals
        # and cannot be strictly increasing; what must never happen is a pair
        # coming out *reversed*, because that would damage the learning signal.
        if check["reversed_pairs"]:
            raise AssertionError(
                f"Quantile map reverses {check['reversed_pairs']} score pairs "
                f"(max {check['max_decrease']:.3g}); refusing to publish a "
                f"manifest whose targets disagree with LSVQ's own ordering")
    elif policy == "minmax":
        low, high = min(all_scores), max(all_scores)
        transform = lambda score: 100.0 * (score - low) / (high - low) if high > low else 50.0
        check = mapping_check(all_scores, transform)
    else:
        transform = lambda score: score
        check = mapping_check(all_scores, transform)

    # Only keep rows whose video actually exists: yfcc batches may still be
    # downloading, and a manifest pointing at absent files fails later in
    # MOSDataset with a much less obvious error.
    missing, prepared = {}, {}
    for split, rows in parsed.items():
        kept, absent = [], 0
        for row in rows:
            path = videos_dir / row["filename"]
            if not path.is_file():
                absent += 1
                continue
            kept.append({**row, "video": str(path), "dataset": "LSVQ",
                         "mos": float(transform(row["mos_original"]))})
        prepared[split] = kept
        if absent:
            missing[split] = absent

    if not prepared["train"]:
        raise ValueError("No LSVQ training videos are present; finish downloading first")
    if limit:
        prepared["train"] = prepared["train"][:limit]

    train_names = {row["filename"] for row in prepared["train"]}
    leaked = train_names & {row["filename"] for row in prepared["test"]}
    if leaked:
        raise ValueError(f"{len(leaked)} LSVQ videos appear in both train and test")

    label_hashes = {split: sha256(labels_dir / sources[split]) for split in SPLITS}
    train_mos = [row["mos"] for row in prepared["train"]]
    provenance = dict(
        dataset="LSVQ", videos_root=str(videos_dir), normalization=policy,
        policy_detail=("each score mapped to the reference corpus value at its own "
                       "within-LSVQ quantile; monotone, so SRCC is preserved"
                       if policy == "quantile" else
                       "affine rescale of the observed LSVQ range to [0,100]"
                       if policy == "minmax" else "published LSVQ scores unmodified"),
        reference_manifests=[str(Path(p).resolve()) for p in reference_manifests],
        reference_stats=reference_stats,
        mapping_check=check,
        mos_original_range=[min(r["mos_original"] for r in prepared["train"]),
                            max(r["mos_original"] for r in prepared["train"])],
        mos_range=[min(train_mos), max(train_mos)],
        mos_mean=statistics.fmean(train_mos), mos_sd=statistics.pstdev(train_mos),
        label_sha256=label_hashes,
        counts={split: len(rows) for split, rows in prepared.items()},
        labels_without_local_video=missing,
        split_policy=(f"train_labels.txt -> train; {test_manifest} -> val; "
                      "labels_1080p.txt held out as an extra test split, never trained on"),
        limitation=("LSVQ scores are pairwise-ranking fitted, not absolute subjective "
                    "ratings; the quantile policy makes them comparable in distribution "
                    "but cannot recover the true absolute scale"))

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".lsvq-manifest-", dir=output.parent))
    try:
        for split, rows in prepared.items():
            (staging / f"{split}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows))
        (staging / "provenance.json").write_text(json.dumps(provenance, indent=2))
        staging.rename(output)
    except Exception:
        import shutil
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(json.dumps({key: provenance[key] for key in
                      ("dataset", "normalization", "counts", "mos_range", "mos_mean")}), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("/data0/rrj/datasets/lsvq"))
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data/assessor-lsvq")
    parser.add_argument("--test-manifest", default="labels_test.txt",
                        help="LSVQ split used for validation (labels_test.txt or labels_1080p.txt)")
    parser.add_argument("--reference-manifests", nargs="+", required=True,
                        help="Already-published manifests whose MOS scale LSVQ should adopt")
    parser.add_argument("--policy", default="quantile", choices=("quantile", "minmax", "raw"))
    parser.add_argument("--limit", type=int, default=None,
                        help="Keep only the first N training rows (smoke runs)")
    args = parser.parse_args()
    prepare(args.root, args.output, test_manifest=args.test_manifest,
            reference_manifests=args.reference_manifests, policy=args.policy,
            limit=args.limit)


if __name__ == "__main__":
    main()
