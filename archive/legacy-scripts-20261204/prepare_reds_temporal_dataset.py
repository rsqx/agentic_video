"""Build REDS temporal clips with the MoA-VD low-light and noise mechanisms."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baseline.data.degradations import PARAMETERS
from baseline.data.identifier import source_digest
from baseline.media import read_media, write_frames
from baseline.reproduction import fingerprint
from baseline.video_io import validate_frames

FRAMES = 48
WINDOW = 8
CLEAN = (1.0, 0)
SEVERITIES = {
    name: {"hsv_v_gain": PARAMETERS["light_multiplier"][rank],
           "noise_sigma": PARAMETERS["noise_sigma"][rank]}
    for rank, name in enumerate(("low", "medium", "high"), 1)
}
DARK = (SEVERITIES["medium"]["hsv_v_gain"], 0)
NOISE_LOW = SEVERITIES["low"]["noise_sigma"]
NOISE_MEDIUM = SEVERITIES["medium"]["noise_sigma"]
NOISE_HIGH = SEVERITIES["high"]["noise_sigma"]
NOISE = (1.0, NOISE_HIGH)
NOISE_MODELS = ("gaussian", "poisson")
SOURCE_SPLITS = {"val": "val", "test_seen_combo": "test", "test_unseen_combo": "test"}


def load_sources(manifest):
    sources, train_ids, train_hashes = {}, set(), set()
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        source_id, digest = row["source_id"], row["source_sha256"]
        if row["split"] == "train":
            train_ids.add(source_id)
            train_hashes.add(digest)
            continue
        split = SOURCE_SPLITS.get(row["split"])
        if split is None:
            continue
        path = (manifest.parent / row["source_path"]).resolve()
        record = (split, path, digest, float(row["fps"]))
        if sources.setdefault(source_id, record) != record:
            raise ValueError(f"Inconsistent source metadata for REDS {source_id}")
    if set(sources) & train_ids or any(row[2] in train_hashes for row in sources.values()):
        raise ValueError("A REDS training source appears in the validation or test split")
    if len({row[2] for row in sources.values()}) != len(sources):
        raise ValueError("Duplicate held-out REDS source content")
    counts = Counter(row[0] for row in sources.values())
    if any(counts[split] < 2 or counts[split] % 2 for split in ("val", "test")):
        raise ValueError("Each held-out split needs a positive even number of sources for cut controls")
    return sources


def select_excerpt(path, max_side):
    """Choose the most active of three overlapping 48-frame excerpts."""
    paths = sorted(path.glob("*.png"))[:96]
    if len(paths) < FRAMES:
        raise ValueError(f"Expected at least {FRAMES} frames in {path}")
    frames = [cv2.imread(str(frame)) for frame in paths]
    validate_frames(frames)
    candidates = [start for start in (0, 24, 48) if start + FRAMES <= len(frames)]
    thumb = [cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36),
                        interpolation=cv2.INTER_AREA).astype(np.float32) for frame in frames]
    motion = [float(np.abs(left - right).mean() / 255) for left, right in zip(thumb, thumb[1:])]
    scores = {start: float(np.mean(motion[start:start + FRAMES - 1])) for start in candidates}
    start = max(candidates, key=scores.get)
    height, width = frames[0].shape[:2]
    scale = min(1.0, max_side / max(height, width))
    size = tuple(int(side * scale) // 8 * 8 for side in (width, height))
    if min(size) < 16:
        raise ValueError(f"Clip too small after resize: {path} -> {size}")
    clip = [cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC)
            for frame in frames[start:start + FRAMES]]
    return clip, {"start": start, "end": start + FRAMES, "thumb_motion_score": scores[start]}


def noisy_profiles():
    for start, name in ((16, "aligned"), (21, "offset")):
        yield (f"dark_to_noise_{name}", [DARK] * start + [NOISE] * (FRAMES - start),
               [{"kind": "type_change", "frame": start, "from": "dark", "to": "noise"}])

    yield ("noise_severity", [(1.0, NOISE_LOW)] * 16 + [NOISE] * 19 + [(1.0, NOISE_LOW)] * 13,
           [{"kind": "severity_change", "frame": 16, "from_sigma": NOISE_LOW, "to_sigma": NOISE_HIGH},
            {"kind": "severity_change", "frame": 35, "from_sigma": NOISE_HIGH, "to_sigma": NOISE_LOW}])
    mixed = (DARK[0], NOISE_HIGH)
    yield ("dark_noise_overlap", [DARK] * 16 + [mixed] * 16 + [NOISE] * 16,
           [{"kind": "type_change", "frame": 16, "from": "dark", "to": "dark+noise"},
            {"kind": "type_change", "frame": 32, "from": "dark+noise", "to": "noise"}])
    yield "stable_noise", [(1.0, NOISE_MEDIUM)] * FRAMES, []


def profiles():
    for scenario, profile, events in noisy_profiles():
        for model in NOISE_MODELS:
            yield f"{scenario}_{model}", profile, events, model
    yield ("dark_ramp", [CLEAN] * 12 + [(float(gain), 0) for gain in np.linspace(1, DARK[0], 24)]
           + [DARK] * 12, [{"kind": "gradual_change", "start": 12, "end": 36}], "none")
    yield ("dark_pulse", [CLEAN] * 21 + [DARK] * 2 + [CLEAN] * 25,
           [{"kind": "transient", "start": 21, "end": 23}], "none")
    yield "stable_dark", [(SEVERITIES["low"]["hsv_v_gain"], 0)] * FRAMES, [], "none"
    yield "clean_motion", [CLEAN] * FRAMES, [], "none"
    gain = np.linspace(DARK[0], SEVERITIES["low"]["hsv_v_gain"], FRAMES)
    yield ("smooth_exposure", [(float(value), 0) for value in gain],
           [{"kind": "gradual_change", "start": 0, "end": FRAMES}], "none")


def degrade_frames(clean, profile, noise_model, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    for frame, (gain, sigma) in zip(clean, profile, strict=True):
        if gain != 1:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            hsv[..., 2] = np.rint(hsv[..., 2].astype(np.float32) * gain).clip(0, 255).astype(np.uint8)
            frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        if sigma == 0:
            yield frame
            continue
        if noise_model == "gaussian":
            values = frame.astype(np.float32) + rng.normal(0, sigma, frame.shape)
        elif noise_model == "poisson":
            # Match the Gaussian standard deviation at mid-grey.
            peak = 0.5 / (sigma / 255.0) ** 2
            values = rng.poisson(frame.astype(np.float64) * (peak / 255)) * (255 / peak)
        else:
            raise ValueError(f"Invalid noise model for a noisy frame: {noise_model}")
        yield np.clip(np.rint(values), 0, 255).astype(np.uint8)


def write_case(output, case_id, scenario, split, sources, clean, gt, fps, profile, events,
               *, seed, cuts=(), noise_model="none"):
    case_seed = int.from_bytes(hashlib.sha256(f"{seed}:{case_id}".encode()).digest()[:8], "big")
    input_path = Path("inputs") / case_id
    write_frames(output / input_path, list(degrade_frames(clean, profile, noise_model, case_seed)), fps)
    height, width = clean[0].shape[:2]
    return {
        "id": case_id, "scenario": scenario, "split": split, "sources": sources,
        "input": str(input_path), "gt": str(gt), "frame_count": len(clean), "fps": fps,
        "height": height, "width": width, "seed": case_seed,
        "expected_shot_boundaries": list(cuts),
        "shot_boundaries": list(cuts),
        "expected_degradation_boundaries": [item["frame"] for item in events if "frame" in item],
        "degradation_events": events,
        "noise_model": noise_model, "exposure_noise_profile": profile,
    }


def write_manifest(path, rows):
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))


def audit_dataset(directory, clips, final_output):
    from baseline.experiments import load_manifest
    from baseline.orchestrator.local_restoration.windows import plan_shots

    rows = load_manifest(directory / "manifest.jsonl")
    automatic = load_manifest(directory / "manifest_auto_shots.jsonl")
    if any({key: value for key, value in row.items() if key != "shot_boundaries"} != other
           for row, other in zip(rows, automatic, strict=True)):
        raise ValueError("Automatic-cut manifest differs outside explicit cut labels")
    gt_paths, replayed = set(), 0
    for row in rows:
        clip, fps = read_media(row["input"])
        gt, gt_fps = read_media(row["gt"])
        cuts = row["shot_boundaries"]
        geometry = (row["height"], row["width"], 3)
        if (len(clip) != row["frame_count"] or len(gt) != len(clip)
                or gt[0].shape != geometry or clip[0].shape != geometry
                or fps != row["fps"] or gt_fps != fps or cuts != row["expected_shot_boundaries"]):
            raise ValueError(f"Incorrect geometry, FPS or cut labels: {row['id']}")
        if row["gt"] not in gt_paths:
            shots = plan_shots(len(clip), cuts)
            original = (frame for source, (start, end) in zip(row["sources"], shots, strict=True)
                        for frame in clips[source][start:end])
            if any(not np.array_equal(frame, reference)
                   for frame, reference in zip(gt, original, strict=True)):
                raise ValueError(f"GT differs from resized REDS source: {row['id']}")
            gt_paths.add(row["gt"])
        profile = row["exposure_noise_profile"]
        if any(not 0 < index < len(clip) or profile[index - 1] == profile[index]
               for index in row["expected_degradation_boundaries"]):
            raise ValueError(f"Missing labelled degradation change: {row['id']}")
        expected = degrade_frames(gt, profile, row["noise_model"], row["seed"])
        if any(not np.array_equal(frame, reference) for frame, reference in zip(clip, expected, strict=True)):
            raise ValueError(f"Stored input differs from the declared recipe: {row['id']}")
        replayed += len(clip)
    print(f"Verified {len(rows)} pairs and {replayed} degraded frames -> {final_output}", flush=True)
    return {"ready": True, "case_pairs": len(rows), "input_frames_replayed": replayed,
            "ground_truth_clips_verified_against_REDS": len(gt_paths),
            "splits": dict(Counter(row["split"] for row in rows)),
            "noise_models": dict(Counter(row["noise_model"] for row in rows)),
            "expected_hard_cuts": sum(len(row["expected_shot_boundaries"]) for row in rows),
            "expected_discrete_degradation_steps": sum(
                len(row["expected_degradation_boundaries"]) for row in rows),
            "manifests_accepted_by_ablation_loader": ["manifest.jsonl", "manifest_auto_shots.jsonl"]}


def generate(source_manifest, output, seed, max_side):
    if output.exists():
        raise FileExistsError(output)
    sources = load_sources(source_manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staged = Path(temp) / "dataset"
        staged.mkdir()
        clips, inventory, cases = {}, {}, []
        for source_id, (split, path, digest, fps) in sorted(sources.items()):
            if source_digest(path) != digest:
                raise ValueError(f"REDS source no longer matches its manifest checksum: {source_id}")
            clean, excerpt = select_excerpt(path, max_side)
            inventory[source_id] = {"split": split, "source_path": str(path),
                                    "source_sha256": digest, "fps": fps, **excerpt}
            clips[source_id] = clean
            gt = Path("gt") / source_id
            write_frames(staged / gt, clean, fps)
            for scenario, profile, events, noise_model in profiles():
                cases.append(write_case(staged, f"{source_id}__{scenario}", scenario, split,
                                        [source_id], clean, gt, fps, profile, events,
                                        seed=seed, noise_model=noise_model))
            print(f"{split} REDS {source_id}: {clean[0].shape[1]}x{clean[0].shape[0]} "
                  f"source frames [{excerpt['start']}, {excerpt['end']})", flush=True)

        for split in ("val", "test"):
            ids = [key for key, row in inventory.items() if row["split"] == split]
            for pair, (left, right) in enumerate(zip(ids[::2], ids[1::2], strict=True)):
                cut = 24 if pair % 2 == 0 else 21
                clean = clips[left][:cut] + clips[right][cut:]
                fps = inventory[left]["fps"]
                if fps != inventory[right]["fps"]:
                    raise ValueError(f"Hard-cut control requires equal FPS: {left}, {right}")
                scenario, strength = ("hard_cut_clean", CLEAN) if pair % 2 == 0 else ("hard_cut_dark", DARK)
                case_id = f"{left}_{right}__{scenario}"
                gt = Path("gt") / case_id
                write_frames(staged / gt, clean, fps)
                cases.append(write_case(staged, case_id, scenario, split, [left, right], clean, gt,
                                        fps, [strength] * FRAMES, [], seed=seed, cuts=[cut]))

        manifest = staged / "manifest.jsonl"
        automatic = staged / "manifest_auto_shots.jsonl"
        write_manifest(manifest, cases)
        write_manifest(automatic, ({key: value for key, value in row.items() if key != "shot_boundaries"}
                                   for row in cases))
        protocol = {
            "dataset": "local-restoration-reds-temporal-v2",
            "paper_reference": "MoA-VR, arXiv:2510.08508, Sec. III-B, p. 5",
            "paper_exact_recipe": False,
            "severity_values": SEVERITIES,
            "severity_source": "Project video proxy low/medium/high parameters",
            "noise_variants": list(NOISE_MODELS),
            "profile_columns": ["hsv_v_gain", "noise_sigma_8bit_or_poisson_midgray_equivalent"],
            "poisson_calibration": "peak = 0.5 / (sigma / 255)^2",
            "gt_resize": "bicubic, aspect ratio preserved with dimensions rounded down to multiples of 8",
            "source_manifest": fingerprint(source_manifest),
            "builder": fingerprint(__file__),
            "seed": seed,
            "frames": FRAMES, "max_side": max_side, "reference_window_frames": WINDOW,
            "degradation_order": "bicubic GT resize, HSV V-channel gain, optional Gaussian or Poisson noise",
            "geometry": "same resolution, same frame count and same FPS as paired GT",
            "annotations": "Zero-based indices. Intervals are half-open. A transient is a suppression "
                           "control; gradual events have intervals and no exact cut.",
            "manifests": {path.name: fingerprint(path)["sha256"] for path in (manifest, automatic)},
            "sources": inventory,
            "counts": {split: dict(Counter(row["scenario"] for row in cases if row["split"] == split))
                       for split in ("val", "test")},
        }
        (staged / "protocol.json").write_text(json.dumps(protocol, indent=2, allow_nan=False) + "\n")
        audit = audit_dataset(staged, clips, output)
        (staged / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
    print(output / "manifest.jsonl", dict(Counter(row["split"] for row in cases)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--max-side", type=int, default=512)
    args = parser.parse_args()
    if args.max_side < 16:
        parser.error("--max-side must be at least 16")
    cv2.setNumThreads(1)
    generate(args.source_manifest.resolve(), args.output.resolve(), args.seed, args.max_side)


if __name__ == "__main__":
    main()
