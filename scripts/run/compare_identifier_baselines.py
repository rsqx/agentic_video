"""Run two Identifier checkpoints through the same whole-clip baseline."""
from argparse import ArgumentParser
from collections import Counter
import fcntl
import json
from math import isclose
from pathlib import Path
from random import Random
from statistics import fmean
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/eval"))

from baseline.agents.identifier import Identifier, level_schema
from baseline.benchmark.geometry_scoring import align_input
from baseline.config import load_config
from baseline.data.identifier import read_rows
from baseline.experiments import experiment_config, load_manifest
from baseline.media import read_media
from baseline.orchestrator.factory import build_loop
from baseline.reproduction import fingerprint


V4 = ROOT / "data/benchmark/identifier-reds-v4"
MANIFEST = V4 / "test_same_geometry.jsonl"
TEMPORAL_MANIFEST = V4 / "test_temporal_same_geometry.jsonl"
PIPELINE = ROOT / "configs/moa_vr.yaml"
CHECKPOINTS = {
    "four": ROOT / "experiments/identifier-qwen-reds236-run2-fourlevel/epoch-010/identifier.yaml",
    "five": ROOT / "configs/identifier_e011_fivelevel.yaml",
}


def write_record(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def pair_rows(manifest):
    rows = read_rows(manifest)
    controls = {}
    for row in rows:
        if not row["operations"]:
            key = row["source_sha256"], tuple(row["source_clip"])
            if key in controls:
                raise ValueError(f"Duplicate clean reference for {key}")
            controls[key] = row
    if len(rows) != 782 or len(controls) != 23 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected the frozen REDS v2 test split")
    pairs = []
    for row in rows:
        key = row["source_sha256"], tuple(row["source_clip"])
        clean = controls[key]
        for media in (row, clean):
            if not (manifest.parent / media["video"]).is_dir():
                raise FileNotFoundError(media["video"])
        if row["split"] != "test" or clean["source_id"] != row["source_id"]:
            raise ValueError(f"{row['id']}: unexpected reference or split")
        pairs.append((row, manifest.parent / clean["video"]))
    return pairs


def temporal_pairs(manifest):
    pairs = []
    for row in load_manifest(manifest):
        if row["split"] != "test" or not row["gt"] or not row["degradation_events"]:
            raise ValueError(f"{row['id']}: expected a time-varying test clip with GT")
        normalized = dict(row, video=row["input"], severity=row["severities"],
                          timing={"retained_indices": row["retained_indices"]},
                          clean_resize={"output_hw": row["gt_shape"][:2]},
                          gt_frame_count=row["gt_frame_count"])
        pairs.append((normalized, Path(row["gt"])))
    return pairs


def moavd_pairs(manifest):
    """Rows that already carry their own clean reference and were rendered whole-clip.

    The MoA-VR projection stores one 100-frame same-geometry clip per case plus the
    matching GT directory, so no clean control row has to be paired and no temporal
    boundary has to be replayed: the retained indices are the identity.
    """
    pairs = []
    for row in read_rows(manifest):
        if row.get("split", "test") != "test" or not row.get("gt"):
            raise ValueError(f"{row['id']}: expected a test clip with its own GT")
        clip = Path(row["video"])
        gt = Path(row["gt"])
        for path in (clip, gt):
            if not path.is_dir():
                raise FileNotFoundError(path)
        indices = row["retained_indices"]
        if (not indices or indices[0] != 0 or indices[-1] + 1 != row["gt_frame_count"]
                or len(indices) != row.get("frame_count", len(indices))
                or any(a >= b for a, b in zip(indices, indices[1:]))):
            raise ValueError(f"{row['id']}: retained indices do not cover the GT")
        normalized = dict(row, video=clip, severity=row.get("severity", row.get("severities")),
                          timing={"retained_indices": row["retained_indices"]},
                          clean_resize={"output_hw": list(row["gt_shape"][:2])})
        pairs.append((normalized, gt))
    return pairs


def select_cases(pairs, count, seed, temporal):
    groups = {}
    for pair in sorted(pairs, key=lambda p: p[0]["id"]):
        row, _ = pair
        if not row["operations"]:
            continue
        severity = (json.dumps(row["severity"], sort_keys=True) if isinstance(row["severity"], dict)
                    else row["severity"])
        key = row["source_id"] if temporal else (tuple(row["operations"]), severity)
        groups.setdefault(key, []).append(pair)
    rng = Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    result = []
    active = sorted(groups)
    while active and len(result) < count:
        rng.shuffle(active)
        for key in active:
            result.append(groups[key].pop())
            if len(result) == count:
                break
        active = [key for key in active if groups[key]]
    if len(result) != count:
        raise ValueError(f"Requested {count} degraded cases, found {len(result)}")
    return sorted(result, key=lambda p: (str(p[1]), p[0]["id"]))


def config_for(name, checkpoint=None):
    config = experiment_config(load_config(PIPELINE, identifier_path=checkpoint or CHECKPOINTS[name]), "linear")
    config["orchestrator"] = {"type": "baseline"}
    config["agents"]["router"].update(type="offline", trigger_level="low")
    identifier = config["agents"]["identifier"]
    levels = level_schema(f"{name}_level")
    identifier.update(severity_schema=f"{name}_level", severity_levels=levels, lora_trainable=False)
    # Linear mode keeps the tool output before calling the Assessor. Its label
    # is diagnostic only, so this comparison needs no second GPU model.
    config["agents"]["assessor"] = {"type": "stub", "severity_levels": levels}
    for tool in config["toolbox"]["image_tools"]["video_frame_interpolation"]:
        config["toolbox"]["models"][tool]["target_fps"] = 24
    return config


def spatially_align(frames, gt):
    if frames[0].shape == gt[0].shape:
        return frames
    return align_input("sr", frames, gt)[0]


def score_frames(frames, gt):
    return [
        float(np.mean(np.square(np.subtract(frame, ref, dtype=np.float32)), dtype=np.float64))
        for frame, ref in zip(frames, gt, strict=True)
    ]


def psnr(mse):
    return fmean(-10.0 * float(np.log10(value / 65025.0 + 1e-8)) for value in mse)


def evaluate(loop, row, input_path, gt, gt_fps):
    frames, fps = read_media(input_path)
    retained = row["timing"]["retained_indices"]
    if (len(retained) != len(frames) or retained[0] != 0 or retained[-1] >= len(gt)
            or any(b <= a for a, b in zip(retained, retained[1:]))
            or not isclose(fps, row["fps"], abs_tol=1e-6)
            or not isclose((len(frames) - 1) / fps, retained[-1] / gt_fps, abs_tol=1e-6)
            or list(gt[0].shape[:2]) != row["clean_resize"]["output_hw"]
            or len(gt) != row.get("gt_frame_count", len(gt))):
        raise ValueError(f"{row['id']}: invalid clean reference or frame mapping")
    gt = gt[:retained[-1] + 1]
    sparse = len(frames) != len(gt)
    aligned_input = spatially_align(frames, gt)
    if sparse:
        aligned_input = align_input("vfi", aligned_input, gt, retained)[0]
    input_mse = score_frames(aligned_input, gt)
    record = dict(id=row["id"], source_id=row["source_id"], operations=row["operations"],
                  severity=row.get("severity", row.get("severities")), input_mse=input_mse, output_mse=None)
    try:
        result = loop.restore_frames(frames, fps)
    except ValueError as error:
        if "Invalid local Qwen identification after retries" not in str(error):
            raise
        return dict(record, status="identifier_error", error=str(error),
                    initial_plan=[], completed_tasks=[], trials=[])
    summary = result.summary
    record.update({key: summary[key] for key in ("status", "evaluations", "initial_plan",
                                                 "completed_tasks", "infeasible_tasks", "trials")})
    restored = result.frames
    if len(restored) == len(gt) and isclose(result.fps, gt_fps, abs_tol=1e-5):
        temporal = "native"
    elif sparse and len(restored) == len(frames) and isclose(result.fps, fps, abs_tol=1e-5):
        temporal = "linear_fallback"
    else:
        record.update(alignment="invalid_timeline", output_shape=list(restored[0].shape),
                      output_fps=result.fps, output_count=len(restored))
        return record
    space = "native" if restored[0].shape == gt[0].shape else "bicubic_to_gt"
    restored = spatially_align(restored, gt)
    if temporal == "linear_fallback":
        restored = align_input("vfi", restored, gt, retained)[0]
    record.update(alignment={"spatial": space, "temporal": temporal},
                  output_mse=score_frames(restored, gt))
    return record


def report(pairs, records):
    scopes = {"all": [row for row, _ in pairs], "composite": [], "clean": []}
    for row, _ in pairs:
        ops = row["operations"]
        scope = ops[0] if len(ops) == 1 else "composite" if ops else "clean"
        scopes.setdefault(scope, []).append(row)
        if len(ops) > 1:
            for operation in ops:
                scopes.setdefault(f"includes:{operation}", []).append(row)
    output = {}
    from baseline.orchestrator.loop import ThreeAgentLoop

    for scope, rows in scopes.items():
        paired = [row["id"] for row in rows if all(
            records[name][row["id"]]["output_mse"] is not None for name in records)]
        task = (ThreeAgentLoop._deg_to_subtask(scope.removeprefix("includes:"))
                if scope not in ("all", "composite", "clean") else None)
        output[scope] = {"expected": len(rows), "paired_scored": len(paired), "groups": {}}
        for name in records:
            available = [records[name][r["id"]] for r in rows]
            scored = [records[name][case] for case in paired]
            deltas = [psnr(r["output_mse"]) - psnr(r["input_mse"]) for r in scored]
            executed = [r for r in scored if task and task in r["completed_tasks"]]
            output[scope]["groups"][name] = {
                "input_psnr_db": fmean(psnr(r["input_mse"]) for r in scored) if scored else None,
                "output_psnr_db": fmean(psnr(r["output_mse"]) for r in scored) if scored else None,
                "gain_db": fmean(deltas) if deltas else None,
                "worsened": sum(delta < -0.01 for delta in deltas),
                "statuses": dict(Counter(r["status"] for r in available)),
                "not_scored": sum(r["output_mse"] is None for r in available),
                "alignments": dict(Counter(
                    "|".join(r["alignment"].values()) if isinstance(r.get("alignment"), dict)
                    else r.get("alignment", "no_output") for r in available)),
                "target_routed": sum(task in r["initial_plan"] for r in available) if task else None,
                "target_executed": sum(task in r["completed_tasks"] for r in available) if task else None,
                "target_failed": sum(task in r["initial_plan"] and task not in r["completed_tasks"]
                                     for r in available) if task else None,
                "mean_gain_when_target_executed_db": fmean(
                    psnr(r["output_mse"]) - psnr(r["input_mse"]) for r in executed) if executed else None,
                "tools": dict(Counter(t["tool"] for r in available for t in r["trials"]
                                      if t.get("status") == "executed")),
            }
        groups = output[scope]["groups"]
        if "four" in groups and "five" in groups:
            output[scope]["four_minus_five_db"] = (
                groups["four"]["output_psnr_db"] - groups["five"]["output_psnr_db"] if paired else None)
    return output


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="Defaults to the matching V4 same-geometry split")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--four-only", action="store_true")
    parser.add_argument("--four-checkpoint", type=Path, default=CHECKPOINTS["four"])
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--temporal", action="store_true", help="Use a temporal MoA-VD REDS test manifest")
    parser.add_argument("--moavd", action="store_true",
                        help="Use a whole-clip same-geometry manifest that carries its own GT "
                             "(including the V4 static split)")
    parser.add_argument("--limit", type=int, help="Number of degraded clips to sample")
    parser.add_argument("--seed", type=int, default=20261215)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    manifest = (args.manifest or (TEMPORAL_MANIFEST if args.temporal else MANIFEST)).resolve()
    v4 = manifest.parent == V4.resolve()
    if v4 and manifest.name.startswith("test_temporal"):
        args.temporal = True
    if v4 and not args.temporal:
        args.moavd = True
    if args.moavd and args.temporal:
        parser.error("--moavd and --temporal describe different manifests")
    pairs = (moavd_pairs(manifest) if args.moavd
             else temporal_pairs(manifest) if args.temporal
             else pair_rows(manifest))
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        pairs = select_cases(pairs, args.limit, args.seed, args.temporal or v4)
    checkpoints = {"four": args.four_checkpoint}
    if not args.four_only:
        checkpoints["five"] = CHECKPOINTS["five"]
    configs = {name: config_for(name, path) for name, path in checkpoints.items()}
    # `Identifier(cfg)` only validates the settings; the weights are loaded lazily
    # on the first prediction. Keep it that way: with an eager load this line
    # would put 15.5 GiB on the card before the protocol record is written, so a
    # refused reservation could not be reported as "no run happened".
    for name, config in configs.items():
        Identifier(config["agents"]["identifier"])
    protocol = {
        "manifest": fingerprint(manifest), "script": fingerprint(__file__),
        "pipeline": fingerprint(PIPELINE), "toolbox": fingerprint(ROOT / "configs/baseline_p0.yaml"),
        "checkpoints": {name: {
            "config": fingerprint(path), "adapter": fingerprint(
                Path(configs[name]["agents"]["identifier"]["lora_path"]) / "adapter_model.safetensors"),
        } for name, path in checkpoints.items()},
        "mode": "whole clip linear baseline; offline Router; low trigger; real tools; diagnostic Assessor stub",
        "geometry": "bicubic resize to GT; GIMM target 24 fps; linear fallback if still on retained frames",
        "psnr": "mean frame RGB PSNR, epsilon 1e-8, then mean across paired clips",
    }
    if args.temporal or args.limit is not None:
        protocol["selection"] = {
            "temporal": args.temporal, "seed": args.seed,
            "ids": [row["id"] for row, _ in pairs],
        }
    if args.preflight:
        print(f"Verified {len(pairs)} cases, {len({gt for _, gt in pairs})} references and {len(configs)} adapters")
        return

    # After the cheap preflight path returns: claim the memory this run will
    # need before any model is loaded, so a co-tenant's standby watcher cannot
    # take the card during the multi-minute load.
    from gpu_reserve import reserve_from_env
    reserve_from_env("compare_identifier_baselines")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(args.output, manifest, pairs, configs, protocol)


def run_locked(output, manifest, pairs, configs, protocol):
    stored = output / "protocol.json"
    if stored.is_file():
        if json.loads(stored.read_text()) != protocol:
            raise ValueError("Existing results belong to a different protocol")
    else:
        write_record(stored, protocol)
    records = {}
    for name, config in configs.items():
        folder = output / name
        folder.mkdir(exist_ok=True)
        records[name] = {}
        loop = build_loop(config)
        try:
            previous_gt = None
            for index, (row, gt_path) in enumerate(pairs, 1):
                path = folder / (row["id"] + ".json")
                if path.is_file():
                    record = json.loads(path.read_text())
                else:
                    if gt_path != previous_gt:
                        gt, fps = read_media(gt_path)
                        previous_gt = gt_path
                    record = evaluate(loop, row, manifest.parent / row["video"], gt, fps)
                    write_record(path, record)
                    print(f"{name} {index}/{len(pairs)} {row['id']} {record['status']}", flush=True)
                if record["id"] != row["id"]:
                    raise ValueError(f"Unexpected record in {path}")
                records[name][row["id"]] = record
        finally:
            loop.close()
            del loop
            import torch
            torch.cuda.empty_cache()
    write_record(output / "summary.json", report(pairs, records))


if __name__ == "__main__":
    main()
