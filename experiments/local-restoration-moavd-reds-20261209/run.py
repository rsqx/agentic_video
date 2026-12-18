"""Controlled A–J ablation on the frame-preserving MoA-VD-inspired REDS split."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
from pathlib import Path
from statistics import fmean
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/run"))
from run_local_restoration_ablation import (
    GROUPS, PAIRS, ProxyAssessor, ProxyDenoise, ProxyGain, ProxyIdentifier,
    _window_boundaries, cv2, fingerprint, load_config, load_manifest, np, read_pair,
    seam_score, validate_settings, yaml,
)
from baseline.experiments import experiment_config
from baseline.orchestrator.factory import build_loop

ADAPTIVE = ROOT / "configs/local_restoration_adaptive.yaml"
DATASET = ROOT / "data/benchmark/moavd-inspired-reds-v1"
PAIRS = (*PAIRS, ("E", "F"), ("F", "G"), ("G", "H"), ("H", "I"), ("I", "J"), ("A", "J"))
CONFIGS = {}
SCORES = ("psnr_db", "tool_calls", "initial_plans", "identifier_calls",
          "coordination_calls", "commits")


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def configs(budget):
    paths = {g: ROOT / "configs/ablations" / f"local_restoration_{name}.yaml"
             for g, name in GROUPS.items()}
    configs = {g: experiment_config(load_config(path), "linear") for g, path in paths.items()}
    shared = {k: v for k, v in configs["A"].items() if k != "orchestrator"}
    if any({k: v for k, v in c.items() if k != "orchestrator"} != shared for c in configs.values()):
        raise ValueError("A–E do not share the same agents and toolbox settings")
    adaptive = yaml.safe_load(ADAPTIVE.read_text())["orchestrator"]
    for name, base, patch in (
        ("F", "E", {"adaptive_segmentation": adaptive["adaptive_segmentation"]}),
        ("G", "F", {"coordination": configs["D"]["orchestrator"]["coordination"]}),
        ("H", "G", {"coordination": {**configs["D"]["orchestrator"]["coordination"],
                                     "motion_compensation": True,
                                     "min_alignment_fraction": adaptive["coordination"]["min_alignment_fraction"]}}),
        ("I", "H", {"coordination": adaptive["coordination"]}),
        ("J", "I", {"shot_detection": adaptive["shot_detection"]}),
    ):
        configs[name] = deepcopy(configs[base])
        configs[name]["orchestrator"].update(deepcopy(patch))
    for group, cfg in configs.items():
        cfg["agents"]["router"]["type"] = "offline"
        cfg["agents"]["identifier"].update(type="stub", sample_stride=1)
        cfg["agents"]["assessor"]["type"] = "stub"
        cfg["toolbox"] = {"adapter": "local", "image_tools": {}, "models": {}}
        if group != "A":
            cfg["orchestrator"]["max_tool_calls"] = budget
            validate_settings(cfg["orchestrator"])
    return configs, paths


def init(configs):
    cv2.setNumThreads(1)
    CONFIGS.update(configs)


def frame_mses(frames, gt, source=None, source_mse=None):
    result = []
    for i, (frame, ref) in enumerate(zip(frames, gt, strict=True)):
        if source is not None and frame is source[i]:
            result.append(source_mse[i])
        else:
            delta = np.subtract(frame, ref, dtype=np.float32)
            np.square(delta, out=delta)
            result.append(float(delta.mean(dtype=np.float64)))
    return result


def psnr(mse):
    return float(np.mean(-10 * np.log10(np.array(mse) / 255**2 + 1e-8)))


def seams(frames, gt, boundaries):
    results = []
    for idx, (start, stop) in boundaries:
        value = seam_score(frames, idx, start, stop)
        if value is not None:
            results.append(abs(value - seam_score(gt, idx, start, stop)))
    return fmean(results) if results else None


def score_case(row):
    frames, gt = read_pair(row["input"], row["gt"])
    fps = row["fps"]
    if len(frames) != row["frame_count"] or len(frames) != 100 or frames[0].shape != (720, 1280, 3):
        raise ValueError(f"{row['id']}: geometry differs from the test protocol")
    mse_input = frame_mses(frames, gt)
    scored = {}
    pair_seams = {}
    for group, cfg in CONFIGS.items():
        loop = build_loop(cfg, identifier=ProxyIdentifier(), assessor=ProxyAssessor(),
                          toolbox={"brightening": [ProxyGain()], "denoising": [ProxyDenoise()]})
        started = perf_counter()
        try:
            restored = loop.restore_frames(frames, fps)
        finally:
            loop.close()
        elapsed = perf_counter() - started
        if (len(restored.frames) != len(frames) or restored.fps != fps
                or restored.frames[0].shape != frames[0].shape):
            raise ValueError(f"{group}/{row['id']}: output geometry mismatch")
        s = restored.summary
        mse = frame_mses(restored.frames, gt, frames, mse_input)
        boundaries = _window_boundaries(s)
        if boundaries is None:
            boundaries = []
        # Store compact feature scores on every valid boundary. This permits matched
        # comparisons even when different groups tile the same video differently.
        shot_ranges = {(0, len(frames)), *(shot for _, shot in boundaries)}
        seam_scores = {}
        for start, stop in shot_ranges:
            for i in range(start + 2, stop - 1):
                seam_scores[(i, (start, stop))] = abs(
                    seam_score(restored.frames, i, start, stop) - seam_score(gt, i, start, stop))
        pair_seams[group] = (boundaries, seam_scores)
        calls = s.get("cost") or s["call_counts"]
        coords = s.get("coordination", [])
        scored[group] = {
            "psnr_db": psnr(mse), "frame_mse": mse,
            "exact_gt_frames": sum(x == 0 for x in mse),
            "tool_calls": s.get("tool_calls", sum("tool" in t.get("seconds", {}) for t in s["trials"])),
            "initial_plans": calls.get("router_schedule_calls", calls.get("router_schedule", 0)),
            "identifier_calls": calls.get("identifier_calls", calls.get("identifier", 0)),
            "coordination_calls": calls.get("coordination_tool_calls", 0),
            "commits": sum(x["status"] == "accepted" for x in coords),
            "status": s["status"], "budget_exhausted": s["budget_exhausted"],
            "no_tool_call": not any("tool" in t.get("seconds", {}) for t in s["trials"]),
            "applied_tasks": dict(Counter(t["task"] for t in s["trials"] if t["status"] in ("executed", "accepted"))),
            "detected_shot_boundaries": s.get("detected_shot_boundaries", []),
            "adaptive_boundaries": [x["frame"] for x in s.get("segmentation", {}).get("boundaries", [])],
            "restoration_seconds": elapsed,
        }
        del restored
    paired = {}
    for a, b in PAIRS:
        boundaries = [key for key in pair_seams[b][0] if key in pair_seams[b][1]]
        paired[f"{a}->{b}"] = (fmean(pair_seams[b][1][key] - pair_seams[a][1][key] for key in boundaries)
                               if boundaries else None)
    return {"id": row["id"], "source_id": row["source_id"], "operations": row["operations"],
            "input_psnr_db": psnr(mse_input), "groups": scored, "paired_seam_delta": paired}


def summarize(rows):
    scopes = {
        "all": rows,
        "double": [r for r in rows if len(r["operations"]) == 2],
        "triple": [r for r in rows if len(r["operations"]) == 3],
        "has_dark_or_noise": [r for r in rows if {"dark", "noise"}.intersection(r["operations"])],
        "other_degradations": [r for r in rows if not {"dark", "noise"}.intersection(r["operations"])],
    }
    result = {}
    for name, subset in scopes.items():
        by_group = {}
        for g in CONFIGS:
            samples = [r["groups"][g] for r in subset]
            by_group[g] = {
                "psnr_db": fmean(x["psnr_db"] for x in samples),
                **{metric: sum(x[metric] for x in samples) for metric in SCORES[1:]},
                "statuses": dict(Counter(x["status"] for x in samples)),
                "budget_exhausted": sum(x["budget_exhausted"] for x in samples),
                "no_tool_call": sum(x["no_tool_call"] for x in samples),
                "exact_gt_frames": sum(x["exact_gt_frames"] for x in samples),
                "adaptive_boundaries": sum(len(x["adaptive_boundaries"]) for x in samples),
                "detected_shot_boundaries": sum(len(x["detected_shot_boundaries"]) for x in samples),
            }
        pairs = {}
        for a, b in PAIRS:
            key = f"{a}->{b}"
            values = [r["paired_seam_delta"][key] for r in subset if r["paired_seam_delta"][key] is not None]
            change = [r["groups"][b]["psnr_db"] - r["groups"][a]["psnr_db"] for r in subset]
            pairs[key] = {
                "psnr_delta_db": fmean(change), "seam_delta": fmean(values) if values else None,
                "seam_pairs": len(values),
                "positive_psnr": sum(x > 1e-8 for x in change), "negative_psnr": sum(x < -1e-8 for x in change),
            }
        result[name] = {"samples": len(subset), "input_psnr_db": fmean(r["input_psnr_db"] for r in subset),
                        "groups": by_group, "pairs": pairs}
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=24)
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    manifest = DATASET / "test_same_geometry.jsonl"
    rows = load_manifest(manifest)
    if Counter(len(r["operations"]) for r in rows) != {2: 111, 3: 111} or any(
            r["split"] != "test" or not r["same_geometry"] or not r["gt"] for r in rows):
        raise ValueError("Expected the 222 paired same-geometry test cases")
    settings, originals = configs(args.budget)
    protocol = {
        "mode": "CPU proxy dark/noise, offline Router, linear",
        "manifest": fingerprint(manifest), "runner": fingerprint(__file__),
        "original_configs": {g: fingerprint(p) for g, p in originals.items()},
        "adaptive_settings": fingerprint(ADAPTIVE),
        "window_tool_budget": args.budget, "baseline_tool_budget": "natural cost",
        "metric": "RGB PSNR per frame (normalized MSE + 1e-8), mean per clip, equal clips",
        "seam": "Absolute seam score error against GT, matched on the second group's executed core boundaries",
        "storage": "in-memory lossless frame scoring with per-case JSON",
        "pairs": [f"{a}->{b}" for a, b in PAIRS],
        "orchestrators": {g: cfg["orchestrator"] for g, cfg in settings.items()},
    }
    output = args.output.resolve()
    if args.resume:
        if json.loads((output / "protocol.json").read_text()) != protocol:
            raise ValueError("Resume protocol differs")
    else:
        output.mkdir(parents=True)
        (output / "cases").mkdir()
        write(output / "protocol.json", protocol)
    paths = {r["id"]: output / "cases" / f"{r['id']}.json" for r in rows}
    todo = [r for r in rows if not paths[r["id"]].exists()]
    print(f"Scoring {len(todo)} pending of {len(rows)} cases in {len(settings)} groups", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=init, initargs=(settings,)) as pool:
            for index, future in enumerate(as_completed(pool.submit(score_case, row) for row in todo), 1):
                result = future.result()
                write(paths[result["id"]], result)
                if index % 10 == 0 or index == len(todo):
                    print(f"{len(rows) - len(todo) + index}/{len(rows)} cases scored", flush=True)
    init(settings)
    results = [json.loads(paths[r["id"]].read_text()) for r in rows]
    if any(r["id"] != row["id"] or set(r["groups"]) != set(CONFIGS) or
           any(len(g["frame_mse"]) != 100 for g in r["groups"].values())
           for r, row in zip(results, rows, strict=True)):
        raise ValueError("Saved results differ from the expected case/group/frame matrix")
    report = summarize(results)
    write(output / "summary.json", report)
    print(json.dumps(report["all"], indent=2), flush=True)


if __name__ == "__main__":
    main()
