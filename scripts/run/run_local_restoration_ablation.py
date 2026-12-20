"""Build a time-varying dataset and run paired local restoration comparisons."""
import argparse
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from baseline.config import load_config
from baseline.experiments import load_manifest, run_experiments
from baseline.media import read_media, write_frames
from baseline.orchestrator.factory import build_loop
from baseline.orchestrator.local_restoration.seams import seam_score
from baseline.orchestrator.local_restoration.windows import plan_shots, plan_windows, validate_settings
from baseline.reproduction import fingerprint
from baseline.video_io import validate_frames

GROUPS = dict(A="a_baseline", B="b_window_global", C="c_window_local",
              D="d_window_coordinated", E="e_window_state_change")
# Which pairs are the experiment. D->E is not one of them: D is coordinated and E
# is not, so their difference would confound coordination with the plan rule.
PAIRS = (("A", "B"), ("B", "C"), ("C", "D"), ("C", "E"))
SOURCE_IDS = {
    "val": ("blue_sky_1080p25",),
    "test": ("aspen_1080p", "rush_field_cuts_1080p"),
}
FRAMES = 24
SIZE = (160, 96)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def prepare(source_root, output, seed):
    samples = {}
    for line in (source_root / "manifest.jsonl").read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if not row["operations"] and row["source_id"] in SOURCE_IDS.get(row["split"], ()):
                samples[row["source_id"]] = row
    if set(samples) != {source for sources in SOURCE_IDS.values() for source in sources}:
        raise ValueError("Missing expected validation or test source from the pilot manifest")

    clips = {}
    for name, row in samples.items():
        directory = Path(row["gt"])
        paths = sorted(directory.glob("*.png"))[:FRAMES]
        frames = [cv2.resize(cv2.imread(str(path)), SIZE, interpolation=cv2.INTER_AREA)
                  for path in paths]
        validate_frames(frames, expected_count=FRAMES)
        clips[name] = (frames, row["fps"])

    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    rows = []

    def case(case_id, scenario, split, sources, clean, gt, fps, profile, cuts=()):
        degraded = []
        for frame, (gain, sigma) in zip(clean, profile, strict=True):
            values = frame.astype(np.float32) * gain
            if sigma:
                values += rng.normal(0, sigma, frame.shape).astype(np.float32)
            degraded.append(np.clip(np.rint(values), 0, 255).astype(np.uint8))
        input_path = Path("inputs") / case_id
        write_frames(output / input_path, degraded, fps)
        rows.append(dict(id=case_id, scenario=scenario, split=split, sources=list(sources),
                         input=str(input_path), gt=str(gt), frame_count=len(clean),
                         shot_boundaries=list(cuts), fps=fps, exposure_noise_profile=profile))

    profiles = {
        "dark_varying": [(0.46, 0)] * 6 + [(0.68, 0)] * 9 + [(1.0, 0)] * 9,
        "noise_varying": [(1.0, 0)] * 5 + [(1.0, 22)] * 11 + [(1.0, 10)] * 8,
        "dark_constant": [(0.60, 0)] * FRAMES,
        "noise_constant": [(1.0, 17)] * FRAMES,
        "clean": [(1.0, 0)] * FRAMES,
    }
    for split, names in SOURCE_IDS.items():
        for name in names:
            clean, fps = clips[name]
            gt = Path("gt") / name
            write_frames(output / gt, clean, fps)
            for scenario, profile in profiles.items():
                case(f"{name}__{scenario}", scenario, split, (name,), clean, gt, fps, profile)

    left, right = SOURCE_IDS["test"]
    first, fps = clips[left]
    second, other_fps = clips[right]
    if not math.isclose(fps, other_fps, rel_tol=0, abs_tol=1e-9):
        raise ValueError("The two sources for the shot-cut control must have identical FPS")
    cut = 11
    clean = first[:cut] + second[:FRAMES-cut]
    gt = Path("gt") / "shot_cut"
    write_frames(output / gt, clean, fps)
    case("test__shot_cut", "shot_cut", "test", (left, right), clean, gt, fps,
         [(0.55, 0)] * cut + [(1.0, 15)] * (FRAMES-cut), [cut])
    manifest = output / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_json(output / "protocol.json", {
        "dataset": "local-restoration-small-v1", "source_splits": SOURCE_IDS,
        "source_manifest": fingerprint(source_root / "manifest.jsonl"),
        "width_height": SIZE, "frames": FRAMES, "seed": seed,
        "fps_policy": "Source FPS retained; the shot control joins equal-FPS excerpts.",
        "description": "Exposure scaling and seeded Gaussian noise on resized natural footage.",
        "manifest": fingerprint(manifest), "builder": fingerprint(__file__),
    })
    print(manifest, dict(Counter(row["split"] for row in rows)))


def _luminance_and_noise(frames):
    gray = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames]
    level = [float(np.mean(frame)) for frame in gray]
    noise = [float(np.median(np.abs(frame.astype(np.float32) - cv2.medianBlur(frame, 3))))
             for frame in gray]
    return np.asarray(level), np.asarray(noise)


class ProxyIdentifier:
    def evaluate(self, frames, sample_stride=1, *, fps=None):
        level, noise = _luminance_and_noise(frames[::sample_stride])
        return [[("dark", "medium" if luma < 85 else "very low"),
                 ("noise", "medium" if residual >= 6 else "very low")]
                for luma, residual in zip(level, noise)]


class ProxyAssessor:
    def assess(self, frames, *, focus=""):
        level, noise = _luminance_and_noise(frames)
        quality = float(np.clip(100 - np.mean(np.abs(level - 112)) / 2 - np.mean(noise), 0, 100))
        return {"raw_score": quality, "quality_0_100": quality, "severity": "very low"}

    def evaluate(self, frames, *, sample_stride=1, focus=""):
        self.last_assessment = self.assess(frames[::sample_stride], focus=focus)
        return self.last_assessment["severity"]

    def close(self):
        pass


class ProxyGain:
    tool_name = "proxy_clip_gain"

    def run(self, frames):
        level, _ = _luminance_and_noise(frames)
        gain = float(np.clip(112 / max(1, np.median(level)), 1, 2.4))
        return [np.clip(np.rint(frame.astype(np.float32) * gain), 0, 255).astype(np.uint8)
                for frame in frames]


class ProxyDenoise:
    tool_name = "proxy_bilateral"

    def run(self, frames):
        return [cv2.bilateralFilter(frame, 5, 34, 2) for frame in frames]


def proxy_worker(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shot-boundaries", nargs="*", type=int)
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    cfg = load_config(args.config)
    loop = build_loop(cfg, identifier=ProxyIdentifier(), assessor=ProxyAssessor(),
                      toolbox={"brightening": [ProxyGain()], "denoising": [ProxyDenoise()]})
    try:
        options = {"shot_boundaries": args.shot_boundaries} if args.shot_boundaries is not None else {}
        loop.run(args.input, args.output, **options)
        return 0 if loop.last_summary["status"] == "complete" else 2
    finally:
        loop.close()


def read_pair(path, reference):
    frames, fps = read_media(path)
    gt, gt_fps = read_media(reference)
    if len(frames) != len(gt) or frames[0].shape != gt[0].shape or not math.isclose(
            fps, gt_fps, rel_tol=0, abs_tol=1e-9):
        raise ValueError("Input/output and GT must share frame count, resolution and FPS")
    return frames, gt


def frame_mse(frames, gt):
    return [float(np.mean((image.astype(np.float32) - ref) ** 2))
            for image, ref in zip(frames, gt, strict=True)]


def psnr(mse):
    return 10 * math.log10(255 ** 2 / mse) if mse > 0 else None


def score(path, gt_path, **kwargs):
    frames, gt = read_pair(path, gt_path)
    mse = float(np.mean(frame_mse(frames, gt)))
    return {"metrics": {"psnr": psnr(mse)}, "mse": mse, "psnr_infinite": mse == 0,
            "reference": "present", "aggregation": "pooled_pixel_mse_per_clip"}


def _window_boundaries(summary):
    if "windows" not in summary or "shots" not in summary:
        return None
    shots = {shot["index"]: (shot["start"], shot["end"]) for shot in summary["shots"]}
    windows = summary["windows"]
    return [(right["core_start"], shots[right["shot"]])
            for left, right in zip(windows, windows[1:])
            if left["shot"] == right["shot"] and left["core_end"] == right["core_start"]]


def region_metrics(path, row, window_length, *, boundaries=None):
    frames, gt = read_pair(path, row["gt"])
    if boundaries is None:
        shots = plan_shots(len(frames), row.get("shot_boundaries"))
        windows = plan_windows(len(frames), window_frames=window_length,
                               shot_boundaries=row.get("shot_boundaries"))
        boundaries = [(right.core_start, shots[right.shot])
                      for left, right in zip(windows, windows[1:]) if left.shot == right.shot]
    band = {frame for boundary, (start, end) in boundaries
            for frame in range(max(start, boundary - 2), min(end, boundary + 2))}
    errors = frame_mse(frames, gt)
    boundary_mse = float(np.mean([errors[i] for i in sorted(band)])) if band else None
    interior = [error for i, error in enumerate(errors) if i not in band]
    seam_errors = []
    for boundary, (start, end) in boundaries:
        actual = seam_score(frames, boundary, start, end)
        target = seam_score(gt, boundary, start, end)
        if actual is not None and target is not None:
            seam_errors.append(abs(actual - target))
    return {"mse": float(np.mean(errors)), "boundary_mse": boundary_mse,
            "interior_mse": float(np.mean(interior)) if interior else None,
            "seam_error": float(np.mean(seam_errors)) if seam_errors else None,
            "boundary_frames": len(band), "scored_seams": len(seam_errors),
            "seam_boundaries": boundaries}


def summarize(rows, records, window_length, *, comparison_pairs=PAIRS):
    inputs, outputs = {}, {}
    rows_by_id = {row["id"]: row for row in rows}
    results = {}
    for group, group_records in records.items():
        items = {}
        for row, record in zip(rows, group_records, strict=True):
            assert row["id"] == record["id"]
            item = {"scenario": row["scenario"], "status": record["status"],
                    "seconds": record["pipeline_seconds"],
                    "shot_boundaries": row.get("shot_boundaries", []),
                    "coordination_commits": record.get("coordination_commits", 0),
                    "coordination_tool_calls": record.get("coordination_tool_calls", 0)}
            boundaries = None
            if record.get("output_metrics"):
                summary = json.loads(Path(record["summary"]).read_text())
                boundaries = _window_boundaries(summary)
                outputs[group, row["id"]] = summary["lossless_output"]
                item["output"] = region_metrics(summary["lossless_output"], row, window_length,
                                                boundaries=boundaries)
                item["seam_boundary_source"] = "executed_windows" if boundaries is not None else "fixed_grid"
                item["shot_boundary_source"] = summary.get("shot_boundary_source")
                if "shots" in summary:
                    item["shot_boundaries"] = [shot["start"] for shot in summary["shots"][1:]]
                count = record.get("tool_calls")
                if count is None:
                    count = sum("tool" in trial.get("seconds", {}) for trial in summary["trials"])
                item["tool_calls"] = count
                item["first_pass_tool_calls"] = record.get("first_pass_tool_calls", count)
                calls = dict(summary.get("cost") or summary.get("call_counts") or {})
                item["router_cost"] = calls.get("router_cost")
                for name in ("identifier", "assessor", "router", "router_schedule", "router_reschedule"):
                    calls.setdefault(f"{name}_calls", calls.get(name, 0))
                item["agent_calls"] = calls
                stages = summary.get("timing", {}).get("stages", {})
                item["stage_seconds"] = {name: stages.get(name, 0.0)
                                         for name in ("shot_detection", "segmentation", "coordination")}
            else:
                item["error"] = record.get("metrics_error") or record.get("error")
            input_key = (row["id"], tuple(boundaries) if boundaries is not None else None)
            if input_key not in inputs:
                inputs[input_key] = region_metrics(row["input"], row, window_length,
                                                   boundaries=boundaries)
            item["input"] = inputs[input_key]
            items[row["id"]] = item
        results[group] = items

    comparisons = {}
    for previous, following in comparison_pairs:
        pairs = []
        for case, candidate in results[following].items():
            control = results[previous][case]
            if "output" not in candidate or "output" not in control:
                continue
            boundaries = candidate["output"]["seam_boundaries"]
            if control["output"]["seam_boundaries"] != boundaries:
                # Compare both outputs at identical frame positions.
                control = {**control, "output": region_metrics(
                    outputs[previous, case], rows_by_id[case], window_length, boundaries=boundaries)}
            pairs.append((candidate["scenario"], control, candidate))
        by_scope = {}
        for scenario in ["all", *sorted({row["scenario"] for row in rows})]:
            subset = [(a, b) for name, a, b in pairs if scenario in ("all", name)]
            effects = {"pairs": len(subset)}
            for key in ("mse", "boundary_mse", "interior_mse", "seam_error"):
                deltas = [b["output"][key] - a["output"][key] for a, b in subset
                          if a["output"][key] is not None and b["output"][key] is not None]
                effects[key] = {"mean_delta": float(np.mean(deltas)) if deltas else None,
                                "pairs": len(deltas)}
            db = [psnr(b["output"]["mse"]) - psnr(a["output"]["mse"])
                  for a, b in subset if a["output"]["mse"] > 0 and b["output"]["mse"] > 0]
            effects["psnr_db"] = {"mean_delta": float(np.mean(db)) if db else None, "pairs": len(db)}
            for key in ("tool_calls", "first_pass_tool_calls", "coordination_tool_calls", "seconds"):
                effects[key] = float(np.mean([b[key] - a[key] for a, b in subset])) if subset else None
            # C->E is a claim about how often the Router is asked, so the
            # schedule/reschedule split is reported next to the quality deltas.
            calls_delta = {}
            for key in ("identifier_calls", "assessor_calls", "router_calls",
                        "router_schedule_calls", "router_reschedule_calls",
                        "segmentation_identifier_calls", "coordination_identifier_calls",
                        "coordination_assessor_calls", "coordination_router_reschedule_calls"):
                values = [(b.get("agent_calls") or {}).get(key, 0)
                          - (a.get("agent_calls") or {}).get(key, 0) for a, b in subset]
                calls_delta[key] = float(np.mean(values)) if values else None
            effects["agent_calls_delta"] = calls_delta
            by_scope[scenario] = effects
        comparisons[f"{previous}_to_{following}"] = by_scope
    return {"cases": results, "paired_comparisons": comparisons}


def run(args):
    rows = [row for row in load_manifest(args.manifest) if row.get("split") == args.split]
    if not rows or any(row["gt"] is None for row in rows):
        raise ValueError("Selected split needs paired input and GT for every sample")
    for row in rows:
        frames, _ = read_pair(row["input"], row["gt"])
        plan_shots(len(frames), row.get("shot_boundaries"))
        if row["frame_count"] != len(frames):
            raise ValueError(f"{row['id']}: manifest frame_count differs from decoded input")
    paths = {group: args.config_dir / f"local_restoration_{name}.yaml"
             for group, name in GROUPS.items()}
    configs = {group: load_config(path, assessor_path=args.assessor_config,
                                  identifier_path=args.identifier_config)
               for group, path in paths.items()}
    common = {k: v for k, v in configs["A"].items() if k != "orchestrator"}
    if any({k: v for k, v in cfg.items() if k != "orchestrator"} != common for cfg in configs.values()):
        raise ValueError("A/B/C/D/E must share all settings outside orchestrator")
    settings = {group: cfg["orchestrator"] for group, cfg in configs.items()}
    window = settings["C"]["window_frames"]
    if (settings["A"] != {"type": "baseline"}
            or settings["B"] != {**settings["C"], "planning_scope": "global"}
            or settings["D"] != {**settings["C"], "coordination": settings["D"]["coordination"]}
            or settings["C"]["planning_scope"] != "local"
            or settings["C"]["coordination"]["enabled"]
            or not settings["D"]["coordination"]["enabled"]):
        raise ValueError("Invalid A/B/C/D/E orchestrator ladder")
    base_e = {key: value for key, value in settings["E"].items() if key != "state_change"}
    if base_e != {**settings["C"], "planning_scope": "state_change"}:
        raise ValueError("E must differ from C only in planning_scope and the "
                         "state_change block")
    rule = settings["E"].get("state_change")
    if not isinstance(rule, dict) or rule.get("severity_direction") not in ("up", "both"):
        raise ValueError("E needs an explicit state_change rule")
    # Reject a threshold the resolved vocabulary cannot reach: a four-level
    # identifier with trigger=medium spans one level, so delta=2 would only
    # ever replan on task-set changes while being reported as a severity test.
    from baseline.agents.identifier import resolve_levels
    from baseline.orchestrator.local_restoration.windows import severity_reachability
    protocol_reach = {}
    for group in ("E", "F"):
        if group not in configs:
            continue
        levels = resolve_levels(configs[group]["agents"]["identifier"])
        trigger = configs[group]["agents"]["router"].get("trigger_level") \
            or levels[min(2, len(levels) - 1)]
        reach = severity_reachability(
            levels, trigger_level=trigger,
            severity_delta=settings[group]["state_change"]["severity_delta"],
            severity_direction=settings[group]["state_change"]["severity_direction"])
        if not reach["reachable"]:
            raise ValueError(
                f"{group}: severity_delta {reach['severity_delta']} is unreachable with "
                f"trigger {trigger!r} over {levels} (max change {reach['max_change']}); "
                "use delta 1 or a lower trigger")
        protocol_reach[group] = reach
    comparison_pairs = PAIRS
    if args.adaptive_settings is not None:
        if (settings["E"].get("adaptive_segmentation") or {}).get("enabled"):
            raise ValueError("Group E must use fixed windows when --adaptive-settings is supplied")
        block = yaml.safe_load(args.adaptive_settings.read_text())
        if isinstance(block, dict) and isinstance(block.get("orchestrator"), dict):
            block = block["orchestrator"].get("adaptive_segmentation")
        if not isinstance(block, dict):
            raise ValueError("--adaptive-settings needs an adaptive_segmentation mapping")
        configs["F"] = deepcopy(configs["E"])
        settings["F"] = configs["F"]["orchestrator"]
        settings["F"]["adaptive_segmentation"] = {"enabled": True, **block}
        if not validate_settings(settings["F"])["adaptive_segmentation"]["enabled"]:
            raise ValueError("F requires adaptive_segmentation.enabled")
        comparison_pairs = (*PAIRS, ("E", "F"))
    for group, cfg in configs.items():
        cfg["agents"]["router"]["type"] = "offline"
        if args.mode == "cpu_proxy":
            cfg["agents"]["identifier"].update(type="stub", sample_stride=1)
            cfg["agents"]["assessor"].update(type="stub")
            cfg["toolbox"] = {"adapter": "local", "image_tools": {}, "models": {}}
        else:
            active = cfg["toolbox"]["image_tools"]
            if args.tools:
                unknown = set(args.tools) - set(cfg["toolbox"]["models"]) - {"constant_shift"}
                if unknown:
                    raise ValueError(f"Unknown configured tools: {sorted(unknown)}")
                cfg["toolbox"]["image_tools"] = {task: [tool for tool in names if tool in args.tools]
                                                  for task, names in active.items()}
        if group != "A":
            settings[group]["max_tool_calls"] = args.max_tool_calls
    protocol = {"mode": args.mode, "split": args.split, "variant": args.variant,
                "A_budget": "natural_cost", "BCD_max_tool_calls": args.max_tool_calls,
                "local_max_tool_calls": args.max_tool_calls,
                "manifest": fingerprint(args.manifest), "configs": {k: fingerprint(p) for k, p in paths.items()},
                "severity_reachability": protocol_reach,
                "model_quality_validated": False, "metric": "pooled pixel MSE / PSNR",
                "boundary_band": "Two frames on each side of each executed same-shot boundary. "
                                 "For paired deltas both outputs use the candidate's coordinates.",
                "limit": "CPU proxy uses pixel statistics and classical tools." if args.mode == "cpu_proxy"
                else "Small synthetic benchmark, offline router.",
                "source_files": [fingerprint(p) for p in (Path(__file__), ROOT / "src/baseline/experiments.py",
                                 ROOT / "src/baseline/orchestrator/local_restoration/orchestrator.py")]}
    if args.adaptive_settings is not None:
        protocol["adaptive_settings"] = fingerprint(args.adaptive_settings)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", protocol)
    entry = ROOT / "scripts/run/local_restoration_proxy_worker.py" if args.mode == "cpu_proxy" else None
    records = {group: run_experiments(cfg, rows, args.output / group, variants=(args.variant,),
                                     timeout=args.timeout, metric_runner=score, protocol=protocol,
                                     entrypoint=entry)
               for group, cfg in configs.items()}
    report = summarize(rows, records, window, comparison_pairs=comparison_pairs)
    write_json(args.output / "comparison.json", report)
    print(args.output / "comparison.json")
    return 0 if all(item.get("output_metrics") for group in records.values() for item in group) else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("--source-root", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--seed", type=int, default=20261128)
    evaluate = commands.add_parser("run")
    evaluate.add_argument("--manifest", type=Path, default=ROOT / "data/benchmark/identifier-reds-v4/test_temporal_same_geometry.jsonl")
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--config-dir", type=Path, default=ROOT / "configs/ablations")
    evaluate.add_argument("--adaptive-settings", type=Path,
                          help="Adaptive segmentation options or orchestrator YAML for group F")
    evaluate.add_argument("--split", choices=SOURCE_IDS, default="test")
    evaluate.add_argument("--mode", choices=("cpu_proxy", "models"), default="cpu_proxy")
    evaluate.add_argument("--variant", choices=("linear", "reflection"), default="linear")
    evaluate.add_argument("--max-tool-calls", type=int, default=12)
    evaluate.add_argument("--identifier-config", type=Path)
    evaluate.add_argument("--assessor-config", type=Path)
    evaluate.add_argument("--tools", nargs="+")
    evaluate.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.action == "prepare":
        prepare(args.source_root.resolve(), args.output.resolve(), args.seed)
        return 0
    if args.max_tool_calls < 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("The tool count must be non-negative and the timeout positive")
    if args.mode == "cpu_proxy" and (args.tools or args.identifier_config or args.assessor_config):
        parser.error("Model and tool overrides require --mode models")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
