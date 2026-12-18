"""A–J offline ablation on the same-geometry temporal REDS benchmark."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
from statistics import fmean
import sys


ROOT = Path(__file__).resolve().parents[2]
PREVIOUS = ROOT / "experiments/local-restoration-moavd-reds-20261209/run.py"
sys.path.insert(0, str(PREVIOUS.parent))
from run import (
    PAIRS, ProxyAssessor, ProxyDenoise, ProxyGain, ProxyIdentifier, build_loop, configs,
    cv2, fingerprint, frame_mses, load_manifest, np, psnr, seam_score, write,
)
from baseline.media import read_media


DATASET = ROOT / "data/benchmark/moavd-inspired-reds-temporal-v1"
SETTINGS = {}
OFFSETS = (-2, -1, 0, 1, 2)
COSTS = ("tool_calls", "initial_plans", "identifier_calls", "segmentation_identifier_calls",
         "coordination_calls", "commits", "budget_exhausted")


def init(settings):
    cv2.setNumThreads(1)
    SETTINGS.update(settings)


def read_aligned(path):
    frames, fps = read_media(path)
    if len(frames) != 100 or fps != 24.0 or frames[0].shape != (720, 1280, 3):
        raise ValueError(f"{path}: expected 100 native 720p/24fps frames")
    return frames, fps


def restore(row, frames, gt, fps, input_mse, reference_seams, group):
    loop = build_loop(SETTINGS[group], identifier=ProxyIdentifier(), assessor=ProxyAssessor(),
                      toolbox={"brightening": [ProxyGain()], "denoising": [ProxyDenoise()]})
    try:
        result = loop.restore_frames(frames, fps)
    finally:
        loop.close()
    if len(result.frames) != len(gt) or result.fps != fps or result.frames[0].shape != gt[0].shape:
        raise ValueError(f"{row['id']}/{group}: output geometry changed")
    summary = result.summary
    calls = summary.get("cost") or summary["call_counts"]
    tool_calls = summary.get("tool_calls")
    if tool_calls is None:
        tool_calls = sum("tool" in trial.get("seconds", {}) for trial in summary["trials"])
    coordination = summary.get("coordination", ())
    true_cut_seams = {cut: abs(seam_score(result.frames, cut, 0, len(frames)) - value)
                      for cut, value in reference_seams.items()}
    return {
        "frame_mse": frame_mses(result.frames, gt, frames, input_mse),
        "status": summary["status"], "budget_exhausted": summary["budget_exhausted"],
        "tool_calls": tool_calls,
        "identifier_calls": calls.get("identifier_calls", calls.get("identifier", 0)),
        "initial_plans": calls.get("router_schedule_calls", calls.get("router_schedule", 0)),
        "segmentation_identifier_calls": calls.get("segmentation_identifier_calls", 0),
        "coordination_calls": calls.get("coordination_tool_calls", 0),
        "commits": sum(c["status"] == "accepted" for c in coordination),
        "adaptive_boundaries": [b["frame"] for b in summary.get("segmentation", {}).get("boundaries", ())],
        "detected_shot_boundaries": summary.get("detected_shot_boundaries", []),
        "true_cut_seam_error": fmean(true_cut_seams.values()) if true_cut_seams else None,
    }


def score_source(rows, output):
    gt, gt_fps = read_aligned(rows[0]["gt"])
    for row in rows:
        if row["gt"] != rows[0]["gt"]:
            raise ValueError(f"{row['id']}: source points to different GT")
        frames, fps = read_aligned(row["input"])
        if fps != gt_fps or fps != row["fps"]:
            raise ValueError(f"{row['id']}: input and GT FPS differ")
        input_mse = frame_mses(frames, gt)
        cuts = row["expected_degradation_boundaries"]
        reference_seams = {cut: seam_score(gt, cut, 0, len(gt)) for cut in cuts}
        if any(v is None for v in reference_seams.values()):
            raise ValueError(f"{row['id']}: labelled cut has insufficient context")
        groups = {group: restore(row, frames, gt, fps, input_mse, reference_seams, group)
                  for group in SETTINGS}
        write(output / "cases" / f"{row['id']}.json", {
            "id": row["id"], "source_id": row["source_id"], "operations": row["operations"],
            "events": row["degradation_events"], "input_frame_mse": input_mse, "groups": groups,
        })
    return len(rows)


def verify_case(case, row, groups):
    if (case["id"] != row["id"] or case["source_id"] != row["source_id"]
            or case["events"] != row["degradation_events"] or set(case["groups"]) != set(groups)):
        raise ValueError(f"{row['id']}: case metadata differs from the test protocol")
    vectors = [case["input_frame_mse"], *(g["frame_mse"] for g in case["groups"].values())]
    if any(len(s) != 100 or any(not math.isfinite(x) or x < 0 for x in s) for s in vectors):
        raise ValueError(f"{row['id']}: incomplete or invalid frame scores")


def summarize(rows, groups):
    scores, boundary_scores = {g: [] for g in groups}, {g: [] for g in groups}
    for row in rows:
        indices = sorted({event["frame"] + d for event in row["events"] for d in OFFSETS})
        for g in groups:
            mse = np.array(row["groups"][g]["frame_mse"])
            scores[g].append(psnr(mse))
            if indices:
                boundary_scores[g].append(psnr(mse[indices]))
    output = {"clips": len(rows), "input_psnr_db": fmean(psnr(r["input_frame_mse"]) for r in rows),
              "true_cut_count": sum(len(r["events"]) for r in rows), "groups": {}, "pairs": {}}
    for g in groups:
        runs = [r["groups"][g] for r in rows]
        seam = [r["true_cut_seam_error"] for r in runs if r["true_cut_seam_error"] is not None]
        output["groups"][g] = {
            "psnr_db": fmean(scores[g]),
            "true_cut_band_psnr_db": fmean(boundary_scores[g]) if boundary_scores[g] else None,
            "true_cut_seam_error": fmean(seam) if seam else None,
            **{key: sum(r[key] for r in runs) for key in COSTS},
            "statuses": dict(Counter(r["status"] for r in runs)),
            "adaptive_boundaries": sum(len(r["adaptive_boundaries"]) for r in runs),
            "detected_shot_boundaries": sum(len(r["detected_shot_boundaries"]) for r in runs),
            "clips_with_adaptive_boundaries": sum(bool(r["adaptive_boundaries"]) for r in runs),
        }
    for a, b in PAIRS:
        delta = [y - x for x, y in zip(scores[a], scores[b], strict=True)]
        near = [y - x for x, y in zip(boundary_scores[a], boundary_scores[b], strict=True)]
        x, y = output["groups"][a], output["groups"][b]
        output["pairs"][f"{a}->{b}"] = {
            "psnr_delta_db": fmean(delta), "true_cut_band_delta_db": fmean(near) if near else None,
            "true_cut_seam_error_delta": y["true_cut_seam_error"] - x["true_cut_seam_error"] if near else None,
            "positive_psnr": sum(d > 1e-8 for d in delta),
            "negative_psnr": sum(d < -1e-8 for d in delta),
            "unchanged_psnr": sum(abs(d) <= 1e-8 for d in delta),
            **{f"{key}_delta": y[key] - x[key] for key in COSTS},
        }
    return output


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=40)
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or args.budget < 1:
        parser.error("--jobs and --budget must be positive")
    test_path = DATASET / "test_same_geometry.jsonl"
    control_path = DATASET / "test_constant_controls.jsonl"
    test = load_manifest(test_path)
    controls = [r for r in load_manifest(control_path) if r["same_geometry"]]
    rows = test + controls
    if (Counter(len(r["operations"]) for r in test) != {2: 111, 3: 111}
            or any(not r["degradation_events"] for r in test)
            or len(controls) != 15 or any(r["degradation_events"] for r in controls)
            or len({r["id"] for r in rows}) != len(rows)
            or any(r["split"] != "test" or not r["same_geometry"] for r in rows)):
        raise ValueError("Unexpected REDS same-geometry test matrix")
    settings, originals = configs(args.budget)
    if list(settings) != list("ABCDEFGHIJ"):
        raise ValueError("Missing A–J group")
    protocol = {
        "test": fingerprint(test_path), "controls": fingerprint(control_path),
        "runner": fingerprint(__file__), "config_runner": fingerprint(PREVIOUS),
        "proxy_runner": fingerprint(ROOT / "scripts/run/run_local_restoration_ablation.py"),
        "original_configs": {g: fingerprint(p) for g, p in originals.items()},
        "adaptive_settings": fingerprint(ROOT / "configs/local_restoration_adaptive.yaml"),
        "implementation": {name: fingerprint(ROOT / "src/baseline/orchestrator" / name) for name in (
            "loop.py", "local_restoration/orchestrator.py", "local_restoration/segmentation.py",
            "local_restoration/windows.py", "local_restoration/seams.py")},
        "groups": {g: s["orchestrator"] for g, s in settings.items()},
        "mode": "offline Router, CPU dark/noise proxy, linear; B–J equal clip budget, A natural cost",
        "tool_budget": args.budget,
        "psnr": "RGB; per-frame normalized MSE + 1e-8, mean within clip then equal clips",
        "boundary": "same annotated cut ±2 frames across all groups, cut is first new frame",
        "seam_error": "absolute seam probe discrepancy from GT at the same annotated cuts",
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
    pending = defaultdict(list)
    for row in rows:
        if not paths[row["id"]].exists():
            pending[row["source_id"]].append(row)
    done = len(rows) - sum(map(len, pending.values()))
    print(f"{done}/{len(rows)} cases already scored; {len(pending)} sources pending in A–J", flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=init, initargs=(settings,)) as pool:
            futures = [pool.submit(score_source, source_rows, output) for source_rows in pending.values()]
            for future in as_completed(futures):
                count = future.result()
                if (done + count) // 10 > done // 10 or done + count == len(rows):
                    print(f"{done + count}/{len(rows)} cases scored", flush=True)
                done += count
    results = [json.loads(paths[r["id"]].read_text()) for r in rows]
    for case, row in zip(results, rows, strict=True):
        verify_case(case, row, settings)
    test_results = [r for r in results if r["events"]]
    scopes = {
        "test": test_results,
        "double": [r for r in test_results if len(r["operations"]) == 2],
        "triple": [r for r in test_results if len(r["operations"]) == 3],
        "dark_or_noise_changes": [r for r in test_results if any(
            {"dark", "noise"}.intersection(e["added"] + e["removed"]) for e in r["events"])],
        "constant_controls": [r for r in results if not r["events"]],
    }
    write(output / "summary.json", {name: summarize(subset, settings) for name, subset in scopes.items()})
    print(f"A–J: {len(rows)} complete case records; {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
