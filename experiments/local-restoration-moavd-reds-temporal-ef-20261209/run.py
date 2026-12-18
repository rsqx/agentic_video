"""Offline E/F restoration and degradation-boundary scoring on temporal REDS."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import fmean
import sys


ROOT = Path(__file__).resolve().parents[2]
PARENT_RUN = ROOT / "experiments/local-restoration-moavd-reds-20261209"
sys.path.insert(0, str(PARENT_RUN))
from run import (
    ProxyAssessor, ProxyDenoise, ProxyGain, ProxyIdentifier, build_loop, configs, cv2,
    fingerprint, frame_mses, load_manifest, np, psnr, write,
)
from baseline.media import read_media


DATASET = ROOT / "data/benchmark/moavd-inspired-reds-temporal-v1"
PROXY_TASKS = {"dark", "noise"}
GROUPS = ("E", "F")
OFFSETS = (-2, -1, 0, 1, 2)
SETTINGS = {}


def initialize(settings):
    cv2.setNumThreads(1)
    SETTINGS.update(settings)


def restore_case(frames, gt, fps, input_mse, group):
    loop = make_loop(group)
    try:
        restored = loop.restore_frames(frames, fps)
    finally:
        loop.close()
    if (len(restored.frames) != len(frames) or restored.fps != fps
            or restored.frames[0].shape != frames[0].shape):
        raise ValueError(f"{group} changed the output geometry")
    result = restored.summary
    segmentation = result.get("segmentation") or {}
    costs = result["cost"]
    return {
        "frame_mse": frame_mses(restored.frames, gt, frames, input_mse),
        "status": result["status"], "budget_exhausted": result["budget_exhausted"],
        "identifier_calls": costs["identifier_calls"], "router_schedule_calls": costs["router_schedule_calls"],
        "tool_calls": result["tool_calls"],
        "adaptive_boundaries": segmentation.get("boundaries", []),
        "segmentation_identifier_calls": observation_calls(segmentation),
    }


def make_loop(group):
    return build_loop(SETTINGS[group], identifier=ProxyIdentifier(), assessor=ProxyAssessor(),
                      toolbox={"brightening": [ProxyGain()], "denoising": [ProxyDenoise()]})


def observation_calls(segmentation):
    return (sum("task_severities" in item for item in segmentation.get("observations", ()))
            + len(segmentation.get("refinement_observations", ())))


def detect_only(frames, fps):
    loop = make_loop("F")
    try:
        result = loop._segment_clip(frames, fps, [(0, len(frames))],
                                    loop.settings["adaptive_segmentation"])
    finally:
        loop.close()
    return result["boundaries"], observation_calls(result)


def score_case(row):
    frames, fps = read_media(row["input"])
    if (len(frames) != row["frame_count"] or fps != row["fps"]
            or list(frames[0].shape) != row["input_shape"]):
        raise ValueError(f"{row['id']}: decoded input differs from its manifest")
    event_rows = row["degradation_events"]
    if [e["frame"] for e in event_rows] != row["expected_degradation_boundaries"]:
        raise ValueError(f"{row['id']}: inconsistent true boundaries")
    result = {"id": row["id"], "source_id": row["source_id"], "scenario": row["scenario"],
              "operations": row["operations"], "same_geometry": row["same_geometry"],
              "retained_indices": row["retained_indices"], "truth": event_rows}
    if row["same_geometry"]:
        gt, gt_fps = read_media(row["gt"])
        if (len(frames) != len(gt) or len(gt) != 100 or fps != gt_fps
                or frames[0].shape != gt[0].shape or gt[0].shape != (720, 1280, 3)):
            raise ValueError(f"{row['id']}: reference is not frame-aligned")
        mse = frame_mses(frames, gt)
        groups = {group: restore_case(frames, gt, fps, mse, group) for group in GROUPS}
        result.update(input_frame_mse=mse, groups=groups)
        boundaries = groups["F"]["adaptive_boundaries"]
        calls = groups["F"]["segmentation_identifier_calls"]
    else:
        boundaries, calls = detect_only(frames, fps)
    result.update(detected=boundaries, segmentation_identifier_calls=calls)
    return result


def match_boundaries(truth, predicted, tolerance):
    """Maximise one-to-one matches, then minimise total absolute displacement."""
    for count in range(min(len(truth), len(predicted)), 0, -1):
        options = []
        for left in combinations(range(len(truth)), count):
            for right in combinations(range(len(predicted)), count):
                pairs = tuple(zip(left, right, strict=True))
                distance = [abs(predicted[j] - truth[i]) for i, j in pairs]
                if max(distance) <= tolerance:
                    options.append((sum(distance), pairs))
        if options:
            return min(options)[1]
    return ()


def observed_operations(event):
    return set(event["added"]) | set(event["removed"])


def detection_metrics(rows, tolerance, source_axis=False):
    total_truth = total_predicted = 0
    offsets, by_operation = [], Counter()
    matched_by_operation = Counter()
    proxy_truth = proxy_matched = 0
    for row in rows:
        truth = [e["source_frame" if source_axis else "frame"] for e in row["truth"]]
        predicted = [p["frame"] for p in row["detected"]]
        if source_axis:
            predicted = [row["retained_indices"][i] for i in predicted]
        pairs = match_boundaries(truth, predicted, tolerance)
        total_truth += len(truth)
        total_predicted += len(predicted)
        for e in row["truth"]:
            changed = observed_operations(e)
            by_operation.update(changed)
            proxy_truth += bool(changed & PROXY_TASKS)
        for i, j in pairs:
            offsets.append(predicted[j] - truth[i])
            changed = observed_operations(row["truth"][i])
            matched_by_operation.update(changed)
            proxy_matched += bool(changed & PROXY_TASKS)
    matched = len(offsets)
    return {
        "truth": total_truth, "predicted": total_predicted, "matched": matched,
        "precision": matched / total_predicted if total_predicted else None,
        "recall": matched / total_truth if total_truth else None,
        "f1": 2 * matched / (total_truth + total_predicted) if total_truth + total_predicted else None,
        "mean_signed_error_frames": fmean(offsets) if offsets else None,
        "mean_absolute_error_frames": fmean(abs(x) for x in offsets) if offsets else None,
        "signed_offsets_frames": dict(sorted(Counter(offsets).items())),
        "dark_or_noise_changed": {"truth": proxy_truth, "matched": proxy_matched,
                                   "recall": proxy_matched / proxy_truth if proxy_truth else None},
        "other_changes": {"truth": total_truth - proxy_truth, "matched": matched - proxy_matched},
        "changes_by_operation": {op: {"truth": n, "matched": matched_by_operation[op]}
                                 for op, n in sorted(by_operation.items())},
    }


def restoration_metrics(rows):
    pairs = []
    profile = {offset: [] for offset in OFFSETS}
    near_pairs = []
    groups = {}
    for group in GROUPS:
        records = [row["groups"][group] for row in rows]
        groups[group] = {key: sum(r[key] for r in records) for key in
                         ("identifier_calls", "router_schedule_calls", "tool_calls",
                          "budget_exhausted", "segmentation_identifier_calls")}
        groups[group]["statuses"] = dict(Counter(r["status"] for r in records))
    for row in rows:
        a, b = (-10 * np.log10(np.asarray(row["groups"][g]["frame_mse"]) / 255**2 + 1e-8)
                for g in GROUPS)
        pairs.append((float(a.mean()), float(b.mean())))
        if row["truth"]:
            indices = sorted({event["frame"] + offset for event in row["truth"] for offset in OFFSETS})
            near_pairs.append((float(a[indices].mean()), float(b[indices].mean())))
        for event in row["truth"]:
            for offset in OFFSETS:
                index = event["frame"] + offset
                profile[offset].append(float(b[index] - a[index]))
    deltas = [b - a for a, b in pairs]
    return {
        "clips": len(rows), "input_psnr_db": fmean(psnr(row["input_frame_mse"]) for row in rows),
        "groups": groups, "E_psnr_db": fmean(a for a, _ in pairs), "F_psnr_db": fmean(b for _, b in pairs),
        "F_minus_E_psnr_db": fmean(deltas),
        "improved": sum(x > 1e-8 for x in deltas), "decreased": sum(x < -1e-8 for x in deltas),
        "unchanged": sum(abs(x) <= 1e-8 for x in deltas),
        "near_boundary": {"clips": len(near_pairs),
                          "E_psnr_db": fmean(a for a, _ in near_pairs) if near_pairs else None,
                          "F_psnr_db": fmean(b for _, b in near_pairs) if near_pairs else None,
                          "F_minus_E_psnr_db": fmean(b - a for a, b in near_pairs) if near_pairs else None,
                          "F_minus_E_by_offset_db": {k: fmean(v) for k, v in profile.items() if v}},
    }


def summarize(results):
    test = [row for row in results if row["truth"]]
    controls = [row for row in results if not row["truth"]]
    same = [row for row in test if row["same_geometry"]]
    same_controls = [row for row in controls if row["same_geometry"]]
    split = {"all_test": test, "same_geometry": same,
             "changed_geometry": [row for row in test if not row["same_geometry"]]}
    return {
        "boundary_detection": {name: {
            "clips": len(rows), "exact": detection_metrics(rows, 0),
            "within_2_input_frames": detection_metrics(rows, 2),
            "within_2_source_frames": detection_metrics(rows, 2, source_axis=True),
            "identifier_calls": sum(r["segmentation_identifier_calls"] for r in rows),
        } for name, rows in split.items()},
        "constant_controls": {name: {"clips": len(rows),
                                     "clips_with_false_split": sum(bool(r["detected"]) for r in rows),
                                     "false_boundaries": sum(len(r["detected"]) for r in rows)}
                              for name, rows in (("all", controls), ("same_geometry", same_controls))},
        "restoration": {"same_geometry_test": restoration_metrics(same),
                        "same_geometry_controls": restoration_metrics(same_controls),
                        "dark_or_noise_changed": restoration_metrics([
                            row for row in same if any(observed_operations(e) & PROXY_TASKS for e in row["truth"])]),
                        "other_changes_only": restoration_metrics([
                            row for row in same if all(not observed_operations(e) & PROXY_TASKS for e in row["truth"])])},
    }


def verify(results, rows):
    for result, row in zip(results, rows, strict=True):
        indices = [p["frame"] for p in result["detected"]]
        if (result["id"] != row["id"] or result["truth"] != row["degradation_events"]
                or result["same_geometry"] != row["same_geometry"]
                or indices != sorted(set(indices)) or any(not 0 < i < row["frame_count"] for i in indices)):
            raise ValueError(f"{row['id']}: saved boundary result is inconsistent")
        if row["same_geometry"]:
            scores = [result["input_frame_mse"], *(g["frame_mse"] for g in result["groups"].values())]
            if set(result["groups"]) != set(GROUPS) or any(
                    len(s) != 100 or not all(math.isfinite(x) and x >= 0 for x in s) for s in scores):
                raise ValueError(f"{row['id']}: incomplete frame scores")
        elif "groups" in result:
            raise ValueError(f"{row['id']}: mismatched geometry entered full-reference scoring")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=24)
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or args.budget < 1:
        parser.error("--jobs and --budget must be positive")
    test = DATASET / "test.jsonl"
    controls = DATASET / "test_constant_controls.jsonl"
    test_rows, control_rows = load_manifest(test), load_manifest(controls)
    rows = test_rows + control_rows
    if (len(test_rows) != 400 or sum(r["same_geometry"] for r in test_rows) != 222
            or any(not r["degradation_events"] for r in test_rows)
            or len(control_rows) != 27 or any(r["degradation_events"] for r in control_rows)
            or len({r["id"] for r in rows}) != len(rows)):
        raise ValueError("Unexpected temporal REDS test or control matrix")
    resolved, _ = configs(args.budget)
    settings = {g: resolved[g] for g in GROUPS}
    unpatched = dict(settings["F"]["orchestrator"])
    unpatched.pop("adaptive_segmentation")
    if (unpatched != settings["E"]["orchestrator"]
            or any(settings["E"][k] != settings["F"][k] for k in settings["E"] if k != "orchestrator")):
        raise ValueError("The E/F contrast must vary adaptive segmentation only")
    protocol = {
        "test": fingerprint(test), "controls": fingerprint(controls),
        "runner": fingerprint(__file__), "reused_runner": fingerprint(PARENT_RUN / "run.py"),
        "proxy_runner": fingerprint(ROOT / "scripts/run/run_local_restoration_ablation.py"),
        "implementation": {name: fingerprint(ROOT / "src/baseline/orchestrator/local_restoration" / name)
                           for name in ("orchestrator.py", "segmentation.py", "windows.py")},
        "router": "offline", "identifier": "CPU dark/noise proxy", "tool_budget_per_clip": args.budget,
        "restoration": "E/F, identical 8-frame window and 2-frame halo, linear execution; same geometry only",
        "metrics": "full-frame RGB PSNR with epsilon 1e-8; mean within clip then equal clips; true boundary ±2 frames",
        "detection": "one-to-one matching, maximize cardinality then minimize frame error; source coordinate uses injected cut",
        "settings": {g: settings[g]["orchestrator"] for g in GROUPS},
    }
    output = args.output.resolve()
    if args.resume:
        if json.loads((output / "protocol.json").read_text()) != protocol:
            raise ValueError("Resume requested with a different protocol")
    else:
        output.mkdir(parents=True)
        (output / "cases").mkdir()
        write(output / "protocol.json", protocol)
    paths = {r["id"]: output / "cases" / f"{r['id']}.json" for r in rows}
    pending = [r for r in rows if not paths[r["id"]].exists()]
    print(f"{len(pending)} pending of {len(rows)} clips", flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize, initargs=(settings,)) as pool:
            futures = [pool.submit(score_case, row) for row in pending]
            for index, future in enumerate(as_completed(futures), len(rows) - len(pending) + 1):
                result = future.result()
                write(paths[result["id"]], result)
                if index % 20 == 0 or index == len(rows):
                    print(f"{index}/{len(rows)} clips scored", flush=True)
    results = [json.loads(paths[row["id"]].read_text()) for row in rows]
    verify(results, rows)
    report = summarize(results)
    write(output / "summary.json", report)
    print(json.dumps({"clips": len(results),
                      "restoration_pairs": sum("groups" in r for r in results),
                      "summary": str(output / "summary.json")}), flush=True)


if __name__ == "__main__":
    main()
