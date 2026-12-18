"""Repeat the temporal REDS A–J ablation with the trained four-level Identifier."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import fmean

scoring_spec = spec_from_file_location("temporal_ablation", Path(__file__).with_name("run.py"))
ablation = module_from_spec(scoring_spec)
scoring_spec.loader.exec_module(ablation)

from baseline.agents.identifier import Identifier, LEVELS
from baseline.orchestrator.factory import build_loop


ROOT = ablation.ROOT
CHECKPOINT = ROOT / "experiments/identifier-qwen-reds236-run2-fourlevel/epoch-004/identifier.yaml"


class CachedIdentifier(Identifier):
    """Reuse model responses only for identical video evidence and prompts."""

    def __init__(self, config):
        super().__init__(config)
        self.responses = {}
        self.model_calls = 0
        self.cache_hits = 0

    def _predict(self, image, prompt):
        digest = sha256(prompt.encode())
        digest.update(memoryview(image.frames))
        key = digest.digest()
        if key in self.responses:
            self.cache_hits += 1
            return self.responses[key]
        self.model_calls += 1
        response = super()._predict(image, prompt)
        self.parse(response)
        self.responses[key] = response
        return response


def score(row, identifier, settings, gt, gt_fps):
    frames, fps = ablation.read_aligned(row["input"])
    if fps != gt_fps or fps != row["fps"]:
        raise ValueError(f"{row['id']}: input and GT FPS differ")
    mse = ablation.frame_mses(frames, gt)
    cuts = row["expected_degradation_boundaries"]
    reference_seams = {cut: ablation.seam_score(gt, cut, 0, len(gt)) for cut in cuts}
    groups = {}
    identifier.responses.clear()
    for group, config in settings.items():
        loop = build_loop(config, identifier=identifier, assessor=ablation.ProxyAssessor(),
                          toolbox={"brightening": [ablation.ProxyGain()],
                                   "denoising": [ablation.ProxyDenoise()]})
        try:
            result = loop.restore_frames(frames, fps)
        finally:
            loop.close()
        if len(result.frames) != len(gt) or result.fps != fps or result.frames[0].shape != gt[0].shape:
            raise ValueError(f"{row['id']}/{group}: output geometry changed")
        summary = result.summary
        calls = summary.get("cost") or summary["call_counts"]
        trials = summary["trials"]
        tool_calls = summary.get("tool_calls")
        if tool_calls is None:
            tool_calls = sum("tool" in trial.get("seconds", {}) for trial in trials)
        seams = [abs(ablation.seam_score(result.frames, cut, 0, len(gt)) - value)
                 for cut, value in reference_seams.items()]
        groups[group] = {
            "frame_mse": ablation.frame_mses(result.frames, gt, frames, mse),
            "status": summary["status"], "budget_exhausted": summary["budget_exhausted"],
            "tool_calls": tool_calls,
            "identifier_calls": calls.get("identifier_calls", calls.get("identifier", 0)),
            "initial_plans": calls.get("router_schedule_calls", calls.get("router_schedule", 0)),
            "segmentation_identifier_calls": calls.get("segmentation_identifier_calls", 0),
            "coordination_calls": calls.get("coordination_tool_calls", 0),
            "commits": sum(c["status"] == "accepted" for c in summary.get("coordination", [])),
            "adaptive_boundaries": [b["frame"] for b in summary.get("segmentation", {}).get("boundaries", [])],
            "detected_shot_boundaries": summary.get("detected_shot_boundaries", []),
            "true_cut_seam_error": fmean(seams) if seams else None,
            "unavailable_tool_tasks": dict(Counter(t["task"] for t in trials if t["status"] == "no_candidates")),
        }
    return {"id": row["id"], "source_id": row["source_id"], "operations": row["operations"],
            "events": row["degradation_events"], "input_frame_mse": mse, "groups": groups}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--identifier", type=Path, default=CHECKPOINT)
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    from yaml import safe_load
    import torch

    ablation.cv2.setNumThreads(1)
    test_path = ablation.DATASET / "test_same_geometry.jsonl"
    control_path = ablation.DATASET / "test_constant_controls.jsonl"
    test = ablation.load_manifest(test_path)
    controls = [r for r in ablation.load_manifest(control_path) if r["same_geometry"]]
    rows = test + controls
    if len(test) != 222 or len(controls) != 15 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Unexpected temporal REDS case matrix")
    settings, _ = ablation.configs(args.budget)
    identifier_config = safe_load(args.identifier.read_text())["identifier"]
    identifier = CachedIdentifier(identifier_config)
    if identifier.levels != LEVELS or identifier.schema != "video8" or identifier.kind != "qwen_vl_local":
        raise ValueError("Expected a trained four-level video Identifier")
    for config in settings.values():
        config["agents"]["identifier"] = dict(identifier_config)
    fingerprint = ablation.fingerprint
    protocol = {
        "test": fingerprint(test_path), "controls": fingerprint(control_path),
        "identifier": fingerprint(args.identifier),
        "adapter": fingerprint(Path(identifier_config["lora_path"]) / "adapter_model.safetensors"),
        "base_model": fingerprint(Path(identifier_config["model_path"]) / "model.safetensors.index.json"),
        "runner": fingerprint(__file__), "scoring_runner": fingerprint(ablation.__file__),
        "identifier_code": fingerprint(ROOT / "src/baseline/agents/identifier.py"),
        "settings": {g: c["orchestrator"] for g, c in settings.items()},
        "severity_levels": identifier.levels, "identifier_sampling": identifier_config["sample_stride"],
        "tool_budget": args.budget, "mode": "four-level Qwen Identifier, offline Router, CPU dark/noise tools",
        "cache": "per-case exact sampled RGB plus complete prediction prompt; logical calls scored separately",
    }
    output = args.output.resolve()
    if args.resume:
        if json.loads((output / "protocol.json").read_text()) != protocol:
            raise ValueError("Resume protocol differs")
    else:
        output.mkdir(parents=True)
        (output / "cases").mkdir()
        ablation.write(output / "protocol.json", protocol)
    pending = [r for r in rows if not (output / "cases" / f"{r['id']}.json").is_file()]
    if pending:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable for the requested Qwen Identifier")
        print(f"Using {torch.cuda.get_device_name(0)}; {len(pending)}/{len(rows)} cases pending", flush=True)
    gt_path, gt, gt_fps = None, None, None
    for index, row in enumerate(pending, len(rows) - len(pending) + 1):
        if row["gt"] != gt_path:
            gt_path = row["gt"]
            gt, gt_fps = ablation.read_aligned(gt_path)
        result = score(row, identifier, settings, gt, gt_fps)
        ablation.verify_case(result, row, settings)
        ablation.write(output / "cases" / f"{row['id']}.json", result)
        print(f"{index}/{len(rows)} {row['id']}; model calls {identifier.model_calls}, "
              f"cache hits {identifier.cache_hits}", flush=True)
    results = [json.loads((output / "cases" / f"{r['id']}.json").read_text()) for r in rows]
    for case, row in zip(results, rows, strict=True):
        ablation.verify_case(case, row, settings)
    test_results = [r for r in results if r["events"]]
    scopes = {
        "test": test_results,
        "double": [r for r in test_results if len(r["operations"]) == 2],
        "triple": [r for r in test_results if len(r["operations"]) == 3],
        "dark_or_noise_changes": [r for r in test_results if any(
            {"dark", "noise"}.intersection(e["added"] + e["removed"]) for e in r["events"])],
        "constant_controls": [r for r in results if not r["events"]],
    }
    report = {name: ablation.summarize(subset, settings) for name, subset in scopes.items()}
    for name, subset in scopes.items():
        for group in settings:
            counts = Counter()
            for row in subset:
                counts.update(row["groups"][group]["unavailable_tool_tasks"])
            report[name]["groups"][group]["unavailable_tool_tasks"] = dict(counts)
    ablation.write(output / "summary.json", report)
    print(f"A–J: {len(rows)} complete case records; {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
