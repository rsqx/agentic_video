"""Reproduce the paired CPU proxy REDS236 v2 ablation."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

work = Path(__file__).resolve().parent
root = work.parents[1]
sys.path.insert(0, str(root / "scripts"))

import run_local_restoration_ablation as ablation

ablation.cv2.setNumThreads(1)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--manifest", type=Path, default=work / "manifest.jsonl")
parser.add_argument("--output", type=Path, default=work / "cpu_proxy")
args = parser.parse_args()
manifest = args.manifest.resolve()
rows = ablation.load_manifest(manifest)
paths = {group: root / "configs/ablations" / f"local_restoration_{name}.yaml"
         for group, name in ablation.GROUPS.items()}
configs = {group: ablation.load_config(path) for group, path in paths.items()}
common = {key: value for key, value in configs["A"].items() if key != "orchestrator"}
if any({key: value for key, value in cfg.items() if key != "orchestrator"} != common
       for cfg in configs.values()):
    raise ValueError("A–E must share all settings outside orchestrator")
adaptive_path = root / "configs/local_restoration_adaptive.yaml"
full = ablation.yaml.safe_load(adaptive_path.read_text())["orchestrator"]
for group, parent, updates in (
    ("F", "E", {"adaptive_segmentation": full["adaptive_segmentation"]}),
    ("G", "F", {"coordination": {"enabled": True, "max_repairs_per_boundary": 2}}),
    ("H", "G", {"coordination": {"enabled": True, "max_repairs_per_boundary": 2,
                                  "motion_compensation": True,
                                  "min_alignment_fraction": full["coordination"]["min_alignment_fraction"]}}),
    ("I", "H", {"coordination": full["coordination"]}),
    ("J", "I", {"shot_detection": full["shot_detection"]}),
):
    configs[group] = deepcopy(configs[parent])
    configs[group]["orchestrator"].update(updates)
pairs = (*ablation.PAIRS, ("E", "F"), ("F", "G"), ("G", "H"),
         ("H", "I"), ("I", "J"), ("A", "J"))
group_meaning = {
    "A": "full clip baseline",
    "B": "fixed windows and shared plan",
    "C": "fixed windows and local plans",
    "D": "C plus original coordination",
    "E": "C with state-change plan reuse",
    "F": "E plus adaptive segmentation",
    "G": "F plus original coordination",
    "H": "G plus motion-compensated seam scoring",
    "I": "H plus narrow-band candidates and cost-aware selection",
    "J": "I plus automatic hard-cut detection",
}
for group, cfg in configs.items():
    agents = cfg["agents"]
    agents["router"]["type"] = "offline"
    agents["identifier"].update(type="stub", sample_stride=1)
    agents["assessor"]["type"] = "stub"
    cfg["toolbox"] = {"adapter": "local", "image_tools": {}, "models": {}}
    if group != "A":
        cfg["orchestrator"]["max_tool_calls"] = 12
        ablation.validate_settings(cfg["orchestrator"])

protocol = {
    "mode": "cpu_proxy",
    "router": "offline",
    "variant": "linear",
    "original_manifest": ablation.fingerprint(root / "data/benchmark/gt-composite-reds236-test-v2/manifest.jsonl"),
    "manifest": ablation.fingerprint(manifest),
    "configs": {key: ablation.fingerprint(path) for key, path in paths.items()},
    "adaptive_config": ablation.fingerprint(adaptive_path),
    "groups": group_meaning,
    "pairs": pairs,
    "A_budget": "natural_cost",
    "B_to_J_max_tool_calls": 12,
    "test_cases": len(rows),
    "derived_profiles": args.manifest.name != "manifest.jsonl",
    "model_quality_validated": False,
    "limit": "Proxy diagnoses and restores darkness/noise; other families lack direct proxy tools. "
             "The primary REDS v2 data and the derived temporal controls are scored separately.",
}
out = args.output.resolve()
out.mkdir(exist_ok=False)
ablation.write_json(out / "protocol.json", protocol)
entry = root / "scripts/local_restoration_proxy_worker.py"
records = {}
for group, cfg in configs.items():
    started = time.monotonic()
    print(f"{group}: starting {len(rows)} cases", flush=True)
    records[group] = ablation.run_experiments(
        cfg, rows, out / group, variants=("linear",), timeout=120,
        metric_runner=ablation.score, protocol=protocol, entrypoint=entry, evaluate_input=False,
    )
    scored = sum(bool(record.get("output_metrics")) for record in records[group])
    print(f"{group}: {scored}/{len(rows)} scored, {time.monotonic()-started:.1f}s", flush=True)
report = ablation.summarize(rows, records, configs["C"]["orchestrator"]["window_frames"],
                            comparison_pairs=pairs)
ablation.write_json(out / "comparison.json", report)
print(out / "comparison.json", flush=True)
raise SystemExit(0 if all(row.get("output_metrics") for group in records.values() for row in group) else 2)
