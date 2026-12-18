"""Sweep the Identifier's serving pixel budget to find which one reproduces
the dataset's declared severity.

The gt_composite_v1 clips are degraded at native 854x480. The Identifier's
training data was degraded after an area resize to max_side=512, then served
through the Qwen processor at 224x420. Serving the composite clip at 224x420
therefore averages away most of the added noise/blur, and the model -- correctly,
relative to its own training distribution -- reports "low".

This script does not change the dataset. It re-serves the *same* clips at
several max_pixels budgets and records the reported level, so the fix can be
chosen from measurement instead of guessed.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CASES = ["aerobatics_noise_medium_000", "chamaleon_blur_medium_000",
         "golf_compression_medium_000", "gym_dark_medium_000"]
BUDGETS = [100352, 147456, 200704, 275000]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "data/benchmark/gt-composite-v1"))
    parser.add_argument("--identifier-config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=BUDGETS)
    args = parser.parse_args()

    import yaml
    from baseline.agents.identifier import Identifier
    from baseline.config import load_config
    from baseline.media import read_media

    dataset = Path(args.dataset)
    rows = {json.loads(line)["case_id"]: json.loads(line)
            for line in (dataset / "manifest.jsonl").read_text().splitlines() if line.strip()}

    base = yaml.safe_load(Path(args.identifier_config).read_text())["identifier"]
    results = []
    for budget in args.budgets:
        cfg = load_config(ROOT / "configs/moa_vr.yaml")
        cfg["agents"]["identifier"] = {**base, "max_pixels": budget}
        identifier = Identifier(cfg["agents"]["identifier"])
        for case_id in CASES:
            row = rows[case_id]
            frames, fps = read_media(dataset / row["degraded_path"])
            verdict = dict(identifier.evaluate(frames, cfg["agents"]["identifier"].get("sample_stride", 8), fps=fps)[0])
            ops = row["operations"]
            reported = {op: verdict[op] for op in ops}
            hit = all(verdict[op] not in ("very low", "low") for op in ops)
            entry = {"budget": budget, "case_id": case_id, "declared": row["severity"],
                     "operations": ops, "reported": reported, "fires": hit,
                     "full": verdict}
            results.append(entry)
            print(json.dumps({k: v for k, v in entry.items() if k != "full"}), flush=True)
        del identifier

    Path(args.output).write_text(json.dumps(results, indent=2))
    for budget in args.budgets:
        subset = [r for r in results if r["budget"] == budget]
        print(f"max_pixels={budget:7d}  fired {sum(r['fires'] for r in subset)}/{len(subset)}")


if __name__ == "__main__":
    main()
