"""Validate a serving pixel budget across many gt_composite_v1 cases.

The 4-case sweep showed ``max_pixels=100352`` reports noise/blur as "low" while
``275000`` reports them "medium". A 4-case threshold is not a fix; this script
measures the fire rate on the full case set at several budgets and records the
peak GPU memory, so the choice can be defended against both correctness and the
project's long-run memory floor.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "data/benchmark/gt-composite-v1"))
    parser.add_argument("--identifier-config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[100352, 275000, 401408])
    parser.add_argument("--cells", nargs="+", default=["train", "val"])
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    import torch
    import yaml
    from baseline.agents.identifier import Identifier
    from baseline.config import load_config
    from baseline.media import read_media
    from baseline.orchestrator.loop import ThreeAgentLoop

    dataset = Path(args.dataset)
    rows = [json.loads(line) for line in
            (dataset / "manifest.jsonl").read_text().splitlines() if line.strip()]
    if args.cells:
        rows = [row for row in rows if row["split"] in args.cells]
    if args.limit:
        rows = rows[:args.limit]

    base = yaml.safe_load(Path(args.identifier_config).read_text())["identifier"]
    results = []
    for budget in args.budgets:
        cfg = load_config(ROOT / "configs/moa_vr.yaml")
        cfg["agents"]["identifier"] = {**base, "max_pixels": budget}
        identifier = Identifier(cfg["agents"]["identifier"])
        loop = ThreeAgentLoop.__new__(ThreeAgentLoop)
        loop.cfg = cfg
        torch.cuda.reset_peak_memory_stats()
        for row in rows:
            frames, fps = read_media(dataset / row["degraded_path"])
            stride = cfg["agents"]["identifier"].get("sample_stride", 8)
            evals = identifier.evaluate(frames, stride, fps=fps)
            agenda = loop._eval_to_agenda(loop._aggregate_eval(evals))
            verdict = dict(evals[0])
            flagged = {op: verdict[op] for op in row["operations"]}
            entry = {"budget": budget, "case_id": row["case_id"], "split": row["split"],
                     "declared": row["severity"], "operations": row["operations"],
                     "reported": flagged, "agenda": agenda,
                     "fires": bool(agenda)}
            results.append(entry)
            print(json.dumps(entry), flush=True)
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(json.dumps({"budget": budget, "peak_gib": round(peak, 2)}), flush=True)
        for entry in results:
            if entry["budget"] == budget:
                entry["peak_gib"] = round(peak, 2)
        del identifier
        torch.cuda.empty_cache()

    Path(args.output).write_text(json.dumps(results, indent=2))
    for budget in args.budgets:
        subset = [r for r in results if r["budget"] == budget]
        singles = [r for r in subset if len(r["operations"]) == 1]
        composites = [r for r in subset if len(r["operations"]) > 1]
        print(json.dumps({"budget": budget, "n": len(subset),
                          "fires": sum(r["fires"] for r in subset),
                          "single_fires": f"{sum(r['fires'] for r in singles)}/{len(singles)}",
                          "composite_fires": f"{sum(r['fires'] for r in composites)}/{len(composites)}",
                          "peak_gib": subset[0]["peak_gib"] if subset else None}))


if __name__ == "__main__":
    main()
