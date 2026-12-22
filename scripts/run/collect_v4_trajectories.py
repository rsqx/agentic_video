"""Collect one- and two-expert paths from same-geometry REDS V4 validation clips."""
import argparse
import fcntl
import hashlib
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/run")]
from run_paired_order_experiment import score

from baseline.config import load_config
from baseline.data.identifier import IdentifierDataset
from baseline.orchestrator.experience import PairedOrderExperience
from baseline.orchestrator.loop import ThreeAgentLoop
from baseline.orchestrator.reflection.sampling import distribution, sample_windows
from baseline.orchestrator.reflection.trajectories import (
    collect_window,
    paired_window,
    select_tools,
)
from baseline.tools.local import resolve_path


def save(path, payload):
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def model_assets(loop, selected):
    """Hash local agent and expert files once, including shared auxiliary weights."""
    files = {}
    configs = [getattr(obj, "cfg", {}) for obj in
               (loop.identifier, loop.assessor, *(tool for _, tool in selected))]
    if any(str(c.get("device", "")).startswith("cuda") for c in configs):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("configured CUDA inference requires a visible GPU")
    for cfg in configs:
        for key in ("model_path", "processor_path", "spatial_model_path", "motion_model_path",
                    "lora_path", "spatial_lora_path", "regression_checkpoint", "checkpoint",
                    "spynet_checkpoint", "raft_weights"):
            if not cfg.get(key):
                continue
            path = resolve_path(cfg[key])
            assets = [path] if path.is_file() else sorted(
                p for p in path.rglob("*") if p.is_file() and not any(
                    part.startswith(".") for part in p.relative_to(path).parts))
            if not assets:
                raise FileNotFoundError(f"missing {key}: {path}")
            for asset in assets:
                if str(asset) in files:
                    continue
                digest = hashlib.sha256()
                with asset.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                        digest.update(chunk)
                files[str(asset)] = digest.hexdigest()
    return files


def collect_cases(args, protocol, samples, loop, selected):
    path = args.output / "protocol.json"
    if path.exists():
        if not args.resume or json.loads(path.read_text()) != protocol:
            raise ValueError("existing collection protocol or case selection differs")
    else:
        if any(p.name != ".lock" for p in args.output.iterdir()):
            raise ValueError("no protocol for existing output")
        save(path, protocol)
    cases = []
    digest = PairedOrderExperience.checksum(protocol)
    for index, (row, info) in enumerate(samples):
        record = args.output / f"case_{index:06d}.json"
        case = None
        if args.resume and record.exists():
            case = json.loads(record.read_text())
            if (case["id"] != row["id"] or case["source_sha256"] != row["source_sha256"]
                    or case["window"] != info["window"] or case.get("protocol_sha256") != digest
                    or case.get("content_sha256") != PairedOrderExperience.checksum(case)):
                raise ValueError(f"invalid saved trajectory: {record}")
        if not case or not case["complete"]:
            def checkpoint(data, info=info, record=record):
                data.update(protocol_sha256=digest, sampling=info)
                data["content_sha256"] = PairedOrderExperience.checksum(data)
                save(record, data)

            start, end = info["window"]
            case = collect_window(loop, row, selected, score, start=start, length=end-start,
                                  retries=args.retries, previous=case, checkpoint=checkpoint)
        cases.append(case)
        print(row["id"], case["window"], case["tool_calls"], case["missing_paths"], flush=True)
    incomplete = sum(not c["complete"] for c in cases)
    save(args.output / "trajectories.json", {"protocol": protocol, "cases": cases,
                                             "incomplete_windows": incomplete})
    if incomplete:
        raise RuntimeError(f"{incomplete} incomplete windows, see case errors and use --resume")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "data/benchmark/identifier-reds-v4/val.jsonl")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/ablations/innovation1/A.yaml")
    parser.add_argument("--tool", required=True, action="append", metavar="DEGRADATION=TOOL")
    parser.add_argument("--case", action="append", dest="ids")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--length", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-inputs", action="store_true")
    mode.add_argument("--preview", action="store_true", help="manifest statistics only")
    mode.add_argument("--smoke", action="store_true", help="run one real window without saving")
    parser.add_argument("--stratified", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--retries", type=int, default=0, help="additional attempts per path")
    parser.add_argument("--resume", action="store_true",
                        help="reuse completed paths with matching assets, config and windows")
    args = parser.parse_args()
    if args.retries < 0:
        parser.error("--retries cannot be negative")
    if not (args.check_inputs or args.preview or args.smoke) and args.output is None:
        parser.error("--output is required for collection")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    choices = [tuple(item.split("=", 1)) for item in args.tool]
    if any(len(pair) != 2 or not all(pair) for pair in choices):
        parser.error("expected --tool DEGRADATION=TOOL")
    operations = {pair[0] for pair in choices}
    dataset = IdentifierDataset(args.manifest)
    rows = [row for row in dataset.rows if row["split"] == "val"
            and operations == set(row["operations"]) and (not args.ids or row["id"] in args.ids)]
    if not rows or (args.ids and set(args.ids) != {row["id"] for row in rows}):
        parser.error("no matching validation rows or incompatible case selection")
    samples = sample_windows(rows, start=args.start, length=args.length, stratified=args.stratified,
                             limit=1 if args.smoke else args.limit, seed=args.seed)
    if not samples:
        parser.error("no eligible windows")
    stats = distribution(samples)
    print(json.dumps(stats, sort_keys=True), flush=True)
    if args.preview:
        return
    if args.check_inputs:
        for row, info in samples:
            start, end = info["window"]
            frames, gt, fps = paired_window(row, start, end-start)
            print(row["id"], len(frames), len(gt), frames[0].shape, fps)
        return
    cfg = load_config(args.config)
    cfg["agents"]["router"].update(type="offline", with_retrieval=False)
    cfg["orchestrator"] = {"type": "baseline"}
    cfg["inference"]["preserve_geometry"] = True
    loop = ThreeAgentLoop(cfg)
    try:
        selected = select_tools(loop, choices)
        assets = model_assets(loop, selected)
        if args.smoke:
            row, info = samples[0]
            start, end = info["window"]
            case = collect_window(loop, row, selected, score, start=start, length=end-start,
                                  retries=args.retries)
            if not case["complete"]:
                raise RuntimeError(f"smoke failed: {case['errors']}")
            print("smoke passed", case["id"], case["window"], case["tool_calls"])
            return
        protocol = {"manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                    "assets_sha256": assets, "distribution": stats,
                    "toolbox_sha256": PairedOrderExperience.checksum(cfg["toolbox"]),
                    "stratified": args.stratified, "seed": args.seed,
                    "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                    "start": args.start, "length": args.length,
                    "mode": "forced_paths", "split": "val",
                    "metrics": "RGB pooled MSE PSNR and frame-mean grayscale SSIM"}
        protocol["case_ids"] = [row["id"] for row, _ in samples]
        protocol["windows"] = [s["window"] for _, s in samples]
        protocol["tools"] = [list(pair) for pair in choices]
        args.output.mkdir(parents=True, exist_ok=args.resume)
        with (args.output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            collect_cases(args, protocol, samples, loop, selected)
    finally:
        loop.close()


if __name__ == "__main__":
    main()
