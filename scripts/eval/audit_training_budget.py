"""Audit training budget against the paper. Read-only: writes nothing but the report."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from baseline.training.budget import audit

DEFAULTS = {
    "identifier_reds236": ("configs/train_identifier_reds236.yaml",
                           "experiments/identifier-qwen-reds236-run1/history.json"),
    "assessor_finevd_cosine": ("configs/train_assessor_finevd_run4_cosine.yaml",
                               "experiments/assessor-finevd-run4-cosine/history.json"),
    "assessor_konvid": ("configs/train_assessor_konvid_run4.yaml",
                        "experiments/assessor-internlm-run6/history.json"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--run", nargs="+", metavar="LABEL=CONFIG[:HISTORY]",
                        help="Override the default run list")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    configs = {}
    for label, (config, history) in DEFAULTS.items():
        configs[label] = (root / config, root / history if history else None)
    for spec in args.run or ():
        label, rest = spec.split("=", 1)
        config, _, history = rest.partition(":")
        configs[label] = (Path(config), Path(history) if history else None)
    report = audit(configs)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
