"""Train local InternLM spatial/motion projections, LoRA and MOS regression."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2] / "configs/train_assessor.yaml")
    parser.add_argument("--output-dir", help="Use a fresh experiment directory")
    parser.add_argument("--resume", help="Resume from a completed epoch checkpoint directory")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-train-samples", type=int, help="Small real-data smoke run; not a quality experiment")
    parser.add_argument("--max-val-samples", type=int)
    args = parser.parse_args()
    from baseline.training.assessor import run_training
    overrides = {key: value for key, value in vars(args).items() if key != "config" and value is not None}
    print(run_training(args.config, overrides=overrides))


if __name__ == "__main__":
    main()
