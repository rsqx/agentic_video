"""Train local Qwen2.5-VL video8 LoRA; never downloads checkpoints."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2]/"configs/train_identifier_reds_v4_train14.yaml")
    parser.add_argument("--output-dir")
    parser.add_argument("--resume", help="Resume from a completed epoch checkpoint directory")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-train-samples", type=int, help="Smoke check only; no quality claim")
    parser.add_argument("--max-val-samples", type=int)
    args = parser.parse_args()
    from baseline.training.identifier import run_training
    print(run_training(args.config, overrides={k: v for k, v in vars(args).items() if k != "config" and v is not None}))


if __name__ == "__main__":
    main()
