"""Score one video or lossless frame directory with a configured video MOS backend."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from baseline.agents.assessor import Assessor
from baseline.config import load_config
from baseline.media import read_media


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2] / "configs/baseline_p0.yaml")
    parser.add_argument("--assessor-config", type=Path)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config, assessor_path=args.assessor_config)
    frames, _ = read_media(args.input)
    assessor = Assessor(cfg["agents"]["assessor"])
    try:
        print(json.dumps(assessor.assess(frames), ensure_ascii=False, indent=2, allow_nan=False))
    finally:
        assessor.close()


if __name__ == "__main__":
    main()
