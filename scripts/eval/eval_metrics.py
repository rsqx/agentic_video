"""Evaluate IQA metrics on one video or frame sequence.

With ``--gt`` the run is full-reference: strict alignment is enforced and all
metrics are reported. Without ``--gt`` only no-reference metrics are computed
and the full-reference metrics are recorded as ``not_applicable`` — never as
zero, and never against the input standing in for a missing reference.
"""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from baseline.experiments import score_media
from baseline.iqa import OPTIONAL_METRICS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--gt", type=Path, help="Ground truth; omit for a no-reference run")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--alignment", choices=["strict", "resize_output_to_gt"], default="strict")
    p.add_argument("--extra-metrics", nargs="+", choices=sorted(OPTIONAL_METRICS), default=[])
    p.add_argument("--sample-stride", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.sample_stride < 1:
        p.error("--sample-stride must be positive")
    if args.gt is None and args.alignment != "strict":
        p.error("--alignment only applies when --gt is given")
    if len(set(args.extra_metrics)) != len(args.extra_metrics):
        p.error("Duplicate --extra-metrics entries")
    result = score_media(args.input, args.gt, device=args.device, alignment=args.alignment,
                         sample_stride=args.sample_stride, seed=args.seed,
                         extra_metrics=tuple(args.extra_metrics))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({"reference": result["reference"], "metrics": result["metrics"],
                      "not_applicable": result["not_applicable"]}, allow_nan=False))


if __name__ == "__main__":
    main()
