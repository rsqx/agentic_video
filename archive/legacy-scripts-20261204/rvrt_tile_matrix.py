"""Reproduce the RVRT tile / input-floor matrix (handoff §1.4).

Each case runs the real upstream CLI through `LocalTool.run` at a fixed tile
size and input size, and records whether it passed plus the output count,
shape and fps.  Every case states its prediction up front, so the matrix tests
a claim instead of describing whatever happened.

Adapter padding is deliberately disabled here (`min_input_size: 1`): this matrix
measures the *upstream* floor, which the production pad-and-crop would
otherwise hide.  The production path — padding below the floor and cropping
back — is validated separately by `scripts/probe_toolbox.py` via `probe_sizes`.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline.config import load_config
from baseline.tools.local import LOCAL_REGISTRY

OVERLAP = {64: [2, 8, 8], 192: [2, 20, 20], 256: [2, 20, 20], 0: [0, 0, 0]}

CASES = [
    # tool, input size, tile, prediction, label
    ("rvrt_deblur_dvd", 256, [16, 64, 64], "fail", "production tile at 256"),
    ("rvrt_deblur_dvd", 256, [16, 192, 192], "pass", "tile 192 at 256"),
    ("rvrt_deblur_dvd", 256, [16, 256, 256], "pass", "tile 256 at 256 (production config)"),
    ("rvrt_denoise_davis", 256, [0, 256, 256], "pass", "tile 256 at 256 (production config)"),
    ("rvrt_deblur_dvd", 136, [16, 192, 192], "pass", "tile 192, h=136"),
    ("rvrt_deblur_dvd", 132, [16, 192, 192], "pass", "tile 192, h=132 (exact floor)"),
    ("rvrt_deblur_dvd", 128, [16, 192, 192], "fail", "tile 192, h=128 (below floor)"),
    ("rvrt_denoise_davis", 256, [0, 0, 0], "pass", "whole-frame at 256"),
    ("rvrt_denoise_davis", 136, [0, 0, 0], "pass", "whole-frame h=136"),
    ("rvrt_denoise_davis", 132, [0, 0, 0], "pass", "whole-frame h=132 (exact floor)"),
    ("rvrt_denoise_davis", 128, [0, 0, 0], "fail", "whole-frame h=128 (below floor)"),
    ("rvrt_sr_bi_vimeo", 128, [14, 64, 64], "pass", "SR 128 -> 512"),
    ("rvrt_sr_bi_vimeo", 64, [14, 64, 64], "pass", "SR 64 -> 256"),
    ("rvrt_sr_bi_vimeo", 40, [14, 64, 64], "pass", "SR h=40 (floor) -> 160"),
    ("rvrt_sr_bi_vimeo", 32, [14, 64, 64], "fail", "SR h=32 (below floor)"),
]


def run_case(definition, tool_name, size, tile):
    """Run one case on the production worker with adapter padding switched off."""
    cfg = {**definition, "tile": tile, "tile_overlap": OVERLAP[tile[1]],
           "min_input_size": 1, "timeout": 900}
    tool = LOCAL_REGISTRY[tool_name](cfg)
    frames = [np.random.default_rng(i).integers(0, 256, (size, size, 3), dtype=np.uint8)
              for i in range(3)]
    output, fps = tool.run(frames, fps=25.0, return_fps=True)
    return {"count": len(output), "shape": list(output[0].shape),
            "scale": float(cfg.get("scale", 1)), "fps": fps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "configs/baseline_p0.yaml")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    definitions = load_config(args.config)["toolbox"]["models"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mismatches = 0
    for tool_name, size, tile, expected, label in CASES:
        started = time.perf_counter()
        record = {"tool": tool_name, "size": size, "tile": tile,
                  "expected": expected, "label": label}
        try:
            record.update(run_case(definitions[tool_name], tool_name, size, tile))
            record["got"] = "pass"
        except Exception as error:  # noqa: BLE001 - every failure is a data point
            record["got"] = "fail"
            record["error"] = traceback.format_exc().strip().splitlines()[-1][:400]
        record["ok"] = record["got"] == expected
        record["seconds"] = round(time.perf_counter() - started, 2)
        record["checked_at"] = datetime.now(timezone.utc).isoformat()
        mismatches += not record["ok"]
        with args.output.open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record, allow_nan=False), flush=True)
    print(f"{len(CASES) - mismatches}/{len(CASES)} cases matched prediction", flush=True)
    return 0 if not mismatches else 2


if __name__ == "__main__":
    raise SystemExit(main())
