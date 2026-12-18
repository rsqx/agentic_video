"""Run selected real local tools on one deterministic image, without agent stubs."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from baseline.config import load_config
from baseline.media import write_frames
from baseline.tools import load_toolbox


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/baseline_p0.yaml")
    p.add_argument("--tools", nargs="+", default=["hat", "swinir_15", "constant_shift"])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Output already exists; use a fresh directory")
    toolbox = {tool.tool_name: tool for tools in load_toolbox(load_config(args.config)["toolbox"]).values()
               for tool in tools}
    if any(name not in toolbox for name in args.tools):
        p.error("Unknown tool name")
    source = np.random.default_rng(1).integers(0, 256, (32, 48, 3), dtype=np.uint8)
    write_frames(args.output / "input", [source], 1)
    rows = []
    for name in args.tools:
        try:
            output = toolbox[name].run([source.copy()])
            write_frames(args.output / name, output, 1)
            rows.append({"tool": name, "status": "passed", "input_shape": list(source.shape),
                         "output_shape": list(output[0].shape)})
        except Exception as error:
            rows.append({"tool": name, "status": "failed", "error": str(error)})
    (args.output / "report.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))
    return 0 if all(row["status"] == "passed" for row in rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
