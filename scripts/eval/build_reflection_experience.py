"""Freeze validation trajectories from trajectories.json or tool_oracle.json."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from baseline.orchestrator.reflection.experience import extract


def build(report, output):
    if report.resolve() == output.resolve():
        raise ValueError("choose an output distinct from the trajectory report")
    source = json.loads(report.read_text())
    protocol = source.get("protocol")
    if protocol is None and report.name == "tool_oracle.json":
        protocol = {"mode": "tool_oracle", "metrics": "evaluate_frames, frame-mean PSNR and SSIM"}
    payload = extract(source["cases"], protocol=protocol)
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False, mode="w") as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            temp.replace(output)
        finally:
            temp.unlink(missing_ok=True)
    return len(payload["records"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(build(args.report, args.output), "validation trajectories")
