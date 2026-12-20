"""Freeze validation trajectories from tool_oracle.json for window-local reflection."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from baseline.orchestrator.reflection.experience import extract


def build(report, output):
    payload = extract(json.loads(report.read_text())["cases"])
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
