"""Private newline-JSON worker; stdout is reserved for the parent protocol."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[name] = "1"
    # Run as a script, avoiding a requirement to install baseline in the worker env.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    runtime = None
    for line in sys.stdin:
        try:
            with redirect_stdout(sys.stderr):
                import numpy as np
                from finevq_runtime import FineVQRuntime
                request = json.loads(line)
                frames = np.load(request["frames"], allow_pickle=False, mmap_mode="r")
                if runtime is None:
                    runtime = FineVQRuntime(cfg)
                score = runtime.predict(frames)
                del frames
            result = {"score": score}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            result = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
