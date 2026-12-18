import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"


def setup_path() -> None:

    src = str(_SRC)
    if src not in sys.path:
        sys.path.insert(0, src)

setup_path()
