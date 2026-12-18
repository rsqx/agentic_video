"""Subprocess entry for the controlled CPU local restoration ablation."""
import sys

from run_local_restoration_ablation import proxy_worker


if __name__ == "__main__":
    sys.exit(proxy_worker(sys.argv[1:]))
