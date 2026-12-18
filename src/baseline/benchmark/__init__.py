"""Standard, protocol-checked tests for the Identifier, Assessor and full system.

The modules deliberately do not re-implement metric formulas or the restoration
loop. They orchestrate the existing implementations:

* ``baseline.data.identifier`` / ``baseline.training.identifier`` for the
  Identifier dataset, generation loop and held-out metrics;
* ``baseline.iqa_metrics`` for MOS agreement;
* ``baseline.evaluation`` / ``baseline.experiments`` for frame metrics and the
  three-agent experiment driver;
* ``scripts/eval/evaluate_finevq_dataset.py`` for manifest loading and the Assessor
  backend, and ``scripts/eval/evaluate_identifier.py``'s protocol checks.

``protocol`` owns paths, hashing, leakage checks and resumable run directories.
"""
from baseline.benchmark.protocol import (  # noqa: F401
    ProtocolError, RunDirectory, load_benchmark_config, load_identifier_config,
    load_assessor_config, preflight, write_json,
)
