"""Whole-system restoration test — the name requested in the test specification.

The implementation lives in :mod:`baseline.benchmark.system`; this module is the
stable entry point so callers can use either name. Nothing here is duplicated:
the same functions, the same run directory, the same protocol.

Why two names: the suite is a *system* test (Identifier + Router + Tools +
Assessor through the real ``ThreeAgentLoop``), not just a restorer benchmark.
It therefore also covers refusal, rollback and replan behaviour, which a
restoration-only test would not. ``system`` is the primary module; this alias
exists because the specification names ``restoration.py``.
"""
from baseline.benchmark import system as _system
from baseline.benchmark.system import (  # noqa: F401 - re-exported API
    SAME_GEOMETRY_OPERATIONS,
    build_cases,
    dataset_seed,
    delta_block,
    evaluate_case,
    no_reference_table,
    run,
    run_pipeline,
    score_pair,
    verify_alignment,
)

__all__ = [
    "SAME_GEOMETRY_OPERATIONS", "build_cases", "dataset_seed", "delta_block",
    "evaluate_case", "no_reference_table", "run", "run_pipeline", "score_pair",
    "verify_alignment",
]

#: Module implementing this suite.
implementation = _system
