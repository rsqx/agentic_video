# scripts/

Entry points are grouped by what they do to the repository, not by who wrote
them. Everything here is run from the project root:

```bash
/data1/rrj/conda_envs/agentic_video/bin/python -B scripts/<group>/<name>.py ...
```

| folder | what lives here | run these when |
|---|---|---|
| `data/` | build datasets and manifests: `prepare_identifier_data.py`, `prepare_gt_composite_dataset.py`, `prepare_unseen_combination_data.py`, `prepare_assessor_data.py`, `prepare_finevd_data.py`, `prepare_reproduction.py`, `generate_degradations.py`, … | you need a new training or evaluation dataset |
| `train/` | training and its support: `train_identifier.py`, `train_assessor.py`, `continue_identifier_training.py`, `reconstruct_training_state.py`, `build_experience_library.py`, `install_*_extensions.py` | you are (re)training a checkpoint |
| `eval/` | scoring, audits and probes: `evaluate_identifier.py`, `score_assessor.py`, `eval_metrics.py`, `audit_*.py`, `tool_oracle.py`, `tool_gt_probe.py`, `probe_toolbox.py` | you want numbers or a run audited, with no model changes |
| `run/` | the formal runners: `run_standard_tests.py`, `run_experiments.py`, `run_baseline.py`, `run_local_restoration_ablation.py`, `smoke_test_*.py` | you are running a suite |
| `gpu/` | idle-card gates: `wait_for_gpu_and_run_standard_system.py`, `wait_for_gpu_and_run_reproduction.py`, `wait_for_gpu_and_run_identifier.sh`, `wait_for_gpu_and_train_identifier_run2.sh`, … | you need a job to start only when a card is free |
| `maintenance/` | repo hygiene: `cleanup_datasets.py`, `cleanup_experiments.py`, `cleanup_unreferenced_datasets.py`, `check_environment.py` | you are pruning or checking the environment |

## Conventions

- **Every script resolves the project root as `Path(__file__).resolve().parents[2]`.**
  The folders are one level deep, so a script that used `parents[1]` before the
  reorganization now uses `parents[2]`. A new script must do the same.
- Formal runs go through `run/run_standard_tests.py` (preflight / identifier /
  assessor / system / report). `run/run_baseline.py` is the per-case runner the
  benchmark launcher spawns, not the batch entry point.
- Only `gpu/` scripts are allowed to wait for hardware; nothing else sleeps in a
  loop.
- Archived, unreferenced one-off scripts live in
  `archive/legacy-scripts-20261204/`, not here.

## Moving a script

If you rename or move one, update every `scripts/<group>/<name>` reference in
`src/`, `tests/`, `docs/` and `configs/`. Tests import some scripts by bare
module name (`import_module("audit_p2_rerun")`), which only works while that
script's folder is on `sys.path`; `tests/test_audit_p2_rerun.py` pins
`scripts/eval` for exactly this reason.
