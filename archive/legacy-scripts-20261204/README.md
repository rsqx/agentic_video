# Archived scripts (2026-12-04)

These scripts were moved out of `scripts/` during a cleanup. The criterion was a
full-repository reference scan: no file under `src/`, `tests/`, `docs/`,
`scripts/` or `configs/` names any of them, so nothing calls them, and none was
running at the time of the move.

They are kept rather than deleted because the project has no git history: a
deleted script cannot be recovered, an archived one can be moved back.

## Contents and why each is dead

One-off analyses whose conclusions are already recorded in `docs/`:

| script | superseded by |
|---|---|
| `sweep_identifier_pixel_budget.py`, `validate_identifier_pixel_budget.py`, `compare_identifier_fix_directions.py`, `diagnose_identifier_resolution_mismatch.py` | the pixel-budget decision in shared memory `decision:identifier-resolution-order-fix` and `experiments/nontraining/identifier-pixel-budget/report.md` |

One-off data preparation whose output already exists:

| script | note |
|---|---|
| `prepare_lsvq_data.py` | `data/assessor-lsvq/` is built |
| `prepare_agentic_vd_pilot.py`, `prepare_reds_temporal_dataset.py` | pilot datasets no longer used by any active config |

One-off diagnostics replaced by the standard test suite:

| script | note |
|---|---|
| `benchmark_tools.py`, `benchmark_assessor_stages.py`, `smoke_test_tools.py` | per-tool timing/memory probing; `tests/` covers the same contracts |
| `rvrt_tile_matrix.py`, `merge_tool_probes.py`, `normalize_jsonl.py` | single-use helper utilities |

Old training orchestration (assessor training finished; identifiers now use
`wait_for_gpu_and_train_identifier_run2.sh`):

| script |
|---|
| `monitor_parallel_training.sh`, `start_assessor_pipeline.sh`, `wait_for_gpu_and_continue_finevd.sh`, `wait_for_gpu_and_launch_assessor.sh`, `wait_for_gpu_and_launch_evals.sh` |
| `gpu0_watch.py` |

## Not archived, on purpose

- `cleanup_datasets.py`, `cleanup_experiments.py`, `cleanup_unreferenced_datasets.py` — maintenance tools still worth running.
- `run_local_restoration_ablation.py` — in use by the local-restoration experiment.
- `wait_for_gpu_and_probe.sh`, `wait_for_gpu_and_run_chain.sh`, `wait_for_gpu_and_run_identifier.sh`, `wait_for_gpu_and_run_system_fast.sh` — GPU gates currently in use.
- `wait_for_gpu_and_train_identifier_run2.sh` — used by the four-level retraining.

To restore one: `mv archive/legacy-scripts-20261204/<name> scripts/`.

## Added in the second pass (2026-12-07)

| script | why |
|---|---|
| `run_finevq_eval_loop.sh` | FineVQ evaluation loop that only `wait_for_gpu_and_launch_assessor.sh` (also archived here) started; the assessor-training workflow it belonged to is finished, and nothing else names it. |
