# Archived configs (2026-12-11)

Moved out of `configs/` by the same rule used for the script cleanup: a
full-repository reference scan (`src/`, `tests/`, `docs/`, `scripts/`,
`configs/`) found no code path that reads them.

| file | why it is dead |
|---|---|
| `train_assessor_finevd_run3.yaml` | FineVD 540p assessor training run; the run finished and nothing loads this file (run2 has its own config, still referenced by `scripts/gpu/gpu_watch_launch_assessor.py`). |
| `train_assessor_konvid.yaml` | KoNViD-1k assessor training, superseded by the FineVD runs. `scripts/eval/audit_training_budget.py` reads `train_assessor_konvid_run4.yaml`, not this one. |
| `assessor_finevq_dual_gpu.yaml` | Optional two-GPU FineVQ smoke overlay; no code references it. `docs/NONTRAINING_AGENT_HANDOFF.md` now points at this archive path. |

## Deliberately kept in `configs/`

| file | why |
|---|---|
| `identifier_e011_fivelevel.yaml` | Explicit five-level declaration for the legacy `e011` checkpoint. Zero code references by design, but it is the contract that stops e011 from being loaded as a four-level model. |
| `identifier_zeroshot_reds236.yaml` | Zero-shot baseline for the Identifier comparison; kept so the baseline number can be reproduced. |
| `local_restoration_adaptive.yaml` | Base config for the local-restoration feature another session is still using. |
| `benchmark_standard_ms512.yaml` | Referenced by `tests/test_standard_benchmark.py`; moving it would break a test. |

To restore one: `mv archive/legacy-configs-20261211/<name> configs/`.
