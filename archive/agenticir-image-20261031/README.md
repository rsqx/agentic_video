# AgenticIR image workflow archive

Archived 2026-10-31 to leave the video enhancement workflow active in src/.
No models, datasets, experiment outputs, training code or external repositories were moved.

## Contents and integrity

manifest.json lists original paths and SHA256 hashes. The src/ subtree preserves their original layout. originals/ contains pre-change copies of the two active integration files.

## Restore

Stop relevant jobs and check for newer files before restoring. Move each manifest moved_paths entry from this archive back to its original project-relative path, refusing to overwrite existing paths. Restore the two originals only after reviewing newer changes. This also restores the legacy executor fallback and LLM exports. Legacy entry points may require their original environments and configuration.

Do not add this archive to PYTHONPATH or import its scripts casually: several legacy scripts execute work at module scope.

## Retained shared code

src/llm/custom_api.py and base_llm.py, plus src/utils/misc.py and logger.py, remain active because the video Router depends on them. ImageToolAdapter remains as a lightweight compatibility utility; the old executor-backed toolbox is disabled with an explicit migration error. All video training, inference, data preparation, tests and audit scripts remain active. Historical experiment snapshots are preserved and may correctly report source drift after this cleanup; create a new snapshot for new formal runs.

The active src/memory/ experience JSON files are retained: video configuration and experience distillation depend on them. Tests now use the explicit local toolbox and cover the archived-executor migration error. originals/tests/test_pipeline.py preserves the previous tests.
