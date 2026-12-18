"""Smoke test for the monitor's epoch-recognition logic.

Both identifier (Qwen) and assessor (InternLM) runs use the same monitor
script but write different directory layouts per epoch:

* Identifier: ``epoch-NNN/adapter/adapter_config.json``
* Assessor:   ``epoch-NNN/{language,spatial}_adapter/adapter_config.json``

``get_completed_epochs`` must return the highest completed epoch number
for both layouts.
"""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "monitor", Path(__file__).resolve().parents[1]
    / "scripts/train/continue_identifier_training.py"
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def _make_epoch(parent, number, layout):
    edir = parent / f"epoch-{number:03d}"
    edir.mkdir(parents=True, exist_ok=True)
    if layout == "identifier":
        (edir / "adapter").mkdir(exist_ok=True)
        (edir / "adapter" / "adapter_config.json").write_text("{}")
    elif layout == "assessor":
        (edir / "language_adapter").mkdir(exist_ok=True)
        (edir / "language_adapter" / "adapter_config.json").write_text("{}")
        (edir / "spatial_adapter").mkdir(exist_ok=True)
        (edir / "spatial_adapter" / "adapter_config.json").write_text("{}")
    else:
        raise ValueError(layout)


def test_identifier_layout(tmp_path):
    run = tmp_path / "run_identifier"
    run.mkdir()
    _make_epoch(run, 1, "identifier")
    _make_epoch(run, 2, "identifier")
    _make_epoch(run, 3, "identifier")
    assert m.get_completed_epochs(run) == 3


def test_assessor_layout(tmp_path):
    run = tmp_path / "run_assessor"
    run.mkdir()
    _make_epoch(run, 1, "assessor")
    _make_epoch(run, 5, "assessor")
    _make_epoch(run, 12, "assessor")
    assert m.get_completed_epochs(run) == 12


def test_mixed_layout_gap(tmp_path):
    """Epoch-NNN dirs without adapter_config.json must be skipped."""
    run = tmp_path / "run_mixed"
    run.mkdir()
    _make_epoch(run, 1, "identifier")
    (run / "epoch-002").mkdir()  # incomplete: no adapter_config.json
    _make_epoch(run, 3, "identifier")
    assert m.get_completed_epochs(run) == 3


def test_empty_run(tmp_path):
    run = tmp_path / "run_empty"
    run.mkdir()
    assert m.get_completed_epochs(run) == 0
