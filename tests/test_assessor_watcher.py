"""CPU-only tests for the assessor watcher's convergence judgement.

The watcher decides whether to extend a run by looking at the per-epoch
validation history. Two things must hold: a run that is still descending is
never called converged, and a mixed validation set is judged on the corpus
the trainer actually selects checkpoints on.
"""
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WATCHER = ROOT / "scripts/gpu/gpu_watch_launch_assessor.py"


@pytest.fixture(scope="module")
def watcher():
    spec = importlib.util.spec_from_file_location("assessor_watcher", WATCHER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def history(run_dir, entries, selection_dataset=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "history.json").write_text(json.dumps(entries))
    if selection_dataset is not None:
        (run_dir / "config.yaml").write_text(
            yaml.safe_dump({"training": {"selection_dataset": selection_dataset}}))
    return run_dir


def val(mae, by_dataset=None):
    entry = {"validation": {"mos_mae": mae}}
    if by_dataset:
        entry["validation"]["by_dataset"] = {
            name: {"mos_mae": value} for name, value in by_dataset.items()}
    return entry


def test_metrics_prefer_the_selection_corpus(watcher, tmp_path):
    """Pooled MAE would hide a plateau on the corpus the run selects on."""
    run = history(tmp_path / "run", [
        val(10.0, {"FineVD": 9.0, "LSVQ": 11.0}),
        val(9.5, {"FineVD": 8.5, "LSVQ": 11.2}),
    ], selection_dataset="FineVD")
    assert watcher.load_epoch_metrics(run) == [9.0, 8.5]
    assert watcher.load_epoch_metrics(run, "LSVQ") == [11.0, 11.2]
    assert watcher.load_epoch_metrics(run, "KoNViD") == [10.0, 9.5]


def test_metrics_fall_back_to_pooled_then_train_loss(watcher, tmp_path):
    run = history(tmp_path / "run", [val(10.0), {"train": {"loss": 0.7}}])
    assert watcher.load_epoch_metrics(run) == [10.0, 0.7]


def test_epoch_noise_ignores_the_early_drop(watcher):
    """A single large early improvement must not inflate the jitter estimate."""
    assert watcher.epoch_noise([20.0, 10.0, 9.98, 10.0, 9.98]) == pytest.approx(0.02)
    assert watcher.epoch_noise([10.0, 9.0]) == 0.0


def test_still_descending_run_is_not_converged(watcher, tmp_path):
    run = history(tmp_path / "run", [val(m) for m in (10.0, 9.5, 9.0)])
    converged, reason, metrics = watcher.convergence_report(run, 2, 0.05)
    assert not converged
    assert "still improving" in reason
    assert metrics == [10.0, 9.5, 9.0]


def test_plateau_is_converged(watcher, tmp_path):
    run = history(tmp_path / "run", [val(m) for m in (10.0, 9.0, 9.0, 9.01)])
    converged, reason, _ = watcher.convergence_report(run, 2, 0.05)
    assert converged
    assert "plateau" in reason


def test_noise_factor_raises_the_bar_for_a_noisy_metric(watcher, tmp_path):
    """Jitter of ~0.03 makes a 0.08 improvement noise, not progress.

    This is the situation the 1016-sample FineVD validation set produces: the
    metric wanders by hundredths between epochs, so a fixed 0.05 threshold
    would call a genuine slow descent a plateau and stop the run early.
    """
    metrics = [10.0, 9.5, 9.30, 9.33, 9.30, 9.28, 9.25]
    run = history(tmp_path / "run", [val(m) for m in metrics])
    assert watcher.epoch_noise(metrics) == pytest.approx(0.03)
    strict, _, _ = watcher.convergence_report(run, 3, 0.05)
    assert not strict, "0.08 > 0.05 counts as improvement without the noise term"
    converged, reason, _ = watcher.convergence_report(run, 3, 0.05, noise_factor=3.0)
    assert converged
    assert "epoch noise" in reason


def test_too_short_history_is_never_converged(watcher, tmp_path):
    run = history(tmp_path / "run", [val(10.0)])
    converged, reason, _ = watcher.convergence_report(run, 2, 0.05)
    assert not converged
    assert "need more than" in reason


def test_missing_history_is_never_converged(watcher, tmp_path):
    converged, reason, metrics = watcher.convergence_report(tmp_path / "absent", 2, 0.05)
    assert not converged and metrics == []


# --- job bookkeeping -------------------------------------------------------


def test_freshly_started_job_has_step_and_procs(watcher, tmp_path):
    """A new (non-adopted) job must be launchable.

    ``launch()`` writes its config variant as ``step{job.step}-{suffix}.yaml``
    and the tuning ladder reads ``job.procs``; both used to be created only in
    the ``--adopt-existing`` branch, so the first job the watcher started for
    itself crashed with AttributeError at the moment a card finally freed up.
    """
    card = {"index": 0, "uuid": "GPU-test", "mem_total": 49140}
    job = watcher.Job(card, ROOT / "configs/train_assessor_finevd_run4_cosine.yaml",
                      tmp_path / "out", epochs=5, monitor_dir=tmp_path / "mon")
    assert job.step == 0
    assert job.procs == []
    assert job.epochs == 5
    summary = job.summary()
    assert summary["step"] == 0 and summary["pids"] == []
    assert "step" in summary


def test_job_reads_the_epoch_target_from_the_config(watcher, tmp_path):
    """With no explicit target the config's ``epochs`` becomes the target."""
    card = {"index": 0, "uuid": "GPU-test", "mem_total": 49140}
    job = watcher.Job(card, ROOT / "configs/train_assessor_finevd_run4_cosine.yaml",
                      tmp_path / "out", epochs=None, monitor_dir=tmp_path / "mon")
    assert job.epochs == 30


# --- cache readiness -------------------------------------------------------


def manifests(tmp_path, root_cache, *, lsvq_cache=None):
    """One cached corpus plus a second that opts out or brings its own root."""
    cache = tmp_path / "finevd-cache"
    cache.mkdir(exist_ok=True)
    (cache / "a.pt").write_bytes(b"")
    train = tmp_path / "train.jsonl"
    train.write_text(json.dumps({"video": str(tmp_path / "a.mp4"), "mos": 50.0}) + "\n")
    val_rows = [{"video": str(tmp_path / "a.mp4"), "mos": 50.0, "dataset": "FineVD"}]
    if lsvq_cache is None:
        val_rows.append({"video": str(tmp_path / "b.mp4"), "mos": 50.0,
                         "dataset": "LSVQ", "cache": False})
    else:
        val_rows.append({"video": str(tmp_path / "b.mp4"), "mos": 50.0,
                         "dataset": "LSVQ", "cache_dir": str(lsvq_cache)})
    val = tmp_path / "val.jsonl"
    val.write_text("".join(json.dumps(row) + "\n" for row in val_rows))
    return {"training": {"cache_dir": str(cache), "train_manifest": str(train),
                         "val_manifest": str(val)}}


def test_cache_status_ignores_rows_that_opted_out(watcher, tmp_path):
    """An uncached corpus in the val manifest must not block the launch."""
    ok, message = watcher.cache_status(manifests(tmp_path, None))
    assert ok, message
    assert "1 rows opted out" in message


def test_cache_status_checks_a_row_specific_root(watcher, tmp_path):
    own = tmp_path / "lsvq-cache"
    own.mkdir()
    ok, message = watcher.cache_status(manifests(tmp_path, None, lsvq_cache=own))
    assert not ok and "2/3 entries" in message, message
    (own / "b.pt").write_bytes(b"")
    ok, message = watcher.cache_status(manifests(tmp_path, None, lsvq_cache=own))
    assert ok, message
    assert str(own) in message
