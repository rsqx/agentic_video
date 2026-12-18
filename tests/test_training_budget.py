"""Tests for the read-only training-budget audit.

Three things matter here and none of them is "make our numbers match the paper":

* the paper's values are transcribed verbatim, so a reader can check them;
* the learning-rate disagreement is reported as an *open question*, not as a
  target — the paper never says which parameter group its 1e-3 applies to;
* the audit is read-only. A test asserts the config files are byte-identical
  before and after, because an audit that quietly "fixes" a config is exactly
  what the phase-6 instruction forbids.
"""
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from baseline.training.budget import PAPER, audit, compare, describe_run

ROOT = Path(__file__).resolve().parents[1]


def _write_config(tmp_path, *, kind="identifier", name="tmp", **training):
    body = {"training": {"learning_rate": 2e-5, "gradient_accumulation": 4, "epochs": 3,
                         "lora_rank": 16, **training}}
    if kind == "assessor":
        body["assessor"] = {"type": "stub"}
    path = tmp_path / f"train_{kind}_{name}.yaml"
    path.write_text(yaml.safe_dump(body))
    return path


def _write_history(tmp_path, epochs=4, trainable=1234):
    run = tmp_path / "run"
    history = []
    for index in range(1, epochs + 1):
        (run / f"epoch-{index:03d}").mkdir(parents=True)
        history.append({"epoch": index, "loss": 1.0 / index})
    (run / f"epoch-{epochs:03d}" / "training.json").write_text(
        json.dumps({"trainable_parameters": trainable}))
    path = run / "history.json"
    path.write_text(json.dumps(history))
    return path


# --- the paper transcription -------------------------------------------------

def test_paper_identifier_values_are_verbatim():
    identifier = PAPER["identifier"]
    assert identifier["backbone"] == "Qwen2.5-VL-7B"
    assert identifier["optimizer"] == "AdamW"
    assert identifier["epochs"] == 5
    assert identifier["learning_rate"] == 1e-3
    assert identifier["batch_size"] == 4
    assert identifier["lora_rank"] == 16 and identifier["lora_alpha"] == 32
    assert "learning rate of 1x10^-3" in identifier["source"]


def test_paper_assessor_does_not_report_a_learning_rate():
    assessor = PAPER["assessor"]
    assert assessor["learning_rate"] is None
    assert assessor["epochs"] == 10 and assessor["batch_size"] == 8
    assert assessor["lora_rank"] == 16
    assert "not reported" in assessor["source"]


def test_the_paper_does_not_say_which_parameters_the_rate_applies_to():
    assert PAPER["identifier"]["lr_scope"] == "not stated"
    assert PAPER["assessor"]["lr_scope"] == "not stated"


# --- what a run actually is ---------------------------------------------

def test_effective_batch_is_accumulation_times_one_sample_per_step(tmp_path):
    run = describe_run(_write_config(tmp_path, gradient_accumulation=8))
    assert run["batch_size_per_step"] == 1
    assert run["effective_batch"] == 8


def test_recorded_epochs_win_over_the_configured_value(tmp_path):
    config = _write_config(tmp_path, epochs=3)
    run = describe_run(config, history=_write_history(tmp_path, epochs=16, trainable=8978432))
    assert run["epochs_configured"] == 3
    assert run["epochs_recorded"] == 16
    assert run["trainable_parameters"] == 8978432


def test_trainable_modules_name_what_the_optimizer_updates(tmp_path):
    identifier = describe_run(_write_config(tmp_path, kind="identifier", learning_rate=2e-5))
    assert any("language LoRA" in module for module in identifier["trainable_modules"])
    assert "Qwen language backbone" in identifier["frozen_modules"]
    assert "projectors and the quality head" not in identifier["learning_rate_scope"]
    assessor = describe_run(_write_config(tmp_path, kind="assessor", lora_rank=32))
    assert {"spatial_projector", "motion_projector", "quality_head"} <= set(
        assessor["trainable_modules"])
    assert "both projectors and the quality head" in assessor["learning_rate_scope"]


def test_cosine_schedule_records_its_warmup(tmp_path):
    cosine = describe_run(_write_config(tmp_path, name="cosine", lr_schedule="cosine",
                                        warmup_fraction=0.03))
    constant = describe_run(_write_config(tmp_path, name="constant", lr_schedule="constant"))
    assert cosine["warmup_fraction"] == 0.03
    assert constant["warmup_fraction"] is None


def test_missing_training_block_is_an_error(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text(yaml.safe_dump({"agents": {}}))
    with pytest.raises(ValueError, match="no training block"):
        describe_run(path)


# --- comparison names disagreements ------------------------------------

def test_comparison_reports_the_learning_rate_gap_by_factor(tmp_path):
    run = describe_run(_write_config(tmp_path, learning_rate=2e-5))
    rows = {row["field"]: row for row in compare(run)["rows"]}
    assert rows["learning_rate"]["status"] == "differs_by_x0.02"
    assert rows["batch_size"]["status"] == "match"
    assert rows["lora_rank"]["status"] == "match"


def test_fields_the_paper_omits_are_marked_not_guessed(tmp_path):
    run = describe_run(_write_config(tmp_path, kind="assessor"))
    rows = {row["field"]: row for row in compare(run)["rows"]}
    assert rows["learning_rate"]["status"] == "paper_does_not_report"
    assert rows["learning_rate"]["paper"] is None


def test_audit_blocks_on_the_rate_but_changes_nothing(tmp_path):
    config = _write_config(tmp_path, learning_rate=2e-5)
    history = _write_history(tmp_path)
    before = hashlib.sha256(config.read_bytes()).hexdigest()
    report = audit({"identifier": (config, history)})
    assert hashlib.sha256(config.read_bytes()).hexdigest() == before
    assert report["changed_any_configuration"] is False
    assert len(report["blockers"]) == 1
    blocker = report["blockers"][0]
    assert "does not state which parameter group" in blocker
    assert "Do not change it" in blocker


def test_assessor_run_has_no_learning_rate_blocker(tmp_path):
    config = _write_config(tmp_path, kind="assessor", learning_rate=2e-5)
    report = audit({"assessor": (config, _write_history(tmp_path))})
    assert report["blockers"] == []


def test_real_identifier_config_is_audited_as_recorded():
    """The repository's own identifier run: 2e-5 AdamW, effective batch 4, LoRA r16 a32."""
    config = ROOT / "configs/train_identifier_reds236.yaml"
    history = ROOT / "experiments/identifier-qwen-reds236-run1/history.json"
    if not config.is_file() or not history.is_file():
        pytest.skip("identifier run artifacts not present")
    before = hashlib.sha256(config.read_bytes()).hexdigest()
    report = audit({"identifier_reds236": (config, history)})
    run = report["runs"]["identifier_reds236"]
    assert run["learning_rate"] == 2e-5
    assert run["effective_batch"] == 4
    assert run["optimizer"] == "AdamW"
    assert run["trainable_parameters"] and run["trainable_parameters"] > 8_000_000
    assert hashlib.sha256(config.read_bytes()).hexdigest() == before
    assert report["changed_any_configuration"] is False
