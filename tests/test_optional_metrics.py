"""Optional metric configuration: explicit variant, direction, and weight handling.

TOPIQ is not one metric. pyiqa registers ten variants that differ in backbone,
training set and reference requirement, so a request must name the variant. The
registry and the pre-flight checks are what make that non-negotiable, and these
tests pin the behaviour without needing the multi-hundred-megabyte checkpoints:
the weight lookup is redirected at a temporary directory.
"""
import pytest

from baseline import iqa
from baseline import evaluation as E


def provision(tmp_path, monkeypatch, *names):
    """Point pyiqa's weight lookup at a scratch dir populated with stubs."""
    monkeypatch.setenv("PYIQA_MODEL_PATH", str(tmp_path))
    monkeypatch.delenv("TORCH_HOME", raising=False)
    for name in names:
        (tmp_path / iqa.OPTIONAL_METRICS[name]["weights"]).write_bytes(b"")


def test_every_registered_variant_is_fully_specified():
    for name, spec in iqa.OPTIONAL_METRICS.items():
        for field in ("pyiqa_name", "kind", "direction", "paper", "weights"):
            assert spec.get(field), f"{name} is missing {field}"
        assert spec["kind"] in ("no_reference", "full_reference")
        assert spec["direction"] in ("higher", "lower")
    # The pyiqa name is what pyiqa.create_metric is given; it must be the variant.
    assert iqa.OPTIONAL_METRICS["topiq_nr"]["pyiqa_name"] == "topiq_nr"
    assert iqa.OPTIONAL_METRICS["topiq_fr"]["kind"] == "full_reference"


def test_generic_topiq_is_rejected_as_ambiguous():
    with pytest.raises(ValueError, match="Unknown metric"):
        iqa.metric_spec("topiq")


def test_missing_weights_fail_loudly_and_name_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("PYIQA_MODEL_PATH", str(tmp_path))
    with pytest.raises(iqa.MissingWeightsError, match="topiq_nr.pth"):
        iqa.metric_spec("topiq_nr")
    assert iqa.weights_present("topiq_nr") is False


def test_present_weights_make_the_spec_available(tmp_path, monkeypatch):
    provision(tmp_path, monkeypatch, "topiq_nr")
    assert iqa.weights_present("topiq_nr") is True
    assert iqa.metric_spec("topiq_nr")["direction"] == "higher"


def test_no_reference_mode_scored_no_reference_metrics_only():
    assert set(E.metrics_for(False)) == set(E.NO_REFERENCE)
    assert set(E.metrics_for(True)) == set(E.METRICS)


def test_no_reference_run_drops_a_full_reference_extra_even_without_weights(tmp_path, monkeypatch):
    """A mixed manifest must not fail because some rows have no reference.

    The metric is not scored in this mode at all, so its checkpoint being absent
    is irrelevant; it degrades to ``not_applicable`` with the built-in FR metrics.
    """
    monkeypatch.setenv("PYIQA_MODEL_PATH", str(tmp_path))
    names = E.metrics_for(False, ("topiq_fr",))
    assert "topiq_fr" not in names
    assert "psnr" not in names
    # ...but a no-reference extra that *would* be scored still needs its weights.
    with pytest.raises(iqa.MissingWeightsError):
        E.metrics_for(False, ("topiq_nr",))


def test_full_reference_run_requires_the_full_reference_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("PYIQA_MODEL_PATH", str(tmp_path))
    with pytest.raises(iqa.MissingWeightsError, match="topiq_fr.pth"):
        E.metrics_for(True, ("topiq_fr",))


def test_unknown_extra_is_an_error_in_every_mode():
    for present in (False, True):
        with pytest.raises(ValueError, match="Unknown metric"):
            E.metrics_for(present, ("topiq",))


def test_extra_metrics_get_a_key_in_every_frame_row(monkeypatch):
    """Schema stability: a requested extra appears even where it was skipped."""
    monkeypatch.setattr(E, "validate_frames", lambda *a, **k: None)
    monkeypatch.setattr(E, "IQAMetrics", lambda *a, **k: _Recorder())
    monkeypatch.setattr(E, "metric_spec", lambda name: iqa.OPTIONAL_METRICS[name])
    frames = [_Frame() for _ in range(2)]
    out = E.evaluate_frames(frames, extra_metrics=("topiq_fr",))
    assert "topiq_fr" in out["metrics"]
    assert out["metrics"]["topiq_fr"] is None
    assert out["metric_denominators"]["topiq_fr"] == 0
    assert out["not_applicable"].count("topiq_fr") == 1
    for row in out["per_frame"]:
        assert row["metric_status"]["topiq_fr"] == E.STATUS_NOT_APPLICABLE


class _Frame:
    shape = (4, 4, 3)


class _Recorder:
    def score(self, name, frame, reference=None):
        return 1.0
