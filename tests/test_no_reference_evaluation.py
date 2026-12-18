"""No-reference evaluation: optional GT, explicit not-applicable, correct denominators.

The invariant this file protects is that a missing reference can never be
silently scored. A no-reference case must not produce zeros, must not compare
the input against itself, and must not be pooled into a full-reference mean.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from baseline.evaluation import (evaluate_frames, METRICS, FULL_REFERENCE, NO_REFERENCE,
                                 STATUS_NOT_APPLICABLE, STATUS_OK)
from baseline.experiments import aggregate, load_manifest


class Score:
    """Deterministic stand-in scorer that records which frames it saw."""

    def __init__(self):
        self.calls = []

    def score(self, name, frame, reference=None):
        self.calls.append((name, frame.shape, None if reference is None else reference.shape))
        base = {"psnr": 30.0, "ssim": 0.9, "lpips": 0.1,
                "maniqa": 0.5, "clipiqa": 0.6, "musiq": 60.0}[name]
        return base if reference is None else base + 1.0


@pytest.fixture
def frames():
    rng = np.random.default_rng(7)
    return [rng.integers(0, 256, (32, 48, 3), dtype=np.uint8) for _ in range(4)]


# --- evaluate_frames without a reference -----------------------------------


def test_no_reference_computes_only_no_reference_metrics(frames):
    scorer = Score()
    result = evaluate_frames(frames, None, scorer=scorer)
    assert set(result["metrics_computed"]) == set(NO_REFERENCE)
    assert set(result["not_applicable"]) == set(FULL_REFERENCE)
    assert result["reference"] == "absent"
    # Never asked the scorer for a full-reference metric, and never passed a
    # frame as its own reference.
    assert {name for name, _, ref in scorer.calls} == set(NO_REFERENCE)
    assert all(ref is None for _, _, ref in scorer.calls)


def test_no_reference_marks_full_reference_metrics_not_applicable_not_zero(frames):
    result = evaluate_frames(frames, None, scorer=Score())
    for metric in FULL_REFERENCE:
        assert result["metrics"][metric] is None
        assert result["metrics"][metric] != 0
        assert result["metric_denominators"][metric] == 0
    for metric in NO_REFERENCE:
        assert isinstance(result["metrics"][metric], float)
        assert result["metric_denominators"][metric] == len(frames)
    for row in result["per_frame"]:
        for metric in FULL_REFERENCE:
            assert row[metric] is None
            assert row["metric_status"][metric] == STATUS_NOT_APPLICABLE
            # A zero here would be indistinguishable from a real, terrible score.
            assert row[metric] != 0
        for metric in NO_REFERENCE:
            assert row["metric_status"][metric] == STATUS_OK


def test_no_reference_ignores_alignment_and_frame_count(frames):
    """Without a reference there is nothing to align to or to count against."""
    scorer = Score()
    evaluate_frames(frames[:2], None, scorer=scorer, alignment="resize_output_to_gt")
    evaluate_frames(frames[:2], None, scorer=scorer)
    assert len({(n, r) for n, _, r in scorer.calls}) == len(set(NO_REFERENCE))


def test_output_is_strict_json_in_no_reference_mode(frames):
    json.dumps(evaluate_frames(frames, None, scorer=Score()), allow_nan=False)


# --- full-reference behaviour is unchanged ---------------------------------


def test_reference_mode_still_requires_strict_alignment(frames):
    small = [f[::2, ::2].copy() for f in frames]
    with pytest.raises(ValueError, match="resolution mismatch"):
        evaluate_frames(small, frames, scorer=Score())
    with pytest.raises(ValueError, match="frame count"):
        evaluate_frames(frames, frames[:-1], scorer=Score())


def test_reference_mode_still_reports_every_metric(frames):
    result = evaluate_frames(frames, frames, scorer=Score())
    assert result["reference"] == "present"
    assert set(result["metrics_computed"]) == set(METRICS)
    assert result["not_applicable"] == []
    for metric in METRICS:
        assert result["metrics"][metric] is not None


def test_perfect_psnr_is_distinguishable_from_not_applicable(frames):
    class Perfect(Score):
        def score(self, name, frame, reference=None):
            return math.inf if name == "psnr" else super().score(name, frame, reference)
    full = evaluate_frames(frames, frames, scorer=Perfect())
    absent = evaluate_frames(frames, None, scorer=Score())
    assert full["metrics"]["psnr"] is None and absent["metrics"]["psnr"] is None
    # Same null value, different meaning: "perfect" vs "not computed".
    assert full["per_frame"][0]["metric_status"]["psnr"] == "perfect"
    assert absent["per_frame"][0]["metric_status"]["psnr"] == STATUS_NOT_APPLICABLE
    assert full["psnr_infinite"] is True and absent["psnr_infinite"] is False


# --- aggregate over a mixed manifest ---------------------------------------


def _row(name, *, mode, status="complete", psnr=None, maniqa=0.5):
    metrics = {"maniqa": maniqa, "clipiqa": 0.6, "musiq": 60.0,
               "psnr": psnr, "ssim": None, "lpips": None}
    return {"id": name, "variant": "reflection", "status": status,
            "output_metrics": {"reference": mode, "metrics": metrics,
                               "not_applicable": sorted(FULL_REFERENCE) if mode == "absent" else []}}


def test_mixed_manifest_keeps_separate_denominators():
    rows = [_row("a", mode="present", psnr=20.0),
            _row("b", mode="present", psnr=30.0),
            _row("c", mode="absent"),
            _row("d", mode="absent")]
    report = aggregate(rows)["variants"]["reflection"]
    # Pooled PSNR averages only the two rows that have a reference.
    assert report["metric_valid_videos"]["psnr"] == 2
    assert report["metrics"]["psnr"] == pytest.approx(25.0)
    # No-reference rows are a separate mode with their own attempt count.
    modes = report["by_reference_mode"]
    assert modes["present"]["attempted"] == 2 and modes["absent"]["attempted"] == 2
    assert modes["absent"]["metric_valid_videos"]["psnr"] == 0
    assert modes["absent"]["metrics"]["psnr"] is None
    assert modes["absent"]["metrics"]["maniqa"] == pytest.approx(0.5)


def test_no_reference_means_are_not_polluted_by_full_reference_rows():
    rows = [_row("a", mode="present", psnr=20.0, maniqa=0.9),
            _row("b", mode="absent", maniqa=0.3)]
    modes = aggregate(rows)["variants"]["reflection"]["by_reference_mode"]
    assert modes["absent"]["metrics"]["maniqa"] == pytest.approx(0.3)
    assert modes["present"]["metrics"]["maniqa"] == pytest.approx(0.9)


def test_three_success_states_are_recorded_separately():
    """Inference ran, the task finished, and metrics were computed are distinct."""
    rows = [_row("ok", mode="present", psnr=20.0),
            _row("no_metrics", mode="present", psnr=None, status="incomplete")]
    rows[1]["output_metrics"] = None
    rows[1]["metrics_error"] = "RuntimeError: boom"
    mode = aggregate(rows)["variants"]["reflection"]["by_reference_mode"]["present"]
    assert mode["inference_succeeded"] == 2   # both pipelines produced output
    assert mode["tasks_completed"] == 1       # only one finished
    assert mode["metrics_computed"] == 1      # only one has usable metrics


# --- manifest ------------------------------------------------------------------


def _manifest(tmp_path, rows):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"cases": rows}))
    return path


def test_manifest_accepts_a_case_without_gt(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"stub")
    rows = load_manifest(_manifest(tmp_path, [{"id": "real", "input": "clip.mp4"}]))
    assert rows[0]["gt"] is None
    assert rows[0]["input"] == str(clip.resolve())


def test_manifest_accepts_explicit_null_gt(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"stub")
    rows = load_manifest(_manifest(tmp_path, [{"id": "real", "input": "clip.mp4", "gt": None}]))
    assert rows[0]["gt"] is None


def test_manifest_still_rejects_a_missing_reference_path(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"stub")
    with pytest.raises(FileNotFoundError):
        load_manifest(_manifest(tmp_path, [{"id": "c", "input": "clip.mp4", "gt": "absent.mp4"}]))


def test_manifest_rejects_non_string_gt(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"stub")
    with pytest.raises(ValueError, match="gt must be"):
        load_manifest(_manifest(tmp_path, [{"id": "c", "input": "clip.mp4", "gt": 0}]))


def test_manifest_still_requires_input(tmp_path):
    with pytest.raises(ValueError, match="requires input"):
        load_manifest(_manifest(tmp_path, [{"id": "c"}]))
