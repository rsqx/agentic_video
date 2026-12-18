"""SR and VFI are evaluated by their own protocols, not by resizing GT away."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from baseline.benchmark import geometry_protocols as geometry
from baseline.benchmark import geometry_scoring
from baseline.media import read_media, write_frames

ROOT = Path(__file__).resolve().parents[1]


def _source(tmp_path):
    source = tmp_path / "source"
    frames = [np.full((48, 64, 3), 10 * i + 20, np.uint8) for i in range(16)]
    write_frames(source, frames, 24)
    return source


def _build(tmp_path, **kwargs):
    output = tmp_path / "dataset"
    rows = geometry.prepare([_source(tmp_path)], output, **kwargs)
    return output, {row["kind"]: row for row in rows}


def test_sr_changes_only_the_spatial_axis(tmp_path):
    _, rows = _build(tmp_path, kinds=("sr",))
    row = rows["sr"]
    assert row["input_shape"] != row["shape"]
    assert row["input_frame_count"] == row["frame_count"] == 16
    assert row["input_fps"] == row["fps"] == 24.0
    assert row["scale"] == pytest.approx(row["shape"][1] / row["input_shape"][1])


def test_vfi_changes_only_the_time_axis(tmp_path):
    _, rows = _build(tmp_path, kinds=("vfi",))
    row = rows["vfi"]
    assert row["input_shape"] == row["shape"]
    assert row["input_frame_count"] < row["frame_count"]
    assert row["input_fps"] < row["fps"]
    retained = row["retained_indices"]
    assert retained[0] == 0 and retained[-1] == row["frame_count"] - 1
    assert len(retained) == row["input_frame_count"]


def test_audit_passes_and_detects_a_tampered_row(tmp_path):
    output, _ = _build(tmp_path, kinds=("sr", "vfi"))
    assert geometry.audit_dataset(output)["ready"] is True
    manifest = output / geometry.MANIFEST
    lines = manifest.read_text().splitlines()
    row = json.loads(lines[0])
    row["input_shape"] = list(row["shape"])
    lines[0] = json.dumps(row)
    manifest.write_text("\n".join(lines) + "\n")
    report = geometry.audit_dataset(output)
    assert report["ready"] is False
    assert any("SR input kept the GT spatial size" in error for error in report["errors"])


def test_sr_input_baseline_is_an_explicit_bicubic_upscale():
    frames = [np.zeros((6, 8, 3), np.uint8)]
    gt = [np.zeros((24, 32, 3), np.uint8)]
    aligned, alignment, reference = geometry_scoring.align_input("sr", frames, gt)
    assert aligned[0].shape == gt[0].shape
    assert reference is gt
    assert alignment["mode"] == "bicubic_upscale"
    assert alignment["scale"] == {"width": 4.0, "height": 4.0}


def test_vfi_retained_baseline_scores_only_the_retained_frames():
    frames = [np.zeros((4, 4, 3), np.uint8) for _ in range(6)]
    gt = [np.zeros((4, 4, 3), np.uint8) for _ in range(16)]
    retained = [0, 3, 6, 9, 12, 15]
    aligned, alignment, reference = geometry_scoring.align_input(
        "vfi", frames, gt, retained, baseline="retained")
    assert len(aligned) == len(reference) == 6
    assert alignment["coverage"] == pytest.approx(6 / 16)
    assert alignment["mode"] == "retained_frames_only"


def test_vfi_default_baseline_is_a_deterministic_dense_interpolation():
    """Sparse input on a dense timeline: the baseline must cover every GT frame."""
    frames = [np.full((4, 4, 3), 10, np.uint8), np.full((4, 4, 3), 30, np.uint8)]
    gt = [np.zeros((4, 4, 3), np.uint8) for _ in range(5)]
    retained = [0, 4]
    dense, alignment, reference = geometry_scoring.align_input(
        "vfi", frames, gt, retained)
    assert len(dense) == len(reference) == 5
    assert alignment["mode"] == "linear_interpolation"
    assert alignment["interpolated_frames"] == 3
    assert alignment["coverage"] == 1.0
    assert int(dense[2][0, 0, 0]) == 20


def test_batch_builder_takes_geometry_cases_from_an_audited_dataset(tmp_path):
    from baseline.benchmark import system as system_suite

    output, _ = _build(tmp_path, kinds=("sr", "vfi"))
    cases = system_suite.build_cases(
        {"dataset": {"geometry_manifest": str(output / geometry.MANIFEST)}},
        tmp_path / "case_output")
    by_kind = {case["geometry_spec"]["kind"]: case for case in cases}
    assert set(by_kind) == {"sr", "vfi"}
    assert by_kind["sr"]["same_resolution"] is False
    assert by_kind["sr"]["same_fps"] is True
    assert by_kind["vfi"]["same_fps"] is False
    assert by_kind["vfi"]["same_resolution"] is True
    for case in cases:
        assert Path(case["input"]).is_dir() and Path(case["gt"]).is_dir()


def _cli(*args):
    import subprocess
    import sys
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts/data/prepare_geometry_dataset.py"), *args],
        capture_output=True, text=True, cwd=ROOT)


def test_audit_rejects_fields_that_contradict_each_other(tmp_path):
    output, _ = _build(tmp_path, kinds=("vfi",))
    manifest = output / geometry.MANIFEST
    lines = manifest.read_text().splitlines()
    row = json.loads(lines[0])
    row["input_fps"] = row["fps"]          # a VFI row claiming no time change
    lines[0] = json.dumps(row)
    manifest.write_text("\n".join(lines) + "\n")
    report = geometry.audit_dataset(output)
    assert report["ready"] is False
    assert any("VFI input FPS" in error for error in report["errors"])


def test_audit_detects_pixels_that_were_replaced(tmp_path):
    output, rows = _build(tmp_path, kinds=("sr",))
    row = rows["sr"]
    frames, _ = read_media(output / row["degraded_path"])
    for index, frame in enumerate(frames):
        cv2.imwrite(str(output / row["degraded_path"] / f"{index:06d}.png"),
                    np.zeros_like(frame))
    report = geometry.audit_dataset(output)
    assert report["ready"] is False
    assert any("input pixels do not match" in error for error in report["errors"])


def test_audit_reports_bad_types_instead_of_raising(tmp_path):
    """A hand-edited manifest must produce findings, not a TypeError."""
    output, _ = _build(tmp_path, kinds=("sr",))
    manifest = output / geometry.MANIFEST
    lines = manifest.read_text().splitlines()
    row = json.loads(lines[0])
    row["operations"] = None
    row["frame_count"] = "sixteen"
    lines[0] = json.dumps(row)
    manifest.write_text("\n".join(lines) + "\n")
    report = geometry.audit_dataset(output)          # must not raise
    assert report["ready"] is False
    assert report["errors"]


def test_audit_rejects_a_row_that_is_not_an_object(tmp_path):
    output, _ = _build(tmp_path, kinds=("sr",))
    manifest = output / geometry.MANIFEST
    lines = manifest.read_text().splitlines()
    lines[0] = json.dumps(["not", "an", "object"])
    manifest.write_text("\n".join(lines) + "\n")
    report = geometry.audit_dataset(output)
    assert report["ready"] is False
    assert any("not a JSON object" in error for error in report["errors"])


def test_preflight_routes_a_geometry_manifest(tmp_path):
    """Preflight must know the third dataset source instead of globbing an empty pattern."""
    from baseline.benchmark import protocol as protocol_module

    output, _ = _build(tmp_path, kinds=("sr",))
    findings = []
    result = protocol_module._check_system(
        {"pipeline_config": str(ROOT / "configs/baseline_p0.yaml"),
         "dataset": {"geometry_manifest": str(output / geometry.MANIFEST)}},
        findings)
    errors = [item for item in findings if item["severity"] == "error"]
    assert not any("Unacceptable pattern" in str(item) for item in errors)
    assert not any(item["code"] in ("no_gt_sources", "no_dataset_source")
                   for item in errors)
    assert result["gt_dataset"]["protocol_version"] == "gt_geometry_v1"
    assert result["gt_dataset"]["selected_cases"] >= 1


def test_build_cases_refuses_conflicting_dataset_sources(tmp_path):
    from baseline.benchmark import system as system_suite
    from baseline.benchmark.protocol import ProtocolError

    with pytest.raises(ProtocolError, match="conflicting"):
        system_suite.build_cases(
            {"dataset": {"manifest": "a.jsonl", "geometry_manifest": "b.jsonl"}},
            tmp_path / "cases")


def test_prepare_refuses_colliding_source_names_and_impossible_requests(tmp_path):
    source = _source(tmp_path)
    twin = tmp_path / "twin" / "source"
    write_frames(twin, [np.zeros((48, 64, 3), np.uint8) for _ in range(16)], 24)
    with pytest.raises(geometry.GeometryProtocolError, match="duplicate source names"):
        geometry.prepare([source, twin], tmp_path / "ds", kinds=("sr",), frames=16)
    with pytest.raises(geometry.GeometryProtocolError, match="frames"):
        geometry.prepare([source], tmp_path / "ds2", kinds=("sr",), frames=1)
    with pytest.raises(geometry.GeometryProtocolError, match="kinds"):
        geometry.prepare([source], tmp_path / "ds3", kinds=())


def test_verify_cli_returns_zero_on_a_clean_dataset(tmp_path):
    output, _ = _build(tmp_path, kinds=("sr",))
    result = _cli("--verify", "--dataset", str(output))
    assert result.returncode == 0
    assert '"ready": true' in result.stdout


def test_verify_cli_exits_two_on_a_broken_dataset(tmp_path):
    output, _ = _build(tmp_path, kinds=("sr",))
    manifest = output / geometry.MANIFEST
    lines = manifest.read_text().splitlines()
    row = json.loads(lines[0])
    row["scale"] = 99.0
    lines[0] = json.dumps(row)
    manifest.write_text("\n".join(lines) + "\n")
    result = _cli("--verify", "--dataset", str(output))
    assert result.returncode == 2
    assert '"ready": false' in result.stdout


def test_score_case_is_blocked_while_the_audit_fails(tmp_path):
    output, rows = _build(tmp_path, kinds=("sr",))
    manifest = output / geometry.MANIFEST
    lines = manifest.read_text().splitlines()
    row = json.loads(lines[0])
    row["shape"] = [16, 16, 3]
    lines[0] = json.dumps(row)
    manifest.write_text("\n".join(lines) + "\n")
    result = _cli("--verify", "--dataset", str(output),
                  "--score-case", rows["sr"]["case_id"],
                  "--output-frames", str(tmp_path / "nowhere"))
    assert result.returncode == 2
    assert "refusing to score" in result.stderr


def test_output_must_return_to_the_target_geometry(tmp_path, monkeypatch):
    output, rows = _build(tmp_path, kinds=("sr",))
    row = rows["sr"]
    calls = []
    monkeypatch.setattr(geometry_scoring, "_evaluate",
                        lambda frames, reference, *, device: calls.append(len(frames))
                        or {"metrics": {"psnr": 1.0}})
    good = tmp_path / "good"
    frames, _ = read_media(output / row["degraded_path"])
    target_h, target_w = row["shape"][:2]
    restored = [cv2.resize(frame, (target_w, target_h),
                           interpolation=cv2.INTER_CUBIC) for frame in frames]
    write_frames(good, restored, 24)
    scored = geometry_scoring.score_geometry_pair(
        output / row["degraded_path"], good, output / row["gt_path"],
        geometry={"kind": "sr", "retained_indices": row["retained_indices"]},
        device="cpu", seed=0)
    assert scored["input_alignment"]["mode"] == "bicubic_upscale"
    assert scored["output_alignment"]["mode"] == "strict"
    assert calls == [16, 16]

    bad = tmp_path / "bad"
    write_frames(bad, frames, 24)
    with pytest.raises(ValueError, match="target geometry"):
        geometry_scoring.score_geometry_pair(
            output / row["degraded_path"], bad, output / row["gt_path"],
            geometry={"kind": "sr"}, device="cpu", seed=0)
