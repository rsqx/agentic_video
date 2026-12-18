"""CPU acceptance for the independent ``gt_composite_v1`` dataset pipeline.

These tests build a tiny synthetic corpus on disk, then check the properties
that decide whether a reported system number means anything:

* the split is fixed from the seed *before* a frame exists, and the audit
  re-derives it instead of trusting the stored files;
* the same seed reproduces the same pixels, a different seed changes them;
* GT is the clean source, untouched, and aligned with the degraded input;
* leakage by source id, by content hash (renamed copy) and by combination is
  detected;
* a corrupted case or source is rejected, not silently accepted;
* resume neither regenerates nor double-counts;
* ``input_quality`` is the input-vs-GT PSNR, never an output PSNR;
* single/double/triple case counts are balanced per source.

Everything runs on CPU with no model weights and no network access.
"""
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import zlib

import numpy as np
import pytest

from baseline.benchmark import gt_dataset as gd
from baseline.data.degradations import PARAMETERS, synthesize_video
from baseline.data.identifier import source_digest
from baseline.media import read_media, write_frames

FRAMES, FPS = 6, 12.0
HEIGHT, WIDTH = 24, 32
SEED = 7
COUNTS = {"train": 2, "val": 1, "test_seen_combo": 1, "test_unseen_combo": 1}
SOURCE_NAMES = ["alpha", "bravo", "charlie", "delta", "echo"]

REQUIRED_FIELDS = {
    "case_id", "source_id", "source_path", "source_sha256", "gt_path", "degraded_path",
    "split", "frame_count", "fps", "height", "width", "operations", "combo_set",
    "combo_sequence", "severity", "seed", "retained_indices", "protocol_version",
    "has_gt", "parameters",
}


# --- helpers ---------------------------------------------------------------


def make_frames(name, count=FRAMES):
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    return [rng.integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8) for _ in range(count)]


def make_source(root, name):
    path = Path(root) / name
    write_frames(path, make_frames(name), FPS)
    return {"source_id": name, "video": str(path), "source_sha256": source_digest(path)}


def make_sources(root, names=None):
    return [make_source(root, name) for name in (names or SOURCE_NAMES)]


def read_manifest(root):
    return gd.load_manifest(Path(root) / gd.MANIFEST)


def write_manifest(root, rows):
    (Path(root) / gd.MANIFEST).write_text(
        "".join(json.dumps(row) + "\n" for row in rows))


def audit(root, *, verify_pixels=False, verify_sources=False):
    return gd.audit_dataset(root, verify_pixels=verify_pixels, verify_sources=verify_sources)


def rows_for(rows, cell):
    return [row for row in rows if row["split"] == cell]


def digest_map(rows):
    return {row["case_id"]: (row["gt_sha256"], row["input_sha256"],
                             tuple(row["operations"])) for row in rows}


def make_sources_for_rows(rows):
    seen = {}
    for row in rows:
        seen.setdefault(row["source_id"], {"source_id": row["source_id"],
                                           "video": row["source_path"],
                                           "source_sha256": row["source_sha256"]})
    return list(seen.values())


def prepare(root, sources, **overrides):
    options = dict(sources=sources, output=root, counts=COUNTS, frames=FRAMES, fps=FPS,
                   combo_sizes=(2, 3), severities=("medium",), seed=SEED, identity="set")
    options.update(overrides)
    return gd.prepare(**options)


# --- fixtures --------------------------------------------------------------


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    return make_sources(tmp_path_factory.mktemp("gtc-sources"))


@pytest.fixture(scope="module")
def dataset(corpus, tmp_path_factory):
    root = tmp_path_factory.mktemp("gtc-run") / "dataset"
    summary = prepare(root, corpus)
    assert summary["ready"], summary["errors"]
    return {"path": root, "summary": summary, "rows": read_manifest(root),
            "sources": corpus}


@pytest.fixture
def cloned(dataset, tmp_path):
    target = tmp_path / "clone"
    shutil.copytree(dataset["path"], target)
    return target


# --- manifest and storage --------------------------------------------------


def test_manifest_rows_have_every_required_field(dataset):
    rows = dataset["rows"]
    assert rows
    for row in rows:
        assert REQUIRED_FIELDS <= set(row), sorted(REQUIRED_FIELDS - set(row))
        assert row["protocol_version"] == "gt_composite_v1"
        assert row["has_gt"] is True
        assert row["frame_count"] == FRAMES
        assert math.isclose(row["fps"], FPS)
        assert (row["height"], row["width"]) == (HEIGHT, WIDTH)
        assert row["retained_indices"] == list(range(FRAMES))
        # The combination was applied in one concrete order; both views are stored.
        assert sorted(row["operations"]) == sorted(row["combo_set"])
        assert row["combo_sequence"] == row["operations"]


def test_protocol_excludes_resize_and_retiming_and_jpeg(dataset):
    protocol = json.loads((dataset["path"] / gd.PROTOCOL).read_text())
    assert set(protocol["operations"]) == set(gd.ALLOWED_OPERATIONS)
    assert "low resolution" in protocol["excluded_operations"]
    assert "low frame rate" in protocol["excluded_operations"]
    assert protocol["storage"]["jpeg"] is False
    assert protocol["same_resolution"] is True and protocol["same_fps"] is True
    assert protocol["frame_metrics"]["input_side_only"] is True


def test_every_stored_frame_is_lossless_png(dataset):
    suffixes = {path.suffix.lower() for path in (dataset["path"] / "cases").rglob("*")
                if path.is_file()}
    assert ".jpg" not in suffixes and ".jpeg" not in suffixes
    assert ".png" in suffixes


# --- GT is the clean source, aligned --------------------------------------


def test_gt_pixels_are_the_clean_source_and_aligned_with_input(dataset):
    for row in dataset["rows"]:
        gt, gt_fps = read_media(dataset["path"] / row["gt_path"])
        degraded, input_fps = read_media(dataset["path"] / row["degraded_path"])
        source, _fps = read_media(row["source_path"], fps=row["fps"])
        trimmed = [frame[:row["height"], :row["width"]] for frame in source[:row["frame_count"]]]
        assert len(gt) == len(degraded) == row["frame_count"]
        assert gt_fps == input_fps == row["fps"]
        assert gt[0].shape == degraded[0].shape == trimmed[0].shape
        assert all(np.array_equal(a, b) for a, b in zip(gt, trimmed)), row["case_id"]
        # The degraded input must actually differ from GT.
        assert any(not np.array_equal(a, b) for a, b in zip(gt, degraded)), row["case_id"]
        assert row["gt_sha256"] != row["input_sha256"]


def test_input_quality_is_input_vs_gt_not_an_output_score(dataset):
    checked = 0
    for row in dataset["rows"]:
        quality = row["input_quality"]
        assert "psnr" in quality and "output_psnr" not in quality
        assert row.get("output_quality") is None
        gt, _ = read_media(dataset["path"] / row["gt_path"])
        degraded, _ = read_media(dataset["path"] / row["degraded_path"])
        errors = [((a[:, :, ::-1].astype(np.float64) / 255)
                   - (b[:, :, ::-1].astype(np.float64) / 255)) ** 2 for a, b in zip(gt, degraded)]
        mse = float(np.mean([value.mean() for value in errors]))
        expected = 10 * math.log10(1.0 / mse) if mse else 80.0
        assert quality["psnr"] == pytest.approx(expected, abs=0.1), row["case_id"]
        assert quality["psnr"] < gd.PSNR_LOSS_WARNING_DB
        checked += 1
    assert checked == len(dataset["rows"])


# --- parameters ------------------------------------------------------------


def test_parameters_match_the_medium_severity_table(dataset):
    from baseline.agents.identifier import LEVELS
    rank = LEVELS.index("medium")
    names = {"noise": "noise_sigma", "compression": "h264_crf", "blur": "gaussian_sigma",
             "dark": "light_multiplier", "rain": "rain_density", "haze": "haze_opacity"}
    for row in dataset["rows"]:
        assert set(row["parameters"]) == set(row["operations"])
        for operation, entry in row["parameters"].items():
            assert entry == {"parameter": names[operation],
                             "value": PARAMETERS[names[operation]][rank],
                             "severity": "medium"}


# --- determinism -----------------------------------------------------------


def test_plan_is_identical_for_the_same_seed_and_differs_for_another(corpus):
    first, split_a, combos_a = gd.plan_dataset(corpus, seed=SEED, counts=COUNTS,
                                               frames=FRAMES, fps=FPS)
    second, split_b, combos_b = gd.plan_dataset(corpus, seed=SEED, counts=COUNTS,
                                                frames=FRAMES, fps=FPS)
    assert first == second and split_a == split_b and combos_a == combos_b

    other, split_c, combos_c = gd.plan_dataset(corpus, seed=SEED + 1, counts=COUNTS,
                                               frames=FRAMES, fps=FPS)
    assert [case["case_id"] for case in first] != [case["case_id"] for case in other] \
        or [case["operations"] for case in first] != [case["operations"] for case in other]
    assert combos_a["unseen_combinations"] != combos_c["unseen_combinations"]
    # Same source and combination, different seed: a different pixel realization.
    shared = {(case["source_sha256"], tuple(sorted(case["operations"])))
              for case in first} & {(case["source_sha256"], tuple(sorted(case["operations"])))
                                    for case in other}
    if shared:
        sha, operations = sorted(shared)[0]
        seed_a = gd._case_seed(SEED, sha, list(operations), "medium")
        seed_b = gd._case_seed(SEED + 1, sha, list(operations), "medium")
        assert seed_a != seed_b


def test_same_seed_reproduces_identical_pixels_end_to_end(corpus, tmp_path):
    runs = []
    for name in ("one", "two"):
        root = tmp_path / name
        summary = prepare(root, corpus, limit=4)
        assert summary["generated"] == 4
        runs.append(digest_map(read_manifest(root)))
    assert runs[0] == runs[1]


def test_different_seed_changes_noise_pixels_and_combination_order(corpus):
    first, _split, _combos = gd.plan_dataset(corpus, seed=SEED, counts=COUNTS,
                                             frames=FRAMES, fps=FPS)
    second, _split, _combos = gd.plan_dataset(corpus, seed=SEED + 1, counts=COUNTS,
                                              frames=FRAMES, fps=FPS)
    assert ([(case["source_id"], case["operations"]) for case in first]
            != [(case["source_id"], case["operations"]) for case in second])

    # Under "set" identity the order is drawn from a seed too, so a new seed
    # reorders at least one combination even when the set itself is unchanged.
    # This is a pure function of the fixed seed strings, not a random draw.
    sha = corpus[0]["source_sha256"]
    keys = [key for size in (2, 3) for key in gd.combination_pool((size,))]
    changed = sum(gd._order_for(key, "set", seed=SEED, source_sha256=sha, severity="medium")
                  != gd._order_for(key, "set", seed=SEED + 1, source_sha256=sha,
                                   severity="medium")
                  for key in keys)
    assert changed > 0

    # Direct synthesis check: the seed is what makes noise reproducible.
    clip, _fps, _alignment = gd.load_clip(corpus[0]["video"], frames=FRAMES, fps=FPS)
    noisy = ["noise", "blur"]
    a, _fps_a, _ = synthesize_video(clip, FPS, noisy, "medium", 123)
    b, _fps_b, _ = synthesize_video(clip, FPS, noisy, "medium", 123)
    c, _fps_c, _ = synthesize_video(clip, FPS, noisy, "medium", 124)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert any(not np.array_equal(x, y) for x, y in zip(a, c))


# --- split happens before generation --------------------------------------


def test_plan_only_writes_the_split_and_no_frames(corpus, tmp_path):
    root = tmp_path / "plan"
    summary = prepare(root, corpus, plan_only=True)
    assert summary["plan_only"] is True
    assert gd.SOURCE_SPLIT in {path.name for path in root.iterdir()}
    assert gd.COMBO_SPLIT in {path.name for path in root.iterdir()}
    assert not (root / "cases").exists()
    protocol = json.loads((root / gd.PROTOCOL).read_text())
    assert protocol["planned_only"] is True
    planned = [row["case_id"] for row in read_manifest(root)]
    generated, _split, _combos = gd.plan_dataset(corpus, seed=SEED, counts=COUNTS,
                                                 frames=FRAMES, fps=FPS)
    assert planned == [case["case_id"] for case in generated]


def test_audit_recomputes_the_source_split(dataset):
    declaration = json.loads((dataset["path"] / gd.SOURCE_SPLIT).read_text())
    assert gd._recompute_source_split(declaration)


def test_source_limit_truncates_before_the_split(corpus, tmp_path):
    plan, declaration, _combos = gd.plan_dataset(
        corpus, seed=SEED, counts=COUNTS, frames=FRAMES, fps=FPS, source_limit=4)
    assert len(declaration["sources"]) == 4
    assert {row["source_id"] for row in declaration["sources"]} == set(SOURCE_NAMES[:4])
    assert {case["source_id"] for case in plan} <= set(SOURCE_NAMES[:4])
    # The truncated pool still reproduces its own map, so the audit can check it.
    gd._recompute_source_split(declaration)


# --- balance ---------------------------------------------------------------


def test_case_counts_are_balanced_per_source_and_size(dataset):
    report = audit(dataset["path"])["balance"]
    for cell, sizes in report["per_source"].items():
        values = list(sizes.values())
        assert max(values) - min(values) < 1e-9, (cell, sizes)
    for cell, counts in report["counts"].items():
        assert counts.get(1, 0) + counts.get(2, 0) + counts.get(3, 0) == dataset["summary"]["counts"][cell]


# --- isolation -------------------------------------------------------------


def test_identical_content_under_two_names_is_one_source(tmp_path):
    root = tmp_path / "sources"
    root.mkdir()
    original = make_source(root, "original")
    copy_dir = root / "renamed"
    shutil.copytree(original["video"], copy_dir)
    renamed = {"source_id": "renamed", "video": str(copy_dir),
               "source_sha256": source_digest(copy_dir)}
    assert renamed["source_sha256"] == original["source_sha256"]

    groups = gd.source_groups([original, renamed])
    assert len(groups) == 1 and groups[0]["aliases"] == ["original", "renamed"]
    declaration = gd.split_sources([original, renamed], seed=SEED,
                                   counts={"train": 1, "val": 0, "test_seen_combo": 0,
                                           "test_unseen_combo": 0})
    assert {row["split"] for row in declaration["sources"]} == {"train"}

    # If a manifest nevertheless claims one copy in train and one in test, the
    # audit catches the content leak even though the ids differ.
    rows = [
        {"case_id": "a", "source_id": "original", "source_sha256": original["source_sha256"],
         "split": "train", "operations": ["noise"]},
        {"case_id": "b", "source_id": "renamed", "source_sha256": renamed["source_sha256"],
         "split": "test_seen_combo", "operations": ["noise"]},
    ]
    errors = []
    report = gd._source_isolation(rows, errors)
    assert report["content_leaks"] == 1
    assert any("source content leak" in message for message in errors)


def test_source_leak_in_the_manifest_is_detected(cloned):
    rows = read_manifest(cloned)
    train = rows_for(rows, "train")[0]
    test = rows_for(rows, "test_seen_combo")[0]
    test["source_sha256"] = train["source_sha256"]
    write_manifest(cloned, rows)
    report = audit(cloned)
    assert not report["ready"]
    assert any("content leak" in message for message in report["errors"])


def test_seen_unseen_combination_leak_is_detected():
    operations = ["noise", "blur"]
    rows = [
        {"case_id": "train-1", "split": "train", "operations": operations},
        {"case_id": "unseen-1", "split": "test_unseen_combo", "operations": list(reversed(operations))},
    ]
    errors, warnings = [], []
    report = gd._combo_isolation(rows, errors, warnings, "set")
    assert report["set_leaks"] == 1
    assert any("unseen-combination set" in message for message in errors)


def test_seen_cell_may_share_combinations_with_train_but_unseen_may_not():
    operations = ["noise", "blur"]
    rows = [
        {"case_id": "train-1", "split": "train", "operations": operations},
        {"case_id": "seen-1", "split": "test_seen_combo", "operations": ["blur", "noise"]},
        {"case_id": "single-1", "split": "test_unseen_combo", "operations": ["noise"]},
    ]
    errors, warnings = [], []
    report = gd._combo_isolation(rows, errors, warnings, "set")
    assert errors == []
    assert report["test_seen_overlapping_train_sets"] == 1
    # Singles are controls: they exist in every cell and never count as a leak.
    assert report["set_leaks"] == 0


def test_same_combination_in_both_test_cells_is_an_error():
    rows = [
        {"case_id": "seen-1", "split": "test_seen_combo", "operations": ["haze", "rain"]},
        {"case_id": "unseen-1", "split": "test_unseen_combo", "operations": ["rain", "haze"]},
    ]
    errors, warnings = [], []
    gd._combo_isolation(rows, errors, warnings, "set")
    assert any("both test cells" in message for message in errors)


# --- tampering -------------------------------------------------------------


def test_audit_fails_when_a_manifest_row_is_tampered(cloned):
    rows = read_manifest(cloned)
    rows[0]["combo_seen"] = not rows[0]["combo_seen"]
    write_manifest(cloned, rows)
    report = audit(cloned)
    assert not report["ready"]
    assert any("combo_seen disagrees" in message for message in report["errors"])


def test_audit_fails_when_the_combination_split_is_tampered(cloned):
    path = cloned / gd.COMBO_SPLIT
    declaration = json.loads(path.read_text())
    declaration["unseen_combinations"] = declaration["unseen_combinations"][:-1]
    path.write_text(json.dumps(declaration))
    report = audit(cloned)
    assert not report["ready"]
    assert any("unseen combinations do not reproduce" in message for message in report["errors"])


def test_audit_fails_when_the_protocol_admits_an_excluded_operation(cloned):
    path = cloned / gd.PROTOCOL
    protocol = json.loads(path.read_text())
    protocol["operations"] = list(protocol["operations"]) + ["low resolution"]
    path.write_text(json.dumps(protocol))
    report = audit(cloned)
    assert not report["ready"]
    assert any("excluded operation" in message for message in report["errors"])


def test_audit_fails_when_source_content_changes(cloned, tmp_path):
    rows = read_manifest(cloned)
    source = Path(rows[0]["source_path"])
    # Tamper a private copy: the fixture corpus is shared by every test.
    private = tmp_path / "source-copy"
    shutil.copytree(source, private)
    for row in rows:
        if Path(row["source_path"]) == source:
            row["source_path"] = str(private)
    write_manifest(cloned, rows)
    frame = sorted(path for path in private.iterdir() if path.suffix == ".png")[0]
    frame.write_bytes(frame.read_bytes() + b"tampered")
    report = audit(cloned, verify_sources=True)
    assert not report["ready"]
    assert any("source hash mismatch" in message for message in report["errors"])


# --- corruption ------------------------------------------------------------


def test_missing_stored_frame_is_rejected(cloned):
    rows = read_manifest(cloned)
    gt_dir = cloned / rows[0]["gt_path"]
    sorted(gt_dir.glob("*.png"))[-1].unlink()
    report = audit(cloned, verify_pixels=True)
    assert not report["ready"]
    assert any("frame count mismatch" in message for message in report["errors"])


def test_corrupted_source_video_is_rejected(tmp_path):
    source = make_source(tmp_path, "broken")
    frame = sorted(Path(source["video"]).iterdir())[0]
    frame.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        gd.load_clip(source["video"], frames=FRAMES, fps=FPS)


def test_wrong_fps_or_short_source_is_rejected(corpus, tmp_path):
    with pytest.raises(gd.DatasetError):
        gd.load_clip(corpus[0]["video"], frames=FRAMES, fps=24.0)
    with pytest.raises(gd.DatasetError):
        gd.load_clip(corpus[0]["video"], frames=FRAMES + 1, fps=FPS)


# --- resume ----------------------------------------------------------------


def test_resume_skips_complete_cases_without_double_counting(cloned):
    before = read_manifest(cloned)
    summary = prepare(cloned, make_sources_for_rows(before), resume=True)
    assert summary["generated"] == len(before)
    assert sorted(summary["skipped"]) == sorted(row["case_id"] for row in before)
    after = read_manifest(cloned)
    assert len(after) == len(before)
    assert len({row["case_id"] for row in after}) == len(after)
    assert digest_map(after) == digest_map(before)


def test_resume_refuses_a_drifted_case(cloned):
    rows = read_manifest(cloned)
    metadata_path = cloned / "cases" / rows[0]["case_id"] / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["seed"] = metadata["seed"] + 1
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(gd.DatasetError):
        prepare(cloned, make_sources_for_rows(rows), resume=True)


def test_existing_dataset_without_resume_is_refused(dataset):
    with pytest.raises(gd.DatasetError):
        prepare(dataset["path"], dataset["sources"])


# --- system integration ----------------------------------------------------


def test_system_cases_cover_all_cells_by_default_and_keep_combination_identity(dataset):
    from baseline.benchmark import system as system_suite
    cases = system_suite.cases_from_gt_manifest(
        {"dataset": {"manifest": str(dataset["path"] / gd.MANIFEST)}})
    rows = dataset["rows"]
    assert [case["id"] for case in cases] == [row["case_id"] for row in rows]
    assert {case["cell"] for case in cases} == set(gd.CELLS)
    for case in cases:
        assert Path(case["gt"]).is_dir() and Path(case["input"]).is_dir()
        assert case["source_key"].startswith("sha256:")
        assert case["recipe"] == "+".join(sorted(case["combo_set"]))
        # The unseen cell must never be reported as a seen combination.
        if case["cell"] == "test_unseen_combo":
            assert case["combo_seen"] is False
        assert case["combo_sequence"] == case["operations"]


def test_system_cases_can_be_restricted_to_the_held_out_cells(dataset):
    from baseline.benchmark import system as system_suite
    cases = system_suite.cases_from_gt_manifest(
        {"dataset": {"manifest": str(dataset["path"] / gd.MANIFEST),
                     "cells": ["test_seen_combo", "test_unseen_combo"]}})
    assert {case["cell"] for case in cases} == {"test_seen_combo", "test_unseen_combo"}
    assert len(cases) == sum(row["split"].startswith("test_") for row in dataset["rows"])


def test_system_refuses_an_unauditable_dataset(cloned):
    from baseline.benchmark import system as system_suite
    rows = read_manifest(cloned)
    rows[0]["combo_seen"] = not rows[0]["combo_seen"]
    write_manifest(cloned, rows)
    with pytest.raises(Exception) as error:
        system_suite.cases_from_gt_manifest(
            {"dataset": {"manifest": str(cloned / gd.MANIFEST)}})
    assert "audit" in str(error.value).lower() or "combo_seen" in str(error.value)


def test_system_run_accepts_the_flattened_entry_the_cli_passes(tmp_path, monkeypatch):
    """``run_standard_tests.py`` passes ``{**system_entry, _path, _sha256}``.

    Regression: ``run`` once indexed ``config["system"]``, which only exists in
    the whole benchmark config, so every real CLI invocation died with
    ``KeyError: 'system'`` before any case was built.
    """
    from baseline.benchmark import system as system_suite

    reached = {}

    def fake_build_cases(config, output_root):
        reached["dataset"] = config.get("dataset")
        raise RuntimeError("case building reached")

    monkeypatch.setattr(system_suite, "build_cases", fake_build_cases)
    entry = {"dataset": {"manifest": "m.jsonl"}, "pipeline_config": "p.yaml",
             "_path": tmp_path / "config.yaml", "_sha256": "0" * 64}
    with pytest.raises(RuntimeError, match="case building reached"):
        system_suite.run(entry, output=tmp_path / "run", max_cases=1)
    assert reached["dataset"] == {"manifest": "m.jsonl"}


@pytest.mark.parametrize("orchestrator, boundaries, expected", [
    ("baseline", None, ()),
    ("baseline", [1], []),
    ("local_restoration", [1], ["--shot-boundaries", "1"]),
])
def test_evaluate_case_reads_the_prepared_input_not_the_work_directory(
        tmp_path, monkeypatch, orchestrator, boundaries, expected):
    """The pipeline must be given ``case["input"]``.

    Regression: ``run_pipeline`` used ``case_dir/"input"`` (a work directory
    that only receives pipeline output), so every real case failed with
    ``FileNotFoundError`` and was recorded as ``no_lossless_output``.
    """
    from baseline.benchmark import system as system_suite

    prepared = tmp_path / "dataset" / "cases" / "c1" / "input"
    prepared.mkdir(parents=True)
    gt = tmp_path / "dataset" / "cases" / "c1" / "gt"
    gt.mkdir()
    seen = {}

    def fake_run_pipeline(input_path, output_dir, cfg_path, timeout, *, log, shot_args=()):
        seen["input"], seen["output"] = Path(input_path), Path(output_dir)
        seen["shot_args"] = shot_args
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        Path(log).write_text("")
        raise RuntimeError("pipeline reached")

    monkeypatch.setattr(system_suite, "run_pipeline", fake_run_pipeline)
    # ``evaluate_case`` imports this lazily from ``baseline.experiments``; the
    # stub keeps the test off the real ablation table.
    monkeypatch.setattr("baseline.experiments.experiment_config",
                        lambda cfg, variant: dict(cfg))
    case = {"id": "c1", "input": str(prepared), "gt": str(gt),
            "source_key": "sha256:x", "source": "/s", "recipe": "noise",
            "operations": ["noise"], "geometry": "same", "severity": "medium",
            "seed": 1, "frame_count": 2, "shape": [8, 8, 3]}
    if boundaries is not None:
        case["shot_boundaries"] = boundaries
    with pytest.raises(RuntimeError, match="pipeline reached"):
        system_suite.evaluate_case(case, tmp_path / "run" / "work" / "c1",
                                   pipeline_config={"variant": "reflection",
                                                    "orchestrator": {"type": orchestrator}},
                                   device="cpu", timeout=1.0, seed=0)
    assert seen["input"] == prepared
    assert seen["output"] == tmp_path / "run" / "work" / "c1" / "pipeline"
    assert seen["shot_args"] == expected


def test_case_order_keeps_every_stratum_in_a_truncated_prefix():
    """A partial run must not be decided by manifest order alone.

    The dataset lists every single first, so ``--max-cases 12`` with the default
    order is twelve singles — the cases least likely to trigger a tool.
    """
    from baseline.benchmark import system as system_suite
    cases = ([{"id": f"s{i}", "combo_set": ["noise"]} for i in range(5)]
             + [{"id": f"m{i}", "combo_set": ["noise", "blur"]} for i in range(4)]
             + [{"id": f"t{i}", "combo_set": ["noise", "blur", "dark"]} for i in range(3)])
    assert [len(c["combo_set"]) for c in system_suite.order_cases(cases, "manifest")[:3]] == [1, 1, 1]
    assert [len(c["combo_set"]) for c in system_suite.order_cases(cases, "composites_first")[:3]] == [3, 3, 3]
    prefix = system_suite.order_cases(cases, "stratified")[:6]
    assert [len(c["combo_set"]) for c in prefix] == [3, 2, 1, 3, 2, 1]
    for order in ("manifest", "composites_first", "stratified"):
        ordered = system_suite.order_cases(cases, order)
        assert len(ordered) == len(cases)
        assert {c["id"] for c in ordered} == {c["id"] for c in cases}
    with pytest.raises(Exception, match="Unknown case order"):
        system_suite.order_cases(cases, "random")


def test_system_case_identity_distinguishes_application_order():
    from baseline.benchmark import system as system_suite
    base = {"source": "/gt/a", "recipe": "blur+noise", "severity": "medium", "seed": 1,
            "frame_count": 16, "shape": [480, 854, 3]}
    first = system_suite._sha_of_case({**base, "combo_sequence": ["noise", "blur"]})
    second = system_suite._sha_of_case({**base, "combo_sequence": ["blur", "noise"]})
    assert first != second
    assert system_suite._sha_of_case({**base, "shot_boundaries": [5]}) != (
        system_suite._sha_of_case({**base, "shot_boundaries": [6]}))
    # A dataset row without a recorded sequence keeps the legacy identity.
    assert system_suite._sha_of_case(base) == system_suite._sha_of_case(dict(base))


# --- CLI -------------------------------------------------------------------


def test_cli_dry_run_reports_the_plan(corpus, tmp_path):
    manifest = tmp_path / "sources.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in corpus))
    script = Path(__file__).resolve().parents[1] / "scripts/data/prepare_gt_composite_dataset.py"
    result = subprocess.run(
        [sys.executable, "-B", str(script), "--manifest", str(manifest),
         "--output", str(tmp_path / "unused"), "--frames", str(FRAMES), "--fps", str(FPS),
         "--splits", "train=2,val=1,test_seen_combo=1,test_unseen_combo=1",
         "--seed", str(SEED), "--dry-run"],
        capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["dry_run"] is True
    assert payload["cells"] == {"train": 6, "val": 3, "test_seen_combo": 3,
                                "test_unseen_combo": 2}


# --- degradation order (max_side) -----------------------------------------


def test_max_side_resizes_the_clean_clip_to_the_identifier_training_order(tmp_path):
    """``--max-side`` must reproduce baseline.data.identifier's geometry exactly."""
    import cv2
    source = make_source(tmp_path, "wide")
    frames = make_frames("wide")[:FRAMES]
    resized, record = gd._resize_clean(frames, 512)
    # 32x24 is already below 512, so the resize must be a no-op, not an upscale.
    assert record["max_side"] == 512 and record["resized"] is True
    assert resized[0].shape[:2] == frames[0].shape[:2]
    # A clip wider than max_side is area-resized with sides rounded down to 8:
    # 640x480 -> scale 0.8 -> 512x384.
    tall = [cv2.resize(f, (640, 480), interpolation=cv2.INTER_AREA) for f in frames]
    shrunk, record = gd._resize_clean(tall, 512)
    assert record["output_hw"] == [384, 512]
    assert shrunk[0].shape[:2] == (384, 512)
    assert record["original_hw"] == [480, 640]
    # The real source geometry: 854x480 -> scale 512/854 = 0.5995 -> 287.7,
    # floored to a multiple of 8 -> 280. That is exactly what the shipped
    # identifier protocol records (output_hw [280, 512]).
    wide = [cv2.resize(f, (854, 480), interpolation=cv2.INTER_AREA) for f in frames]
    shrunk, record = gd._resize_clean(wide, 512)
    assert record["output_hw"] == [280, 512]
    assert record["interpolation"] == "area"


def test_max_side_dataset_degrades_after_resize_and_records_it(corpus, tmp_path):
    root = tmp_path / "dataset"
    summary = prepare(root, corpus, max_side=512)
    assert summary["ready"], summary["errors"]
    rows = read_manifest(root)
    protocol = json.loads((root / gd.PROTOCOL).read_text())
    assert protocol["max_side"] == 512
    assert protocol["degradation_order"] == "resize_then_degrade"
    for row in rows:
        assert row["max_side"] == 512
        gt, _ = read_media(root / row["gt_path"])
        source, _ = read_media(row["source_path"], fps=row["fps"])
        expected, _record = gd._resize_clean(source[:row["frame_count"]], 512)
        assert gt[0].shape[:2] == expected[0].shape[:2] == (row["height"], row["width"])
        assert all(np.array_equal(a, b) for a, b in zip(gt, expected)), row["case_id"]
    # The audit re-derives the same resize, so a default-geometry dataset is not
    # silently accepted.
    assert audit(root, verify_pixels=True)["ready"]


def test_resume_rejects_a_case_built_with_a_different_max_side(corpus, tmp_path):
    root = tmp_path / "dataset"
    prepare(root, corpus, max_side=512)
    # Resuming with the native-resolution plan must refuse to reuse the cases:
    # their geometry belongs to a different degradation order.
    with pytest.raises(gd.DatasetError, match="cannot be resumed"):
        prepare(root, corpus, resume=True)


def test_native_dataset_still_reports_native_order(corpus, tmp_path):
    root = tmp_path / "dataset"
    prepare(root, corpus)
    protocol = json.loads((root / gd.PROTOCOL).read_text())
    assert protocol["max_side"] is None
    assert protocol["degradation_order"] == "degrade_native"
