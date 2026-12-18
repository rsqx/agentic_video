"""End-to-end audit tests for the unseen-combination protocol.

The point of these tests is negative: a dataset that leaks must fail. Each test
injects one specific leak into a good dataset and asserts that the audit names
*that* leak, so a passing audit cannot be the result of a check that never fires.

A note on the sequence axis. Under the default ``set`` split, every order of a
held-out set is held out, so sequence isolation follows from set isolation and
cannot fail on its own. The sequence check only becomes independently
meaningful under ``sequence`` identity, where the same set may appear in
training under a different order. Both protocols are exercised here because
conflating them is exactly the mistake the two-key audit exists to prevent.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from baseline.data.unseen_audit import audit_unseen_combinations
from baseline.data.unseen_combinations import CELLS, prepare_unseen_combination_data
from baseline.media import write_frames


def _sources(root, count=5):
    rows = []
    for index in range(count):
        frame_dir = root / "sources" / f"clip{index}"
        if not frame_dir.exists():
            rng = np.random.RandomState(index)
            frames = [rng.randint(0, 255, (24, 32, 3), dtype=np.uint8) for _ in range(12)]
            write_frames(frame_dir, frames, 24)
        rows.append({"source_id": f"clip{index}", "video": str(frame_dir), "fps": 24.})
    return rows


def _generate(root, name, **overrides):
    root.mkdir(parents=True, exist_ok=True)
    options = dict(seed=5, combo_sizes=(2,), combos_per_cell=2, combos_per_source=1,
                   severities=["low"], unseen_combo_fraction=0.2, clip_frames=12,
                   sample_stride=4, max_video_frames=8, max_side=32)
    options.update(overrides)
    return prepare_unseen_combination_data(_sources(root), root / name, base_dir=root, **options)


@pytest.fixture(scope="module")
def set_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("unseen-set")
    protocol = _generate(root, "data")
    path = root / "data"
    assert protocol["counts"] == {"train": 3, "val": 1, "test_seen_combo": 1, "test_unseen_combo": 1}
    return path


@pytest.fixture(scope="module")
def sequence_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("unseen-seq")
    _generate(root, "data", combo_identity="sequence")
    return root / "data"


@pytest.fixture
def copy_of(set_dataset, tmp_path):
    """Each fault injection gets its own copy, so ordering cannot matter."""
    target = tmp_path / "data"
    shutil.copytree(set_dataset, target)
    return target


def _rows(root, cell):
    return [json.loads(line) for line in (root / f"{cell}.jsonl").read_text().splitlines() if line]


def _write_rows(root, cell, rows):
    (root / f"{cell}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    protocol = json.loads((root / "protocol.json").read_text())
    protocol["counts"][cell] = len(rows)
    (root / "protocol.json").write_text(json.dumps(protocol, indent=2))


def _messages(report):
    return " | ".join(report["errors"])


def _audit(root, **kwargs):
    kwargs.setdefault("decode", "none")
    return audit_unseen_combinations(root, **kwargs)


# --- the good path -----------------------------------------------------------

def test_clean_dataset_is_accepted(set_dataset):
    report = _audit(set_dataset, decode="all", verify_sources=True)
    assert report["errors"] == []
    assert report["ready"] is True
    assert report["accepted"] is True
    assert report["combination_identity"] == "set"
    for axis in ("source_isolation", "content_isolation",
                 "combo_set_isolation", "combo_sequence_isolation"):
        assert report[axis]["leaked"] == 0
    assert report["sources_verified"] == 5


def test_acceptance_requires_full_decode_and_source_verification(set_dataset):
    partial = _audit(set_dataset, decode="controls")
    assert partial["ready"] is True and partial["accepted"] is False
    assert any("full acceptance requires decode=all" in note for note in partial["limitations"])
    unverified = _audit(set_dataset, decode="all", verify_sources=False)
    assert unverified["ready"] is True and unverified["accepted"] is False


def test_same_seed_reproduces_the_same_dataset(tmp_path):
    first = _generate(tmp_path, "a", seed=11)
    second = _generate(tmp_path, "b", seed=11)
    assert first["counts"] == second["counts"]
    for cell in CELLS:
        assert [(r["operations"], r["severity"], r["combo_seed"] if "combo_seed" in r else r["seed"])
                for r in _rows(tmp_path / "a", cell)] == \
               [(r["operations"], r["severity"], r["combo_seed"] if "combo_seed" in r else r["seed"])
                for r in _rows(tmp_path / "b", cell)]
    assert _audit(tmp_path / "b", decode="all", verify_sources=True)["accepted"] is True


def test_different_seed_changes_the_holdout(tmp_path):
    first = _generate(tmp_path, "a", seed=11)
    other = _generate(tmp_path, "b", seed=12)
    assert first["combination"]["unseen_combinations"] != other["combination"]["unseen_combinations"]


# --- fault injection: source axis --------------------------------------------

def test_source_id_leak_fails(copy_of):
    train = _rows(copy_of, "train")
    stolen = dict(train[0], id="stolen-source")
    _write_rows(copy_of, "test_unseen_combo", _rows(copy_of, "test_unseen_combo") + [stolen])
    report = _audit(copy_of)
    assert report["ready"] is False
    assert "source_id leak" in _messages(report)
    assert report["source_isolation"]["leaked"] >= 1


def test_content_leak_under_a_new_name_fails(copy_of):
    train = _rows(copy_of, "train")
    # Same pixels, different declared identity: only the content hash can see it.
    stolen = dict(train[0], id="renamed-source", source_id="renamed-source")
    _write_rows(copy_of, "test_unseen_combo", _rows(copy_of, "test_unseen_combo") + [stolen])
    report = _audit(copy_of)
    assert report["ready"] is False
    assert "source_sha256 leak" in _messages(report)
    assert report["content_isolation"]["leaked"] == 1
    assert report["source_isolation"]["leaked"] == 0, "renaming must defeat the identity check only"


# --- fault injection: combination axis ---------------------------------------

def test_combination_leak_fails(copy_of):
    """Give the unseen test cell a combination the training cell already used."""
    train = _rows(copy_of, "train")[0]
    rows = _rows(copy_of, "test_unseen_combo")
    leaked = dict(rows[0])
    for field in ("operations", "combo_set", "combo_sequence", "combo_seen", "labels"):
        leaked[field] = train[field]
    leaked["parameters"] = train["parameters"]
    leaked["assistant"] = train["assistant"] if "assistant" in train else None
    leaked.pop("assistant", None)
    leaked["messages"] = [leaked["messages"][0],
                          {"role": "assistant", "content": json.dumps(train["labels"])}]
    _write_rows(copy_of, "test_unseen_combo", [leaked])
    report = _audit(copy_of)
    assert report["ready"] is False
    assert "combination (set) leak" in _messages(report)
    assert "test_unseen_combo combinations are not disjoint from training" in _messages(report)
    assert report["combo_set_isolation"]["leaked"] >= 1


def test_post_hoc_split_edit_fails(copy_of):
    split_path = copy_of / "combination_split.json"
    declaration = json.loads(split_path.read_text())
    # Move one combination from the unseen pool back into the seen pool.
    moved = declaration["unseen_combinations"].pop()
    declaration["seen_combinations"].append(moved)
    declaration["seen_combinations"].sort()
    split_path.write_text(json.dumps(declaration, indent=2))
    protocol = json.loads((copy_of / "protocol.json").read_text())
    protocol["combination"] = declaration
    (copy_of / "protocol.json").write_text(json.dumps(protocol, indent=2))
    report = _audit(copy_of)
    assert report["ready"] is False
    assert "do not reproduce from the declared seed" in _messages(report)


def test_editing_only_one_of_the_two_split_files_is_caught(copy_of):
    split_path = copy_of / "combination_split.json"
    declaration = json.loads(split_path.read_text())
    declaration["held_out_sources"] = []
    split_path.write_text(json.dumps(declaration, indent=2))
    report = _audit(copy_of)
    assert "disagree; the split was edited after generation" in _messages(report)


def test_counts_must_match_the_manifest(set_dataset, tmp_path):
    target = tmp_path / "data"
    shutil.copytree(set_dataset, target)
    protocol = json.loads((target / "protocol.json").read_text())
    protocol["counts"]["train"] += 1
    (target / "protocol.json").write_text(json.dumps(protocol, indent=2))
    report = _audit(target)
    assert "protocol count" in _messages(report)


def test_parameter_tampering_fails(set_dataset, tmp_path):
    target = tmp_path / "data"
    shutil.copytree(set_dataset, target)
    rows = _rows(target, "train")
    operation = rows[0]["operations"][0]
    rows[0]["parameters"][operation]["value"] = 999
    _write_rows(target, "train", rows)
    report = _audit(target)
    assert "is not the declared table value" in _messages(report)


# --- fault injection: the sequence axis, isolated ----------------------------

def test_sequence_identity_reports_set_overlap_as_information_not_failure(sequence_dataset):
    """Under a sequence split a shared set is the declared protocol."""
    report = _audit(sequence_dataset, decode="all", verify_sources=True)
    assert report["combination_identity"] == "sequence"
    assert report["ready"] is True and report["accepted"] is True
    assert report["combo_set_isolation"]["held_out_axis"] is False
    if report["combo_set_isolation"]["leaked"]:
        assert any("shared across train and test" in warning for warning in report["warnings"])


def test_sequence_leak_fails_under_sequence_identity(sequence_dataset, tmp_path):
    # Retain the sequence dataset's own sources rather than regenerating.
    target = tmp_path / "data"
    shutil.copytree(sequence_dataset, target)
    source_root = tmp_path / "sources"
    if not source_root.exists():
        _sources(tmp_path)
    rows = _rows(target, "test_unseen_combo")
    train = _rows(target, "train")
    # An unseen sequence replaced by a training sequence: same set is allowed
    # under this protocol, the identical order is not.
    leaked = dict(rows[0])
    for field in ("operations", "combo_set", "combo_sequence", "combo_seen", "labels", "parameters"):
        leaked[field] = train[0][field]
    leaked["messages"] = [leaked["messages"][0],
                          {"role": "assistant", "content": json.dumps(train[0]["labels"])}]
    _write_rows(target, "test_unseen_combo", [leaked])
    report = _audit(target)
    assert report["ready"] is False
    assert "combination (sequence) leak" in _messages(report)
    assert report["combo_sequence_isolation"]["held_out_axis"] is True


def test_sequence_audit_is_ignored_as_informational_under_set_identity(set_dataset, tmp_path):
    """The reverse direction: a set-split dataset never fails on the order axis."""
    report = _audit(set_dataset)
    assert report["combo_sequence_isolation"]["held_out_axis"] is False
    assert report["combo_set_isolation"]["held_out_axis"] is True


def test_a_single_mislabelled_row_is_caught_even_if_its_cell_is_mostly_right(copy_of):
    """Per-row pool membership, not just per-cell: one bad row must not hide."""
    rows = _rows(copy_of, "test_seen_combo")
    unseen_pool = {tuple(c) for c in json.loads(
        (copy_of / "combination_split.json").read_text())["unseen_combinations"]}
    row = rows[0]
    operations = list(sorted(unseen_pool)[0])
    row["operations"] = operations
    row["combo_set"] = sorted(operations)
    row["combo_sequence"] = operations
    row["combo_seen"] = False
    row["labels"] = {k: row["severity"] if k in operations else "none"
                     for k in row["labels"]}
    row["messages"][-1]["content"] = json.dumps(row["labels"])
    row["parameters"] = {op: {"parameter": "noise_sigma", "value": 10, "severity": row["severity"]}
                         for op in operations}
    _write_rows(copy_of, "test_seen_combo", rows)
    report = _audit(copy_of)
    assert "requires a seen combination" in _messages(report)


def test_training_must_not_contain_a_held_out_combination(copy_of):
    """The phase-4 acceptance line, stated directly."""
    unseen_pool = {tuple(c) for c in json.loads(
        (copy_of / "combination_split.json").read_text())["unseen_combinations"]}
    rows = _rows(copy_of, "train")
    operations = list(sorted(unseen_pool)[0])
    row = rows[0]
    row["operations"] = operations
    row["combo_set"] = sorted(operations)
    row["combo_sequence"] = operations
    row["combo_seen"] = False
    row["labels"] = {k: row["severity"] if k in operations else "none" for k in row["labels"]}
    row["messages"][-1]["content"] = json.dumps(row["labels"])
    _write_rows(copy_of, "train", rows)
    report = _audit(copy_of)
    assert report["ready"] is False
    assert "requires a seen combination" in _messages(report)


def test_wrong_combo_seen_flag_is_caught(copy_of):
    rows = _rows(copy_of, "train")
    rows[0]["combo_seen"] = not rows[0]["combo_seen"]
    _write_rows(copy_of, "train", rows)
    report = _audit(copy_of)
    assert "combo_seen" in _messages(report)


def test_both_cells_being_one_population_fails(copy_of):
    seen_rows = _rows(copy_of, "test_seen_combo")
    combined = [dict(row, id=row["id"] + "-copy") for row in seen_rows]
    _write_rows(copy_of, "test_unseen_combo", seen_rows + combined)
    report = _audit(copy_of)
    assert "same population" in _messages(report)
