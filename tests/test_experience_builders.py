"""End-to-end tests for the two phase-6 builders.

Each test builds the smallest inputs the script actually reads — a case
``summary.json`` for the experience library, a case ``report.json`` for the
candidate corpus — and then checks what the script refuses to invent:

* candidates that were never saved do not appear in the corpus;
* a case whose intermediate outputs are gone is recorded as such, not silently
  represented by a file that does not exist;
* the corpus cannot be named after the paper's dataset;
* each label declares its own kind, so MOS and pseudo-labels cannot be confused.
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def library_script():
    return _load("build_experience_library", "scripts/train/build_experience_library.py")


@pytest.fixture(scope="module")
def candidates_script():
    return _load("build_restoration_candidates", "scripts/run/build_restoration_candidates.py")


def _summary(root, sha, *, status="accepted"):
    work = root / sha
    work.mkdir(parents=True, exist_ok=True)
    output = work / "result.mp4"
    output.write_bytes(b"fake video")
    summary = {
        "input": f"/data/clips/{sha}", "output": str(output), "source_sha256": sha,
        "status": "complete", "initial_plan": ["denoising"], "completed_tasks": ["denoising"],
        "task_order": {"policy": "router", "agenda": ["denoising"],
                       "planned_order": ["denoising"], "executed_order": ["denoising"]},
        "trials": [{"round": 1, "task": "denoising", "tool": "fastdvd", "status": status,
                    "severity": "none" if status == "accepted" else "high",
                    "seconds": {"tool": 1.0}}],
    }
    path = work / "summary.json"
    path.write_text(json.dumps(summary))
    return path


def _report(root, name, source, summary_path, *, trial_output=None):
    case = root / name
    case.mkdir(parents=True, exist_ok=True)
    trial = {"round": 1, "task": "denoising", "tool": "fastdvd", "status": "rejected"}
    if trial_output:
        trial["output"] = str(trial_output)
    report = {"id": name, "input": f"/data/clips/{source}-degraded", "gt": f"/data/clips/{source}",
              "summary": str(summary_path), "trials": [trial]}
    path = case / "report.json"
    path.write_text(json.dumps(report))
    return path


def test_experience_library_builder_audits_and_freezes(library_script, tmp_path, monkeypatch):
    summaries = tmp_path / "runs"
    for index in range(2):
        _summary(summaries, f"clip{index}")
    out = tmp_path / "library.json"
    monkeypatch.setattr("sys.argv", ["build_experience_library.py", "--summaries",
                                     str(summaries), "--output", str(out),
                                     "--freeze-for", "eval-1"])
    assert library_script.main() == 0
    payload = json.loads(out.read_text())
    assert payload["frozen_for"] == "eval-1" and payload["pinned"] is True
    assert len(payload["records"]) == 2
    assert payload["records"][0]["schema_version"] == "video_experience_v1"


def test_library_builder_reports_a_nonzero_exit_when_a_record_is_invalid(
        library_script, tmp_path, monkeypatch):
    summaries = tmp_path / "runs"
    _summary(summaries, "clip0")
    out = tmp_path / "library.json"
    monkeypatch.setattr("sys.argv", ["build_experience_library.py", "--summaries",
                                     str(summaries), "--output", str(out)])
    # An unmapped trial status is refused at build time rather than guessed.
    path = summaries / "clip0" / "summary.json"
    payload = json.loads(path.read_text())
    payload["trials"][0]["status"] = "mystery"
    path.write_text(json.dumps(payload))
    with pytest.raises(Exception, match="Unmapped trial status"):
        library_script.main()


def test_candidate_builder_uses_the_final_output_and_says_so(candidates_script, tmp_path,
                                                             monkeypatch):
    reports = tmp_path / "reports"
    for index in range(3):
        summary = _summary(tmp_path / "work", f"clip{index}")
        _report(reports, f"case{index}", f"clip{index}", summary)
    out = tmp_path / "candidates"
    monkeypatch.setattr("sys.argv", ["build_restoration_candidates.py", "--reports",
                                     str(reports), "--output", str(out)])
    candidates_script.main()
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["dataset_name"] == "restoration-video proxy dataset"
    assert provenance["paper_comparable"] is False
    assert len(provenance["final_output_only"]) == 3
    assert provenance["label_sources"] == ["none"]
    assert sum(provenance["counts"].values()) == 3


def test_candidate_builder_prefers_saved_trial_outputs(candidates_script, tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    summary = _summary(tmp_path / "work", "clip0")
    saved = tmp_path / "work" / "clip0" / "candidate.mp4"
    saved.write_bytes(b"candidate")
    _report(reports, "case0", "clip0", summary, trial_output=saved)
    for index in (1, 2):
        _report(reports, f"case{index}", f"clip{index}",
                _summary(tmp_path / "work", f"clip{index}"))
    out = tmp_path / "candidates"
    monkeypatch.setattr("sys.argv", ["build_restoration_candidates.py", "--reports",
                                     str(reports), "--output", str(out)])
    candidates_script.main()
    provenance = json.loads((out / "provenance.json").read_text())
    assert len(provenance["final_output_only"]) == 2
    rows = [json.loads(line) for name in ("train", "val", "test")
            for line in (out / f"{name}.jsonl").read_text().splitlines()]
    assert any(row["tool"]["name"] == "fastdvd" for row in rows)
    assert {row["source"] for row in rows} == {f"/data/clips/clip{i}" for i in range(3)}


def test_candidate_builder_keeps_label_kinds_apart(candidates_script, tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    for index in range(3):
        _report(reports, f"case{index}", f"clip{index}",
                _summary(tmp_path / "work", f"clip{index}"))
    labels = tmp_path / "labels.json"
    human = tmp_path / "work" / "clip0" / "result.mp4"
    labels.write_text(json.dumps({str(human): {"label_source": "human_mos", "label": 72.0,
                                               "rank": 0}}))
    out = tmp_path / "candidates"
    monkeypatch.setattr("sys.argv", ["build_restoration_candidates.py", "--reports",
                                     str(reports), "--output", str(out),
                                     "--labels", str(labels)])
    candidates_script.main()
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["label_sources"] == ["human_mos", "none"]
    assert provenance["labels_supplied"] == 1
    rows = [json.loads(line) for name in ("train", "val", "test")
            for line in (out / f"{name}.jsonl").read_text().splitlines()]
    human_rows = [row for row in rows if row["label_source"] == "human_mos"]
    assert len(human_rows) == 1 and human_rows[0]["label"] == 72.0
    assert human_rows[0]["rank_within_group"] == 0


def test_candidate_builder_refuses_the_paper_dataset_name(candidates_script, tmp_path,
                                                          monkeypatch):
    reports = tmp_path / "reports"
    _report(reports, "case0", "clip0", _summary(tmp_path / "work", "clip0"))
    monkeypatch.setattr("sys.argv", ["build_restoration_candidates.py", "--reports",
                                     str(reports), "--output", str(tmp_path / "c"),
                                     "--dataset-name", "Res-VQ"])
    with pytest.raises(Exception, match="paper dataset name"):
        candidates_script.main()


def test_labels_file_needs_an_explicit_kind(candidates_script, tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    _report(reports, "case0", "clip0", _summary(tmp_path / "work", "clip0"))
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"/some/candidate.mp4": {"label": 72.0}}))
    monkeypatch.setattr("sys.argv", ["build_restoration_candidates.py", "--reports",
                                     str(reports), "--output", str(tmp_path / "c"),
                                     "--labels", str(labels)])
    with pytest.raises(SystemExit, match="needs a label_source"):
        candidates_script.main()
