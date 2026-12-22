"""REDS V4 views, forced orders and offline experience compatibility."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from baseline.config import load_config
from baseline.data.identifier import IdentifierDataset
from baseline.media import write_frames
from baseline.orchestrator.loop import ThreeAgentLoop
from baseline.orchestrator.reflection.experience import extract
from baseline.orchestrator.reflection.sampling import distribution, sample_windows
from baseline.orchestrator.reflection.trajectories import (
    collect_window,
    paired_window,
    select_tools,
)


def sample(tmp_path):
    src = tmp_path / "clean"
    src.mkdir()
    gt = [np.full((16, 24, 3), 50 + i, np.uint8) for i in range(5)]
    for i, image in enumerate(gt):
        image[:, :4] += 1
        assert cv2.imwrite(str(src / f"{i:08d}.png"), image)
    write_frames(tmp_path / "input", [image - 30 for image in gt], 24.)
    labels = dict.fromkeys(("noise", "compression", "blur", "dark", "low resolution",
                            "low frame rate", "rain", "haze"), "none")
    labels.update(noise="medium", blur="medium")
    row = {"id": "case", "source_id": "005", "source_sha256": "hash", "source_group": "005",
               "source_video": "clean", "video": "input", "split": "val", "view": "native",
               "frame_count": 5, "gt_frame_count": 5, "fps": 24., "gt_fps": 24., "input_shape": [16, 24, 3],
               "source_clip": [0, 5], "retained_indices": list(range(5)), "labels": labels,
               "operations": ["noise", "blur"], "segments": []}
    path = tmp_path / "val.jsonl"
    path.write_text(json.dumps(row) + "\n")
    return IdentifierDataset(path).rows[0], gt


@pytest.mark.parametrize("view", ["native", "flip", "reverse"])
def test_view_alignment(tmp_path, view):
    row, gt = sample(tmp_path)
    frames, reference, fps = paired_window(dict(row, view=view), 1, 2)
    expected = {"native": gt, "flip": [cv2.flip(x, 1) for x in gt],
                "reverse": gt[::-1]}[view]
    np.testing.assert_array_equal(reference, expected[1:3])
    np.testing.assert_array_equal(frames, np.stack(gt[1:3]) - 30)
    assert fps == 24


def test_invalid_alignment_and_split(tmp_path):
    row, _ = sample(tmp_path)
    with pytest.raises(ValueError, match="geometry"):
        paired_window(dict(row, operations=["low resolution"]))
    with pytest.raises(ValueError, match="geometry"):
        paired_window(dict(row, retained_indices=[1, 2, 3]))
    with pytest.raises(ValueError, match="at least two"):
        paired_window(row, 4, 2)
    with pytest.raises(ValueError, match="validation"):
        collect_window(None, dict(row, split="test"), [], None)


class Tool:
    def __init__(self, name, factor, offset):
        self.tool_name = name
        self.factor, self.offset = factor, offset
        self.calls = 0

    def run(self, frames):
        self.calls += 1
        for image in frames:
            image *= self.factor
            image += self.offset
        return frames


class Probe:
    def evaluate(self, frames, sample_stride, fps):
        return [[("blur", "medium"), ("noise", "medium")]]


class Ranker:
    def assess(self, frames, focus):
        return {"raw_score": float(frames[0].mean())}


def score(frames, reference):
    error = float(np.mean(np.abs(np.stack(frames).astype(float) - np.stack(reference))))
    return {"psnr": 100 - error, "ssim": 1 - error / 100}


def test_two_orders_use_same_source_and_export_distinct_evidence(tmp_path):
    row, _ = sample(tmp_path)
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/baseline_p0.yaml")
    cfg["agents"]["router"].update(type="offline", with_retrieval=False)
    a, b = Tool("A", 1, 2), Tool("B", 2, 0)
    loop = ThreeAgentLoop(cfg, identifier=Probe(), assessor=Ranker(),
                          toolbox={"video_denoising": [a], "video_deblurring": [b]})
    choices = select_tools(loop, [("noise", "A"), ("blur", "B")])
    case = collect_window(loop, row, choices, score)
    assert case["tool_calls"] == 4 and a.calls == b.calls == 2
    first, ab, second, ba = case["trials"]
    assert [t["path"] for t in case["trials"]] == [["A"], ["A", "B"], ["B"], ["B", "A"]]
    assert first["marginal_delta"]["psnr"] == pytest.approx(2)
    assert second["reflection_state"]["history"] == []
    assert ab["reflection_state"]["history"] == ["A"]
    assert ba["reflection_state"]["history"] == ["B"]
    assert ab["quality"]["psnr"] != ba["quality"]["psnr"]
    assert ab["branch"]["marginal_delta"]["psnr"] == pytest.approx(
        first["marginal_delta"]["psnr"] + ab["marginal_delta"]["psnr"])
    records = extract(json.loads(json.dumps([case], allow_nan=False)))["records"]
    assert len(records) == 6
    assert [r["parent"] for r in records if r["parent"]] == ["A", "B"]
    assert all(not r["retained"] for r in records)
    assert collect_window(loop, row, choices[:1], score)["tool_calls"] == 1
    with pytest.raises(ValueError, match="configured expert"):
        select_tools(loop, [("noise", "missing")])


def test_cli_collection_resume_and_build_experience(tmp_path, monkeypatch):
    import importlib.util
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    script = root / "scripts/run/collect_v4_trajectories.py"
    spec = importlib.util.spec_from_file_location("collect_v4_trajectories", script)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    sample(tmp_path)
    a, b = Tool("A", 1, 2), Tool("B", 2, 0)

    class Assessor(Ranker):
        def close(self):
            pass

    def build(cfg):
        return ThreeAgentLoop(cfg, identifier=Probe(), assessor=Assessor(),
                              toolbox={"video_denoising": [a], "video_deblurring": [b]})

    monkeypatch.setattr(entry, "ThreeAgentLoop", build)
    out = tmp_path / "traces"
    args = [str(script), "--manifest", str(tmp_path / "val.jsonl"),
            "--output", str(out), "--tool", "noise=A", "--tool", "blur=B"]
    monkeypatch.setattr(sys, "argv", args)
    entry.main()
    monkeypatch.setattr(sys, "argv", args + ["--resume"])
    entry.main()
    assert a.calls == b.calls == 2
    monkeypatch.setattr(sys, "argv", args + ["--resume", "--length", "3"])
    with pytest.raises(ValueError, match="protocol"):
        entry.main()
    library = tmp_path / "library.json"
    subprocess.run([sys.executable, "-B", str(root / "scripts/eval/build_reflection_experience.py"),
                    str(out / "trajectories.json"), "--output", str(library)], check=True)
    payload = json.loads(library.read_text())
    assert len(payload["records"]) == 6
    assert payload["protocol"]["windows"] == [[0, 5]]
    raw = json.loads((out / "trajectories.json").read_text())
    with pytest.raises(ValueError, match="protocol"):
        extract(raw["cases"], dict(raw["protocol"], metrics="other"))
    # Exercise the actual persisted retry path and detect stale aggregate output.
    failed = tmp_path / "failed"
    partial_args = [*args, "--output", str(failed), "--stratified", "--length", "4"]
    original_run = b.run

    def fail_child(frames):
        if int(frames[0][0, 5, 0]) == 22:
            raise RuntimeError("simulated child failure")
        return original_run(frames)

    with monkeypatch.context() as patch:
        patch.setattr(b, "run", fail_child)
        patch.setattr(sys, "argv", partial_args)
        with pytest.raises(RuntimeError, match="incomplete windows"):
            entry.main()
    aggregate = failed / "trajectories.json"
    assert json.loads(aggregate.read_text())["incomplete_windows"] == 1
    monkeypatch.setattr(sys, "argv", [*partial_args, "--resume"])
    entry.main()
    recovered = json.loads(aggregate.read_text())
    assert recovered["incomplete_windows"] == 0
    assert recovered["cases"][0]["tool_calls"] == 6
    assert len(extract(recovered["cases"], recovered["protocol"])["records"]) == 6
    a.calls = b.calls = 0
    monkeypatch.setattr(sys, "argv", args + ["--smoke"])
    entry.main()
    assert a.calls == b.calls == 2
    model = tmp_path / "weight.pt"
    model.write_bytes(b"first")
    a.cfg = {"checkpoint": str(model)}
    first_assets = entry.model_assets(build(load_config(root / "configs/baseline_p0.yaml")), [("x", a)])
    model.write_bytes(b"second")
    assert first_assets != entry.model_assets(build(load_config(root / "configs/baseline_p0.yaml")), [("x", a)])
    monkeypatch.setattr(sys, "argv", args + ["--resume"])
    with pytest.raises(ValueError, match="protocol"):
        entry.main()
    a.cfg = {"checkpoint": str(tmp_path / "missing")}
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        entry.main()


def test_stratification_balances_sources_and_marks_real_window_labels(tmp_path):
    row, _ = sample(tmp_path)
    segments = [{"input_start": 0, "input_end": 2, "operations": ["noise"], "severities": {"noise": "low"}},
                {"input_start": 2, "input_end": 5, "operations": ["noise", "blur"],
                     "severities": {"noise": "low", "blur": "high"}}]
    rows = [dict(row, id=str(i), source_group=str(i), segments=segments) for i in range(3)]
    samples = sample_windows(rows, stratified=True, seed=3, length=2)
    assert samples == sample_windows(rows, stratified=True, seed=3, length=2)
    assert distribution(samples[:3])["sources"] == {"0": 1, "1": 1, "2": 1}
    assert distribution(samples)["interval"] == {"transition": 3, "stable": 6}
    assert distribution(samples)["severity"] == {"low": 3, "high": 6}
    assert distribution(samples)["composition"] == {"single": 3, "compound": 6}
    assert all(s["window"] == [1, 3] for _, s in samples if s["interval"] == "transition")
    with pytest.raises(ValueError, match="length"):
        sample_windows(rows, stratified=True)


@pytest.mark.parametrize("retries", [0, 1])
def test_branch_failure_resume_keeps_other_order(tmp_path, retries):
    row, _ = sample(tmp_path)
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/baseline_p0.yaml")
    cfg["agents"]["router"].update(type="offline", with_retrieval=False)

    class Flaky(Tool):
        failed = False

        def run(self, frames):
            if not self.failed:
                self.failed = True
                raise RuntimeError("transient")
            return super().run(frames)

    a, b = Tool("A", 1, 2), Flaky("B", 2, 0)
    loop = ThreeAgentLoop(cfg, identifier=Probe(), assessor=Ranker(),
                          toolbox={"video_denoising": [a], "video_deblurring": [b]})
    selected = select_tools(loop, [("noise", "A"), ("blur", "B")])
    snapshots = []
    case = collect_window(loop, row, selected, score, retries=retries,
                          checkpoint=lambda c: snapshots.append(json.dumps(c)))
    assert case["errors"][0]["path"] == ["A", "B"]
    assert len(json.loads(snapshots[0])["trials"]) == 1
    if not retries:
        assert case["missing_paths"] == [["A", "B"]]
        assert len(extract([case])["records"]) == 4
        a.offset = 3
        mismatch = collect_window(loop, row, selected, score, previous=case)
        assert not mismatch["complete"] and "differs" in mismatch["errors"][-1]["message"]
        a.offset = 2
        case = collect_window(loop, row, selected, score, previous=json.loads(snapshots[-1]))
    assert case["complete"] and case["tool_calls"] == (5 if retries else 6)
    assert len(case["trials"]) == 4 and len(extract([case])["records"]) == 6
