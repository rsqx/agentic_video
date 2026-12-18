"""CPU-only tests for the pooled FineVD + LSVQ validation manifest."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def builder():
    spec = importlib.util.spec_from_file_location(
        "build_mixed_val", ROOT / "scripts/data/build_mixed_val_manifest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def corpus(tmp_path, name, dataset, mos_values):
    """A manifest whose videos exist as empty files (the builder only stats them)."""
    videos = tmp_path / f"{name}-videos"
    videos.mkdir()
    rows = []
    for index, mos in enumerate(mos_values):
        video = videos / f"{name}-{index}.mp4"
        video.write_bytes(b"")
        rows.append({"video": str(video), "mos": mos, "dataset": dataset})
    return write(tmp_path / f"{name}.jsonl", rows)


def test_lsvq_rows_get_their_own_cache_root(tmp_path, builder):
    """LSVQ must never fall into FineVD's stem-keyed cache directory."""
    finevd = corpus(tmp_path, "finevd", "FineVD", [10.0, 50.0])
    lsvq = corpus(tmp_path, "lsvq", "LSVQ", [20.0, 40.0, 60.0, 80.0])
    cache = tmp_path / "lsvq-cache"
    cache.mkdir()
    for index in range(4):
        (cache / f"lsvq-{index}.pt").write_bytes(b"")
    out = builder.build(finevd, lsvq, tmp_path / "mixed",
                        lsvq_samples=4, lsvq_cache_dir=cache)
    rows = [json.loads(line) for line in (out / "val.jsonl").read_text().splitlines()]
    lsvq_rows = [row for row in rows if row["dataset"] == "LSVQ"]
    finevd_rows = [row for row in rows if row["dataset"] == "FineVD"]
    assert len(lsvq_rows) == 4 and len(finevd_rows) == 2
    assert all(row["cache_dir"] == str(cache.resolve()) for row in lsvq_rows)
    assert all("cache" not in row and "cache_dir" not in row for row in finevd_rows)


def test_missing_cache_entries_warn_instead_of_failing(tmp_path, builder, capsys):
    """The manifest feeds the cache build, so it cannot require the cache first."""
    finevd = corpus(tmp_path, "finevd", "FineVD", [10.0])
    lsvq = corpus(tmp_path, "lsvq", "LSVQ", [20.0, 40.0])
    cache = tmp_path / "lsvq-cache"
    cache.mkdir()
    (cache / "lsvq-0.pt").write_bytes(b"")
    out = builder.build(finevd, lsvq, tmp_path / "mixed", lsvq_samples=2,
                        lsvq_cache_dir=cache)
    assert "1/2 LSVQ rows have no cache entry" in capsys.readouterr().out
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["cache_ready"] == 1


def test_without_a_cache_root_rows_opt_out(tmp_path, builder):
    finevd = corpus(tmp_path, "finevd", "FineVD", [10.0])
    lsvq = corpus(tmp_path, "lsvq", "LSVQ", [20.0, 40.0])
    out = builder.build(finevd, lsvq, tmp_path / "mixed", lsvq_samples=2)
    rows = [json.loads(line) for line in (out / "val.jsonl").read_text().splitlines()]
    assert all(row.get("cache") is False for row in rows if row["dataset"] == "LSVQ")


def test_rows_are_interleaved_so_prefixes_stay_mixed(tmp_path, builder):
    """A partial validation pass must not be biased toward one corpus."""
    finevd = corpus(tmp_path, "finevd", "FineVD", [10.0, 20.0, 30.0])
    lsvq = corpus(tmp_path, "lsvq", "LSVQ", [40.0, 50.0])
    out = builder.build(finevd, lsvq, tmp_path / "mixed", lsvq_samples=2)
    rows = [json.loads(line) for line in (out / "val.jsonl").read_text().splitlines()]
    assert [row["dataset"] for row in rows[:4]] == ["FineVD", "LSVQ", "FineVD", "LSVQ"]


def test_sample_is_stratified_over_the_mos_range(builder):
    """Every decile of the corpus must be represented in the drawn sample."""
    rows = [{"video": f"v{index}.mp4", "mos": float(index), "dataset": "LSVQ"}
            for index in range(100)]
    drawn = builder.stratified_sample(rows, 20, seed=0)
    assert len(drawn) == 20
    deciles = {min(int(row["mos"]) * 10 // 100, 9) for row in drawn}
    assert deciles == set(range(10)), "a whole decile is missing from the sample"


def test_sample_requesting_everything_returns_everything(builder):
    rows = [{"video": f"v{i}.mp4", "mos": float(i), "dataset": "LSVQ"} for i in range(5)]
    assert len(builder.stratified_sample(rows, 5, seed=0)) == 5
    assert len(builder.stratified_sample(rows, 99, seed=0)) == 5


def test_sample_is_reproducible(builder):
    rows = [{"video": f"v{i}.mp4", "mos": float(i), "dataset": "LSVQ"} for i in range(200)]
    first = builder.stratified_sample(rows, 30, seed=3)
    again = builder.stratified_sample(rows, 30, seed=3)
    assert [row["video"] for row in first] == [row["video"] for row in again]


def test_refuses_an_existing_output_directory(tmp_path, builder):
    finevd = corpus(tmp_path, "finevd", "FineVD", [10.0])
    lsvq = corpus(tmp_path, "lsvq", "LSVQ", [20.0])
    (tmp_path / "mixed").mkdir()
    with pytest.raises(FileExistsError):
        builder.build(finevd, lsvq, tmp_path / "mixed", lsvq_samples=1)


def test_rejects_a_row_with_the_wrong_corpus_tag(tmp_path, builder):
    finevd = corpus(tmp_path, "finevd", "FineVD", [10.0])
    lsvq = corpus(tmp_path, "lsvq", "FineVD", [20.0])
    with pytest.raises(ValueError, match="expected dataset LSVQ"):
        builder.build(finevd, lsvq, tmp_path / "mixed", lsvq_samples=1)


def test_rejects_videos_shared_between_the_corpora(tmp_path, builder):
    video = tmp_path / "shared.mp4"
    video.write_bytes(b"")
    finevd = write(tmp_path / "finevd.jsonl",
                   [{"video": str(video), "mos": 10.0, "dataset": "FineVD"}])
    lsvq = write(tmp_path / "lsvq.jsonl",
                 [{"video": str(video), "mos": 20.0, "dataset": "LSVQ"}])
    with pytest.raises(ValueError, match="appear in both corpora"):
        builder.build(finevd, lsvq, tmp_path / "mixed", lsvq_samples=1)
