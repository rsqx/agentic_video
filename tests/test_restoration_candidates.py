"""Protocol tests for the restoration-candidate proxy dataset.

Two properties carry the meaning of this corpus, and both are tested by trying
to violate them:

* **grouped by source** — a candidate split by row lets near-duplicate content
  appear on both sides, so the split is proven to keep sources whole;
* **labels are not pooled** — human MOS and a no-reference pseudo-label are
  different scales. A function that averages them produces a number that means
  nothing, so ``evaluate_groups`` refuses rather than rounding the difference
  away.
"""
import pytest

from baseline.data.restoration_candidates import (DATASET_NAME, CandidateDataError,
                                                  assert_dataset_name, candidate_record,
                                                  evaluate_groups, group_by_source,
                                                  ranking_groups)


def _record(source, group=None, label_source="none", label=None, rank=None, name="cand"):
    return candidate_record(
        group_id=group or f"{source}-degraded", source=source, degraded=f"/d/{source}.mp4",
        candidate=f"/c/{source}-{name}.mp4",
        tool={"task": "denoising", "name": name},
        label_source=label_source, label=label, rank=rank)


def _corpus(sources=6, per_group=3):
    rows = []
    for source in (f"src{index}" for index in range(sources)):
        for index in range(per_group):
            rows.append(candidate_record(
                group_id=f"{source}-deg", source=source, degraded=f"/d/{source}.mp4",
                candidate=f"/c/{source}-{index}.mp4",
                tool={"task": "denoising", "name": f"tool{index}"},
                label_source="human_mos", label=60.0 + index, rank=index))
    return rows


# --- dataset identity --------------------------------------------------

def test_the_corpus_is_not_called_after_the_paper_dataset():
    for name in ("Res-VQ", "res_vq", "my ResVQ copy"):
        with pytest.raises(CandidateDataError, match="paper dataset name"):
            assert_dataset_name(name)
    assert assert_dataset_name(DATASET_NAME) == DATASET_NAME
    assert "Res" not in DATASET_NAME


def test_records_are_never_paper_comparable():
    assert _record("src0")["paper_comparable"] is False
    assert _record("src0")["dataset_name"] == DATASET_NAME


# --- label provenance --------------------------------------------------

def test_unlabelled_candidate_cannot_carry_a_label():
    with pytest.raises(CandidateDataError, match="cannot carry a label"):
        _record("src0", label_source="none", label=80.0)


def test_label_sources_require_labels_of_the_right_kind():
    with pytest.raises(CandidateDataError, match="requires a numeric label"):
        _record("src0", label_source="human_mos", label=None)
    with pytest.raises(CandidateDataError, match="0-100"):
        _record("src0", label_source="human_mos", label=101.0)
    with pytest.raises(CandidateDataError, match="requires a numeric label"):
        _record("src0", label_source="iqa_pseudo", label="high")
    row = _record("src0", label_source="iqa_pseudo", label=0.42)
    assert row["label_source"] == "iqa_pseudo" and row["label"] == 0.42


def test_unknown_label_source_is_refused():
    with pytest.raises(CandidateDataError, match="label_source must be one of"):
        _record("src0", label_source="vlm_guess", label=1.0)


def test_rank_only_exists_for_human_labels():
    with pytest.raises(CandidateDataError, match="only meaningful for human labels"):
        _record("src0", label_source="iqa_pseudo", label=0.5, rank=0)
    assert _record("src0", label_source="human_mos", label=70.0, rank=0)["rank_within_group"] == 0


def test_tool_information_is_required():
    with pytest.raises(CandidateDataError, match="tool.task is required"):
        candidate_record(group_id="g", source="s", degraded="/d", candidate="/c",
                         tool={"name": "x"}, label_source="none")
    with pytest.raises(CandidateDataError, match="tool.name is required"):
        candidate_record(group_id="g", source="s", degraded="/d", candidate="/c",
                         tool={"task": "denoising"}, label_source="none")


# --- grouped split -----------------------------------------------------

def test_split_keeps_every_source_whole():
    rows = _corpus(sources=10, per_group=3)
    splits = group_by_source(rows, seed=3)
    # Each record appears once, and its source appears on exactly one split.
    placement = {}
    for name, members in splits.items():
        for row in members:
            placement.setdefault(row["source"], set()).add(name)
    assert all(len(names) == 1 for names in placement.values())
    assert {row["candidate"] for members in splits.values() for row in members} == {
        row["candidate"] for row in rows}
    assert sum(len(members) for members in splits.values()) == len(rows)


def test_split_is_reproducible_for_one_seed_and_differs_across_seeds():
    rows = _corpus(sources=10)
    first = {n: [r["source"] for r in m] for n, m in group_by_source(rows, seed=1).items()}
    again = {n: [r["source"] for r in m] for n, m in group_by_source(rows, seed=1).items()}
    other = {n: [r["source"] for r in m] for n, m in group_by_source(rows, seed=2).items()}
    assert first == again
    assert first != other


def test_split_needs_at_least_three_sources():
    with pytest.raises(CandidateDataError, match="at least three independent sources"):
        group_by_source(_corpus(sources=2))


def test_split_fractions_must_sum_to_one():
    with pytest.raises(ValueError, match="must sum to one"):
        group_by_source(_corpus(), fractions=(0.5, 0.2, 0.2))


# --- same-group ranking ------------------------------------------------

def test_ranking_groups_refuse_a_group_that_mixes_sources():
    rows = _corpus(sources=2)
    rows[0]["group_id"] = rows[1]["group_id"] = "shared"
    rows[0]["source"], rows[1]["source"] = "src0", "src1"
    with pytest.raises(CandidateDataError, match="mixes sources"):
        ranking_groups(rows)


def test_rank_is_only_defined_inside_one_group():
    groups = ranking_groups(_corpus(sources=3, per_group=2))
    assert len(groups) == 3
    for group in groups.values():
        assert len({row["source"] for row in group}) == 1


def test_human_and_pseudo_labels_are_never_pooled():
    human = _record("src0", group="g1", label_source="human_mos", label=80.0, rank=0)
    pseudo = _record("src0", group="g1", label_source="iqa_pseudo", label=0.7)
    with pytest.raises(CandidateDataError, match="mixes label sources"):
        evaluate_groups({"g1": [human, pseudo]}, lambda members: {"ndcg": 1.0})


def test_evaluation_reports_each_label_kind_separately():
    groups = {
        "human": [_record("s0", "human", label_source="human_mos", label=90.0, rank=0),
                  _record("s0", "human", label_source="human_mos", label=60.0, rank=1,
                          name="cand2")],
        "pseudo": [_record("s1", "pseudo", label_source="iqa_pseudo", label=0.3),
                   _record("s1", "pseudo", label_source="iqa_pseudo", label=0.8, name="cand2")],
        "bare": [_record("s2", "bare")],
    }
    report = evaluate_groups(groups, lambda members: {"ndcg": 0.5})
    assert set(report) == {"human_mos", "iqa_pseudo", "none"}
    assert report["human_mos"]["human"]["status"] == "ok"
    assert report["iqa_pseudo"]["pseudo"]["status"] == "ok"
    assert report["none"]["bare"] == {"status": "unlabelled", "samples": 1}


def test_a_group_with_one_candidate_is_not_ranked():
    report = evaluate_groups({"g": [_record("s0", "g", label_source="human_mos", label=50.0)]},
                             lambda members: {"ndcg": 1.0})
    assert report["human_mos"]["g"]["status"] == "too_few_candidates"
