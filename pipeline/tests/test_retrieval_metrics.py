"""Tests for retrieval metrics."""

import pytest

from soctriage.metrics.retrieval import (
    evaluate,
    expand_with_parents,
    hit_at_k,
    ndcg_at_k,
    parent_of,
    recall_at_k,
    reciprocal_rank,
)

REL = {"T1595.003", "T1083"}


@pytest.mark.parametrize(("tid", "parent"),
                         [("T1595.003", "T1595"), ("T1595", "T1595"), ("T1110.001", "T1110")])
def test_parent_of(tid, parent):
    assert parent_of(tid) == parent


def test_expand_with_parents():
    assert expand_with_parents({"T1595.003"}) == {"T1595.003", "T1595"}


@pytest.mark.parametrize(
    ("ranked", "k", "expected"),
    [
        (["T1595.003", "T1046"], 1, 1.0),
        (["T1046", "T1595.003"], 1, 0.0),
        (["T1046", "T1595.003"], 2, 1.0),
        (["T1046", "T1021"], 3, 0.0),
    ],
)
def test_hit_at_k(ranked, k, expected):
    assert hit_at_k(ranked, REL, k) == expected


def test_hit_is_about_the_prompt_window_not_the_whole_ranking():
    # The prompt carries k techniques; a relevant one at position 9 does not help.
    ranked = ["T1021"] * 8 + ["T1083"]
    assert hit_at_k(ranked, REL, 3) == 0.0
    assert hit_at_k(ranked, REL, 9) == 1.0


def test_recall_counts_the_relevant_set():
    assert recall_at_k(["T1595.003", "T1083"], REL, 2) == 1.0
    assert recall_at_k(["T1595.003", "T1021"], REL, 2) == 0.5
    assert recall_at_k(["T1021", "T1046"], REL, 2) == 0.0


def test_lenient_matching_accepts_a_sibling_or_parent():
    assert hit_at_k(["T1595"], REL, 1) == 0.0
    assert hit_at_k(["T1595"], REL, 1, lenient=True) == 1.0
    assert hit_at_k(["T1595.001"], REL, 1, lenient=True) == 1.0


def test_lenient_recall_does_not_exceed_one():
    assert recall_at_k(["T1595", "T1595.001", "T1595.002"], REL, 3, lenient=True) == 0.5


def test_reciprocal_rank():
    assert reciprocal_rank(["T1083"], REL) == 1.0
    assert reciprocal_rank(["T1021", "T1083"], REL) == 0.5
    assert reciprocal_rank(["T1021", "T1046", "T1083"], REL) == pytest.approx(1 / 3)
    assert reciprocal_rank(["T1021", "T1046"], REL) == 0.0


def test_ndcg_rewards_putting_a_relevant_technique_first():
    first = ndcg_at_k(["T1083", "T1021", "T1046"], REL, 3)
    third = ndcg_at_k(["T1021", "T1046", "T1083"], REL, 3)
    assert first > third > 0.0


def test_ndcg_is_one_when_the_ranking_is_ideal():
    assert ndcg_at_k(["T1595.003", "T1083"], REL, 2) == pytest.approx(1.0)


def test_ndcg_is_zero_without_a_hit():
    assert ndcg_at_k(["T1021", "T1046"], REL, 2) == 0.0


@pytest.mark.parametrize("metric", [hit_at_k, recall_at_k, ndcg_at_k])
def test_empty_relevant_set_scores_zero(metric):
    assert metric(["T1083"], set(), 3) == 0.0


@pytest.mark.parametrize("k", [0, -1])
def test_non_positive_k(k):
    assert hit_at_k(["T1083"], REL, k) == 0.0
    assert recall_at_k(["T1083"], REL, k) == 0.0
    assert ndcg_at_k(["T1083"], REL, k) == 0.0


def test_evaluate_averages_over_queries():
    rows = [(["T1083", "T1021"], REL), (["T1021", "T1046"], REL)]
    s = evaluate(rows, ks=(1, 2))
    assert s.queries == 2
    assert s.hit[1] == 0.5
    assert s.hit[2] == 0.5
    assert s.mrr == 0.5


def test_queries_without_ground_truth_are_skipped_not_scored_zero():
    # Otherwise the retriever looks worse the more unlabelled alerts a split holds.
    rows = [(["T1083"], REL), (["T1021"], set()), (["T1021"], set())]
    s = evaluate(rows, ks=(1,))
    assert s.queries == 1
    assert s.hit[1] == 1.0


def test_evaluate_with_no_scorable_rows():
    s = evaluate([(["T1083"], set())], ks=(1,))
    assert s.queries == 0
    assert s.as_dict()["mrr"] == 0.0


def test_lenient_evaluation_is_at_least_as_high_as_strict():
    rows = [(["T1595", "T1021"], REL), (["T1595.001"], REL)]
    strict = evaluate(rows, ks=(3,))
    lenient = evaluate(rows, ks=(3,), lenient=True)
    assert lenient.hit[3] >= strict.hit[3]
    assert lenient.mrr >= strict.mrr


def test_as_dict_shape():
    d = evaluate([(["T1083"], REL)], ks=(1, 3)).as_dict()
    assert set(d) == {"queries", "mrr", "hit_at_k", "recall_at_k", "ndcg_at_k"}
    assert set(d["hit_at_k"]) == {"1", "3"}
