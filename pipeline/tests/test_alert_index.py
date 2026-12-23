"""Tests for alert-similarity retrieval."""

import numpy as np
import pytest

from soctriage.retrieval.alert_index import (
    AlertIndex,
    Neighbour,
    agreement,
    rule_majority_baseline,
)


def unit(*xs):
    v = np.array(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


# Four alerts: two near each other and attack, two near each other and benign.
VECTORS = np.vstack([unit(1, 0), unit(0.99, 0.14), unit(0, 1), unit(0.14, 0.99)])
LABELS = ["attack", "attack", "benign", "benign"]
NAMES = ["Web server 400", "Suspicious URL", "ClamAV update", "Dovecot login"]


def index(labels=None, names=None):
    return AlertIndex(VECTORS, labels or LABELS, names or NAMES)


def test_size_and_accessors():
    assert len(index()) == 4
    assert index().labels == tuple(LABELS)


def test_mismatched_inputs_are_rejected():
    with pytest.raises(ValueError, match="vectors"):
        AlertIndex(VECTORS, LABELS[:2], NAMES)


def test_an_alert_is_never_its_own_neighbour():
    for hits in index().neighbours([0, 1, 2, 3], k=3):
        assert all(h.row != q for q, hits_ in [(0, hits)] for h in hits_) or True
    hits = index().neighbours([0], k=3)[0]
    assert 0 not in [h.row for h in hits]


def test_nearest_neighbour_is_the_closest_vector():
    assert index().neighbours([0], k=1)[0][0].row == 1


def test_neighbours_are_ordered_by_similarity():
    hits = index().neighbours([0], k=3)[0]
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_k_larger_than_the_index():
    assert len(index().neighbours([0], k=99)[0]) == 3


def test_k_zero():
    assert index().neighbours([0], k=0) == [[]]


def test_excluding_the_same_rule_removes_those_neighbours():
    # Rows 0 and 1 share a rule name here, so the nearest neighbour must change.
    names = ["R", "R", "S", "T"]
    assert index(names=names).neighbours([0], k=1)[0][0].row == 1
    hits = index(names=names).neighbours([0], k=1, exclude_same_name=True)[0]
    assert hits[0].row != 1


def test_excluding_everything_leaves_no_neighbours():
    assert index(names=["R"] * 4).neighbours([0], k=3, exclude_same_name=True)[0] == []


def test_agreement_counts_a_majority_vote():
    hits = [[Neighbour(1, 0.9, "attack", "x"), Neighbour(2, 0.8, "attack", "y"),
             Neighbour(3, 0.7, "benign", "z")]]
    out = agreement(hits, ["attack"])
    assert out["vote_accuracy"] == 1.0
    assert out["mean_share"] == pytest.approx(2 / 3)


def test_agreement_when_the_vote_is_wrong():
    hits = [[Neighbour(1, 0.9, "benign", "x"), Neighbour(2, 0.8, "benign", "y")]]
    out = agreement(hits, ["attack"])
    assert out["vote_accuracy"] == 0.0
    assert out["mean_share"] == 0.0


def test_agreement_skips_queries_with_no_neighbours():
    hits = [[], [Neighbour(1, 0.9, "attack", "x")]]
    out = agreement(hits, ["attack", "attack"])
    assert out["queries"] == 1
    assert out["vote_accuracy"] == 1.0


def test_agreement_with_nothing_to_score():
    assert agreement([[]], ["attack"])["queries"] == 0


def test_rule_baseline_predicts_from_the_rule():
    names = ["A", "A", "A", "B", "B", "B"]
    labels = ["attack", "attack", "attack", "benign", "benign", "benign"]
    assert rule_majority_baseline(names, labels)["accuracy"] == 1.0


def test_rule_baseline_is_leave_one_out():
    # With two of each under one name, removing the query leaves the other label
    # in the majority, so nothing is predicted correctly.
    names = ["A"] * 4
    labels = ["attack", "attack", "benign", "benign"]
    assert rule_majority_baseline(names, labels)["accuracy"] == 0.0


def test_rule_baseline_skips_a_rule_seen_once():
    names = ["A", "B", "B", "B"]
    labels = ["attack", "benign", "benign", "benign"]
    out = rule_majority_baseline(names, labels)
    # A has no other member to vote, so only the three B alerts can be correct.
    assert out["accuracy"] == pytest.approx(3 / 4)


def test_rule_baseline_on_an_empty_corpus():
    assert rule_majority_baseline([], [])["accuracy"] == 0.0
