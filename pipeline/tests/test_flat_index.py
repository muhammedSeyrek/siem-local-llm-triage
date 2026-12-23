"""Tests for flat retrieval."""

import numpy as np
import pytest

from soctriage.attack_kb.build_kb import Technique
from soctriage.retrieval.flat_index import FlatIndex


def unit(*xs):
    v = np.array(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


IDS = ["T1110", "T1059", "T1190", "T1071"]
VECTORS = np.vstack([unit(1, 0, 0), unit(0, 1, 0), unit(0, 0, 1), unit(1, 1, 0)])

CATALOG = {
    "T1110": Technique("T1110", "Brute Force", False, None, ("credential-access",),
                       ("Linux",), "", "", ""),
    "T1059": Technique("T1059", "Command and Scripting Interpreter", False, None,
                       ("execution",), ("Linux",), "", "", ""),
}


def index(catalog=None):
    return FlatIndex(VECTORS, IDS, catalog)


def test_reports_its_size_and_dimension():
    assert len(index()) == 4
    assert index().dim == 3


def test_nearest_is_the_matching_vector():
    hits = index().search(unit(1, 0, 0), k=1)
    assert [h.technique_id for h in hits] == ["T1110"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-6)


def test_results_are_ordered_best_first():
    hits = index().search(unit(1, 0, 0), k=4)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert hits[0].technique_id == "T1110"
    assert hits[1].technique_id == "T1071"  # the (1,1,0) vector


def test_k_larger_than_the_index_returns_everything():
    assert len(index().search(unit(1, 0, 0), k=99)) == 4


def test_k_zero_and_negative():
    assert index().search(unit(1, 0, 0), k=0) == []
    assert index().search(unit(1, 0, 0), k=-1) == []


def test_minimum_score_filters():
    hits = index().search(unit(1, 0, 0), k=4, min_score=0.9)
    assert [h.technique_id for h in hits] == ["T1110"]


def test_scores_are_cosine_similarity():
    # (1,0,0) against the normalised (1,1,0) is 1/sqrt(2).
    hits = index().search(unit(1, 0, 0), k=4)
    by_id = {h.technique_id: h.score for h in hits}
    assert by_id["T1071"] == pytest.approx(1 / np.sqrt(2), abs=1e-6)
    assert by_id["T1059"] == pytest.approx(0.0, abs=1e-6)


def test_catalog_fields_are_attached_when_available():
    hit = index(CATALOG).search(unit(1, 0, 0), k=1)[0]
    assert hit.name == "Brute Force"
    assert hit.tactics == ("credential-access",)


def test_missing_catalog_leaves_the_fields_empty():
    hit = index().search(unit(1, 0, 0), k=1)[0]
    assert hit.technique_id == "T1110"
    assert hit.name == ""


def test_batch_matches_single_query_results():
    queries = np.vstack([unit(1, 0, 0), unit(0, 1, 0), unit(0, 0, 1)])
    batch = index().search_batch(queries, k=2)
    singles = [index().search(q, k=2) for q in queries]
    assert batch == singles


def test_batch_accepts_a_single_row():
    assert len(index().search_batch(unit(1, 0, 0), k=2)) == 1


def test_batch_honours_the_minimum_score():
    queries = np.vstack([unit(1, 0, 0), unit(0, 1, 0)])
    out = index().search_batch(queries, k=4, min_score=0.99)
    assert [[h.technique_id for h in row] for row in out] == [["T1110"], ["T1059"]]


def test_batch_with_k_zero():
    assert index().search_batch(np.vstack([unit(1, 0, 0)]), k=0) == [[]]


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        (np.zeros(4, dtype=np.float32), "2-D"),            # one dimension
        (np.zeros((2, 2), dtype=np.float32), "technique"),  # too few rows for the ids
        (np.zeros((4, 4, 4), dtype=np.float32), "2-D"),     # three dimensions
    ],
)
def test_malformed_matrices_are_rejected(bad, match):
    with pytest.raises(ValueError, match=match):
        FlatIndex(bad, IDS)


def test_any_dimension_is_fine_as_long_as_the_rows_match():
    # 384 in production, but the index does not care.
    assert FlatIndex(np.zeros((4, 2), dtype=np.float32), IDS).dim == 2


def test_query_dimension_must_match():
    with pytest.raises(ValueError, match="dimension"):
        index().search(np.zeros(5, dtype=np.float32), k=1)
    with pytest.raises(ValueError, match="dimension"):
        index().search_batch(np.zeros((2, 5), dtype=np.float32), k=1)


def test_vector_count_must_match_the_ids():
    with pytest.raises(ValueError, match="technique ids"):
        FlatIndex(VECTORS, IDS[:2])


def test_search_text_uses_the_injected_encoder():
    def encoder(texts):
        return np.vstack([unit(1, 0, 0) if "brute" in t else unit(0, 1, 0) for t in texts])
    out = index(CATALOG).search_text(["a brute force attempt", "a script ran"], encoder, k=1)
    assert [row[0].technique_id for row in out] == ["T1110", "T1059"]
