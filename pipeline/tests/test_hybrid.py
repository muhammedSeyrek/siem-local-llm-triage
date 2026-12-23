"""Tests for lexical retrieval and rank fusion."""

import pytest

from soctriage.retrieval.flat_index import Hit
from soctriage.retrieval.hybrid import BM25Index, reciprocal_rank_fusion, tokenize

IDS = ["T1046", "T1595.003", "T1110", "T1071.004"]
TEXTS = [
    "Network Service Discovery. Adversaries scan remote hosts for running services and open ports.",
    "Wordlist Scanning. Adversaries probe web infrastructure with wordlists of common directory names.",
    "Brute Force. Adversaries guess passwords repeatedly against an authentication service.",
    "DNS. Adversaries tunnel command and control traffic inside DNS queries.",
]


def index(**kw):
    return BM25Index(IDS, TEXTS, **kw)


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("The Adversaries SCAN a Host") == ["adversaries", "scan", "host"]


def test_tokenize_keeps_digits():
    # Statuses, ports and technique ids carry signal.
    assert "404" in tokenize("web server 404 error")


def test_tokenize_splits_paths():
    assert "includes" in tokenize("GET /wp-includes/js/dist")


def test_tokenize_drops_single_characters():
    assert tokenize("a b cd") == ["cd"]


def test_a_rare_term_outranks_a_common_one():
    hits = index().search("wordlist directory probe", k=1)
    assert hits[0].technique_id == "T1595.003"


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("scan remote hosts open ports", "T1046"),
        ("guess passwords authentication", "T1110"),
        ("dns tunnel command and control", "T1071.004"),
    ],
)
def test_queries_reach_their_technique(query, expected):
    assert index().search(query, k=1)[0].technique_id == expected


def test_results_are_ordered_by_score():
    hits = index().search("adversaries scan", k=4)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_documents_with_no_matching_term_are_not_returned():
    hits = index().search("kerberos golden ticket", k=4)
    assert hits == []


def test_empty_query_returns_nothing():
    assert index().search("", k=3) == []
    assert index().search("the a of", k=3) == []


def test_k_is_respected():
    assert len(index().search("adversaries", k=2)) <= 2
    assert index().search("adversaries", k=0) == []


def test_ties_break_deterministically():
    first = [h.technique_id for h in index().search("adversaries", k=4)]
    second = [h.technique_id for h in index().search("adversaries", k=4)]
    assert first == second


def test_mismatched_inputs_are_rejected():
    with pytest.raises(ValueError, match="texts"):
        BM25Index(IDS, TEXTS[:2])


def test_batch_matches_single_queries():
    queries = ["scan ports", "guess passwords"]
    assert index().search_batch(queries, k=2) == [index().search(q, k=2) for q in queries]


def test_names_and_tactics_are_attached():
    bm = BM25Index(IDS, TEXTS, names={"T1046": "Network Service Discovery"},
                   tactics={"T1046": ("discovery",)})
    hit = bm.search("scan remote hosts open ports", k=1)[0]
    assert hit.name == "Network Service Discovery"
    assert hit.tactics == ("discovery",)


# --- fusion ---------------------------------------------------------------

def hits(*ids):
    return [Hit(technique_id=i, score=1.0) for i in ids]


def test_fusion_prefers_a_first_place_over_two_second_places():
    """RRF is convex in rank, so first-and-third beats second-and-second.

    This is the method working as intended, and it is the reason the comparison
    in evaluate.py matters: fusing a useful retriever with a useless one
    promotes the useless one's top hit.
    """
    dense = hits("A", "B", "C")
    lexical = hits("C", "B", "A")
    fused = [h.technique_id for h in reciprocal_rank_fusion([dense, lexical], k=3)]
    assert fused[-1] == "B"
    assert set(fused[:2]) == {"A", "C"}


def test_fusion_promotes_a_technique_both_retrievers_rank_above_the_rest():
    dense = hits("B", "A", "C")
    lexical = hits("B", "C", "A")
    fused = [h.technique_id for h in reciprocal_rank_fusion([dense, lexical], k=3)]
    assert fused[0] == "B"


def test_fusion_keeps_a_technique_only_one_retriever_found():
    fused = [h.technique_id for h in reciprocal_rank_fusion([hits("A"), hits("B")], k=2)]
    assert set(fused) == {"A", "B"}


def test_fusion_ignores_incomparable_score_scales():
    # BGE similarities sit near 0.6; BM25 scores are unbounded. Fusion reads
    # positions only, so a large lexical score cannot swamp the dense ranking.
    dense = [Hit("A", 0.61), Hit("B", 0.60)]
    lexical = [Hit("B", 98.0), Hit("A", 97.0)]
    fused = reciprocal_rank_fusion([dense, lexical], k=2)
    assert {h.technique_id for h in fused} == {"A", "B"}
    assert fused[0].score == pytest.approx(fused[1].score, abs=1e-9)


def test_fusion_with_k_zero_or_no_rankings():
    assert reciprocal_rank_fusion([hits("A")], k=0) == []
    assert reciprocal_rank_fusion([], k=3) == []


def test_fusion_preserves_names():
    named = [Hit("A", 1.0, name="Brute Force", tactics=("credential-access",))]
    bare = [Hit("A", 1.0)]
    fused = reciprocal_rank_fusion([bare, named], k=1)[0]
    assert fused.name == "Brute Force"
