"""Retrieval metrics, scored against a relevant set.

Retrieval is measured on its own, before and independently of anything the
language model does. If the retriever is not putting a usable technique in the
top k, a classification result tells you nothing about the model: it tells you
the context was wrong.

Ground truth is a set, not a single identifier. An alert raised during a
directory brute force can reasonably be grounded in wordlist scanning or in file
and directory discovery, so retrieving either counts. The sets are small and
written out with their reasoning in corpus/annotation/attack_phase_techniques.yaml.

Parent matching is reported separately rather than folded in. ATT&CK
sub-techniques share a parent, and counting T1595 as a hit for T1595.003 is a
defensible choice that changes the numbers, so both are reported and the paper
can state which it uses.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

__all__ = ["hit_at_k", "recall_at_k", "reciprocal_rank", "ndcg_at_k",
           "parent_of", "expand_with_parents", "RetrievalScores", "evaluate"]


def parent_of(technique_id: str) -> str:
    """`T1595.003` to `T1595`. A parent technique is its own parent."""
    return technique_id.split(".", 1)[0]


def expand_with_parents(ids: Iterable[str]) -> set[str]:
    out: set[str] = set()
    for i in ids:
        out.add(i)
        out.add(parent_of(i))
    return out


def _match(ranked: Sequence[str], relevant: set[str], lenient: bool) -> list[bool]:
    if lenient:
        wanted = expand_with_parents(relevant)
        return [r in wanted or parent_of(r) in wanted for r in ranked]
    return [r in relevant for r in ranked]


def hit_at_k(ranked: Sequence[str], relevant: set[str], k: int,
             lenient: bool = False) -> float:
    """1 if any relevant technique is in the top k, else 0.

    This is the number that matters operationally: the prompt carries k
    techniques, and what counts is whether a usable one is among them.
    """
    if not relevant or k <= 0:
        return 0.0
    return 1.0 if any(_match(ranked[:k], relevant, lenient)) else 0.0


def _covers(retrieved: str, target: str, lenient: bool) -> bool:
    if retrieved == target:
        return True
    return lenient and parent_of(retrieved) == parent_of(target)


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int,
                lenient: bool = False) -> float:
    """Fraction of the relevant set covered by the top k.

    A relevant technique is covered when the top k holds it, or, in lenient
    mode, any technique sharing its parent.
    """
    if not relevant or k <= 0:
        return 0.0
    top = ranked[:k]
    covered = sum(1 for target in relevant
                  if any(_covers(r, target, lenient) for r in top))
    return covered / len(relevant)


def reciprocal_rank(ranked: Sequence[str], relevant: set[str],
                    lenient: bool = False) -> float:
    """1 divided by the position of the first relevant technique, or 0."""
    for position, matched in enumerate(_match(ranked, relevant, lenient), start=1):
        if matched:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int,
              lenient: bool = False) -> float:
    """Binary-gain nDCG at k. Rewards putting a relevant technique first."""
    if not relevant or k <= 0:
        return 0.0
    gains = _match(ranked[:k], relevant, lenient)
    dcg = sum(1.0 / math.log2(i + 2) for i, g in enumerate(gains) if g)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


@dataclass
class RetrievalScores:
    queries: int = 0
    hit: dict[int, float] = field(default_factory=dict)
    recall: dict[int, float] = field(default_factory=dict)
    ndcg: dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "queries": self.queries,
            "mrr": round(self.mrr, 4),
            "hit_at_k": {str(k): round(v, 4) for k, v in sorted(self.hit.items())},
            "recall_at_k": {str(k): round(v, 4) for k, v in sorted(self.recall.items())},
            "ndcg_at_k": {str(k): round(v, 4) for k, v in sorted(self.ndcg.items())},
        }


def evaluate(rows: Iterable[tuple[Sequence[str], set[str]]],
             ks: Sequence[int] = (1, 3, 5, 10),
             lenient: bool = False) -> RetrievalScores:
    """Average the metrics over (ranked ids, relevant set) pairs.

    Queries with an empty relevant set are skipped rather than scored zero: they
    carry no ground truth, and counting them would make the retriever look worse
    the more unlabelled alerts the split happens to contain.
    """
    scored = [(list(ranked), set(relevant)) for ranked, relevant in rows if relevant]
    out = RetrievalScores(queries=len(scored))
    if not scored:
        return out

    n = float(len(scored))
    for k in ks:
        out.hit[k] = sum(hit_at_k(r, rel, k, lenient) for r, rel in scored) / n
        out.recall[k] = sum(recall_at_k(r, rel, k, lenient) for r, rel in scored) / n
        out.ndcg[k] = sum(ndcg_at_k(r, rel, k, lenient) for r, rel in scored) / n
    out.mrr = sum(reciprocal_rank(r, rel, lenient) for r, rel in scored) / n
    return out
