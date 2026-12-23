"""Lexical retrieval and fusion, as a baseline against the dense index.

Dense retrieval over this corpus scored close to zero. The failure is specific
and visible in the queries: an alert whose text contains "Nmap Scripting Engine"
did not retrieve network service discovery anywhere in its top ten. The token
that decides the answer is a rare, literal one, and that is the case lexical
matching handles well and a 384-dimensional sentence embedding of long formal
prose handles badly.

So BM25 is here as a baseline, not as a fallback. The point of measuring both on
the same ground truth is to report which one works and by how much, rather than
asserting that retrieval augmentation helps.

Fusion is reciprocal rank fusion, which combines rankings rather than scores.
That matters here because the two scales are not comparable: BGE similarities
occupy roughly the interval from 0.6 to 1 by construction, while BM25 scores are
unbounded and corpus-dependent. Any weighted sum of the two would be dominated
by whichever happened to have the wider range.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from .flat_index import Hit

__all__ = ["tokenize", "BM25Index", "reciprocal_rank_fusion"]

# Keep digits: technique ids, HTTP statuses and port numbers carry signal. Split
# on anything else, which also breaks up paths like /wp-includes/js into words.
_TOKEN = re.compile(r"[a-z0-9]+")

# Terms that appear in nearly every alert and nearly every technique description.
# They cost ranking quality without carrying meaning in this domain.
_STOP = frozenset("""
a an the and or of to in on for with by from at as is are be been was were
may can could would should will shall this that these those it its their there
such which who whom what when where how not no nor but if then than
""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


@dataclass(frozen=True, slots=True)
class _Doc:
    technique_id: str
    length: int
    counts: Counter[str]


class BM25Index:
    """Okapi BM25 over the technique texts.

    706 documents, so posting lists are small and a full scan per query costs
    nothing measurable. k1 and b are the usual defaults; they are exposed
    because phase 5 sweeps them.
    """

    def __init__(self, technique_ids: Sequence[str], texts: Sequence[str],
                 k1: float = 1.5, b: float = 0.75,
                 names: dict[str, str] | None = None,
                 tactics: dict[str, tuple[str, ...]] | None = None) -> None:
        if len(technique_ids) != len(texts):
            raise ValueError(
                f"{len(technique_ids)} technique ids against {len(texts)} texts")
        self.k1 = k1
        self.b = b
        self._names = names or {}
        self._tactics = tactics or {}

        self._docs = [_Doc(tid, 0, Counter()) for tid in technique_ids]
        docs: list[_Doc] = []
        document_frequency: Counter[str] = Counter()
        for tid, text in zip(technique_ids, texts):
            counts = Counter(tokenize(text))
            docs.append(_Doc(tid, sum(counts.values()), counts))
            document_frequency.update(counts.keys())
        self._docs = docs
        self._avg_len = (sum(d.length for d in docs) / len(docs)) if docs else 0.0

        n = len(docs)
        # Robertson-Sparck Jones idf with the usual 0.5 smoothing, floored so a
        # term appearing in almost every document cannot contribute negatively.
        self._idf = {
            term: max(1e-9, math.log(1.0 + (n - df + 0.5) / (df + 0.5)))
            for term, df in document_frequency.items()
        }

    @classmethod
    def from_kb(cls, kb_dir, **kw) -> BM25Index:
        import json
        from pathlib import Path

        rows = [json.loads(line) for line
                in (Path(kb_dir) / "techniques.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()]
        return cls(
            [r["technique_id"] for r in rows],
            [r["text"] for r in rows],
            names={r["technique_id"]: r["name"] for r in rows},
            tactics={r["technique_id"]: tuple(r["tactics"]) for r in rows},
            **kw,
        )

    def __len__(self) -> int:
        return len(self._docs)

    def _score(self, query_terms: Sequence[str], doc: _Doc) -> float:
        if not doc.length:
            return 0.0
        score = 0.0
        for term in query_terms:
            tf = doc.counts.get(term)
            if not tf:
                continue
            idf = self._idf.get(term)
            if idf is None:
                continue
            denominator = tf + self.k1 * (
                1.0 - self.b + self.b * doc.length / (self._avg_len or 1.0))
            score += idf * (tf * (self.k1 + 1.0)) / denominator
        return score

    def search(self, query: str, k: int = 3) -> list[Hit]:
        if k <= 0:
            return []
        terms = tokenize(query)
        if not terms:
            return []
        scored = [(self._score(terms, d), d.technique_id) for d in self._docs]
        scored = [s for s in scored if s[0] > 0.0]
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [
            Hit(technique_id=tid, score=float(sc),
                name=self._names.get(tid, ""), tactics=self._tactics.get(tid, ()))
            for sc, tid in scored[:k]
        ]

    def search_batch(self, queries: Sequence[str], k: int = 3) -> list[list[Hit]]:
        return [self.search(q, k) for q in queries]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[Hit]], k: int = 3,
                           rrf_k: float = 10.0) -> list[Hit]:
    """Combine rankings by position rather than by score.

    The dense and lexical scores are on incomparable scales, so a weighted sum
    would be decided by whichever has the wider range rather than by agreement.
    RRF reads positions only.

    One property worth stating, because it decides whether fusing is a good idea
    here: RRF rewards being ranked first somewhere more than being ranked second
    everywhere. Since 1/(c+1) + 1/(c+3) exceeds 2/(c+2) for every c, a technique
    placed first by one retriever and third by the other outranks one placed
    second by both. That is the intent of the method, but it means fusing a
    strong retriever with a near-useless one promotes the weak retriever's top
    hit rather than diluting it. Fuse only retrievers that are individually
    worth something, which is what the comparison in `evaluate.py` is for.

    `rrf_k` defaults to 10 rather than the usual 60. That constant was chosen
    for rankings hundreds of entries long; over the three to ten hits a prompt
    carries, 60 flattens every score into a near-tie and the ordering falls to
    the tie-break.
    """
    if k <= 0:
        return []
    totals: dict[str, float] = {}
    best: dict[str, Hit] = {}
    for ranking in rankings:
        for position, hit in enumerate(ranking, start=1):
            totals[hit.technique_id] = totals.get(hit.technique_id, 0.0) + 1.0 / (rrf_k + position)
            if hit.technique_id not in best or hit.name:
                best[hit.technique_id] = hit
    order = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))
    out = []
    for tid, fused in order[:k]:
        h = best[tid]
        out.append(Hit(technique_id=tid, score=float(fused), name=h.name, tactics=h.tactics))
    return out
