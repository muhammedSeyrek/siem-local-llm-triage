"""Flat in-memory retrieval over the ATT&CK knowledge base.

706 techniques at 384 dimensions is a 1 MB matrix. A full scan is one matrix
multiply, so there is no index to build, nothing to keep in sync and no service
to deploy. ChromaDB stays in the research pipeline for the comparison arm in
phase 5; the deployment service uses this, and the Rust implementation computes
the same dot products over the same matrix.

Vectors are L2-normalised when written, so the dot product is the cosine
similarity and scores are directly comparable between queries.

Batch search exists because the harness embeds every alert in a split once and
retrieves for all of them together: at a few thousand alerts the matrix multiply
costs less than the loop that would otherwise wrap it.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from ..attack_kb.build_kb import Technique, load_catalog
from .embed import load_embeddings

__all__ = ["Hit", "FlatIndex"]


@dataclass(frozen=True, slots=True)
class Hit:
    technique_id: str
    score: float
    name: str = ""
    tactics: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {"technique_id": self.technique_id, "score": round(self.score, 6),
                "name": self.name, "tactics": list(self.tactics)}


class FlatIndex:
    def __init__(self, vectors: np.ndarray, technique_ids: Sequence[str],
                 catalog: dict[str, Technique] | None = None) -> None:
        if vectors.ndim != 2:
            raise ValueError(f"expected a 2-D matrix, got shape {vectors.shape}")
        if vectors.shape[0] != len(technique_ids):
            raise ValueError(
                f"{vectors.shape[0]} vectors against {len(technique_ids)} technique ids")
        self._v = np.ascontiguousarray(vectors, dtype=np.float32)
        self._ids = tuple(technique_ids)
        self._catalog = catalog or {}

    @classmethod
    def from_kb(cls, kb_dir: Path) -> FlatIndex:
        techniques = kb_dir / "techniques.jsonl"
        emb = load_embeddings(kb_dir, techniques if techniques.is_file() else None)
        catalog = load_catalog(techniques) if techniques.is_file() else {}
        return cls(emb.vectors, emb.technique_ids, catalog)

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def dim(self) -> int:
        return int(self._v.shape[1])

    def _hit(self, row: int, score: float) -> Hit:
        tid = self._ids[row]
        t = self._catalog.get(tid)
        return Hit(technique_id=tid, score=score,
                   name=t.name if t else "", tactics=t.tactics if t else ())

    def search(self, query: np.ndarray, k: int = 3,
               min_score: float | None = None) -> list[Hit]:
        """Top k techniques for one query vector, best first."""
        if k <= 0:
            return []
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            raise ValueError(f"query has dimension {q.shape[0]}, index has {self.dim}")
        scores = self._v @ q
        k = min(k, scores.shape[0])
        # argpartition finds the top k without sorting all 706, then only those are sorted.
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        hits = [self._hit(int(i), float(scores[i])) for i in top]
        if min_score is not None:
            hits = [h for h in hits if h.score >= min_score]
        return hits

    def search_batch(self, queries: np.ndarray, k: int = 3,
                     min_score: float | None = None) -> list[list[Hit]]:
        """Top k for each row of `queries`. One matrix multiply for the whole batch."""
        q = np.asarray(queries, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.shape[1] != self.dim:
            raise ValueError(f"queries have dimension {q.shape[1]}, index has {self.dim}")
        if k <= 0:
            return [[] for _ in range(q.shape[0])]

        scores = q @ self._v.T
        k = min(k, scores.shape[1])
        part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        out: list[list[Hit]] = []
        for r in range(scores.shape[0]):
            idx = part[r][np.argsort(-scores[r, part[r]])]
            hits = [self._hit(int(i), float(scores[r, i])) for i in idx]
            if min_score is not None:
                hits = [h for h in hits if h.score >= min_score]
            out.append(hits)
        return out

    def search_text(self, texts: Sequence[str], encoder: Callable[[Sequence[str]], np.ndarray],
                    k: int = 3, min_score: float | None = None) -> list[list[Hit]]:
        from .embed import embed_texts

        return self.search_batch(embed_texts(list(texts), encoder), k, min_score)


def _demo(kb_dir: Path, corpus: Path | None, k: int, model: str) -> int:
    """Retrieve for a spread of real alerts and print what comes back.

    Worth running before any sweep: if retrieval is not grounding the model in
    the right techniques, nothing downstream measures what it claims to.
    """
    from .embed import sentence_transformer_encoder
    from .query import QUERY_PREFIXES, alert_to_query

    index = FlatIndex.from_kb(kb_dir)
    print(f"index: {len(index)} techniques, dimension {index.dim}", file=sys.stderr)

    queries: list[str] = []
    labels: list[str] = []
    if corpus and corpus.is_file():
        seen: set[str] = set()
        with open(corpus, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                alert = json.loads(line)
                # One alert per rule, so the sample spans the corpus instead of
                # repeating whichever rule happens to fire most.
                name = str(alert.get("alert_name") or "")
                if name in seen:
                    continue
                query = alert_to_query(alert)
                if not query:
                    continue
                seen.add(name)
                queries.append(query)
                labels.append(name)
                if len(queries) >= 12:
                    break

    if not queries:
        queries = [
            "Multiple failed SSH authentication attempts from a single source address",
            "Web server 400 error code. GET /wp-login.php from an unknown user agent",
            "Unusually large volume of DNS TXT queries to a single external domain",
            "A user account was added to the local administrators group",
        ]
        labels = list(queries)

    prefix = QUERY_PREFIXES.get(model, "")
    print(f"query prefix: {prefix!r}", file=sys.stderr)
    encoder = sentence_transformer_encoder(model, prefix)

    margins = []
    for label, query, hits in zip(labels, queries, index.search_text(queries, encoder, k)):
        print(f"\n{label}")
        print(f"   query: {query[:140]}")
        for h in hits:
            print(f"   {h.score:.3f}  {h.technique_id:<12} {h.name}  {list(h.tactics)}")
        if len(hits) >= 2:
            margins.append(hits[0].score - hits[1].score)

    if margins:
        margins.sort()
        mid = margins[len(margins) // 2]
        print(f"\ntop-1 minus top-2: median {mid:.3f}, "
              f"min {margins[0]:.3f}, max {margins[-1]:.3f}", file=sys.stderr)
        print("BGE similarities live in roughly [0.6, 1] by construction, so this "
              "margin, not the absolute score, is what a threshold should use.",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Retrieve ATT&CK techniques for sample alerts.")
    ap.add_argument("--kb", type=Path, default=Path("attack_kb"))
    ap.add_argument("--corpus", type=Path, default=Path("corpus/splits/screen_500.jsonl"))
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    a = ap.parse_args()
    raise SystemExit(_demo(a.kb, a.corpus, a.k, a.model))
