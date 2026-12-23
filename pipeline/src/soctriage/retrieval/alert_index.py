"""Retrieve similar past alerts instead of ATT&CK techniques.

Technique retrieval failed on this corpus because the words that identify an
alert do not occur in ATT&CK prose. Retrieving alerts does not have that
problem: query and target are drawn from the same vocabulary by construction.

What this measures is whether the embedding carries triage-relevant signal: for
an alert with a known label, how often do its nearest neighbours carry the same
one. Two things have to be controlled for it to mean anything.

The first is duplication. One Wazuh rule produces seven thousand alerts in this
scenario, so an alert's nearest neighbours are usually other firings of the same
rule, and agreement among them says nothing beyond "the same rule tends to mean
the same thing". Agreement is therefore reported twice: over all neighbours, and
over neighbours raised by a different rule.

The second is the null hypothesis. If the majority label of every alert sharing
a rule name predicts as well as the embedding does, the embedding is not adding
anything a lookup table would not, and the honest conclusion is to use the
lookup table. That baseline is computed alongside.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .query import QUERY_PREFIXES, alert_to_query

__all__ = ["AlertIndex", "Neighbour", "agreement", "rule_majority_baseline"]


@dataclass(frozen=True, slots=True)
class Neighbour:
    row: int
    score: float
    label: str
    alert_name: str


class AlertIndex:
    """Flat cosine index over labelled alerts."""

    def __init__(self, vectors: np.ndarray, labels: Sequence[str],
                 alert_names: Sequence[str]) -> None:
        if not (vectors.shape[0] == len(labels) == len(alert_names)):
            raise ValueError(
                f"{vectors.shape[0]} vectors, {len(labels)} labels, "
                f"{len(alert_names)} names")
        self._v = np.ascontiguousarray(vectors, dtype=np.float32)
        self._labels = tuple(labels)
        self._names = tuple(alert_names)

    def __len__(self) -> int:
        return len(self._labels)

    @property
    def labels(self) -> tuple[str, ...]:
        return self._labels

    @property
    def names(self) -> tuple[str, ...]:
        return self._names

    def neighbours(self, rows: Sequence[int], k: int,
                   exclude_same_name: bool = False) -> list[list[Neighbour]]:
        """The k nearest neighbours of each queried row, never itself.

        `exclude_same_name` drops neighbours raised by the same rule, which is
        what separates "the embedding understands this alert" from "the same
        rule fired again".
        """
        if k <= 0 or not rows:
            return [[] for _ in rows]
        queries = self._v[list(rows)]
        scores = queries @ self._v.T
        out: list[list[Neighbour]] = []
        for position, row in enumerate(rows):
            row_scores = scores[position].copy()
            row_scores[row] = -np.inf
            if exclude_same_name:
                same = np.fromiter(
                    (n == self._names[row] for n in self._names),
                    dtype=bool, count=len(self._names))
                row_scores[same] = -np.inf
            take = min(k, int(np.isfinite(row_scores).sum()))
            if take <= 0:
                out.append([])
                continue
            top = np.argpartition(-row_scores, take - 1)[:take]
            top = top[np.argsort(-row_scores[top])]
            out.append([Neighbour(int(i), float(row_scores[i]),
                                  self._labels[i], self._names[i]) for i in top])
        return out


def agreement(neighbours: Sequence[Sequence[Neighbour]],
              truth: Sequence[str]) -> dict[str, float]:
    """How often the neighbours carry the query's label.

    `vote` is the accuracy of a majority vote over the neighbours, which is the
    number that matters if the neighbours are used to classify. `mean_share` is
    the average fraction agreeing, which says how clean the neighbourhood is.
    """
    votes = 0
    shares: list[float] = []
    scored = 0
    for hits, label in zip(neighbours, truth):
        if not hits:
            continue
        scored += 1
        counts = Counter(h.label for h in hits)
        if counts.most_common(1)[0][0] == label:
            votes += 1
        shares.append(counts.get(label, 0) / len(hits))
    if not scored:
        return {"queries": 0, "vote_accuracy": 0.0, "mean_share": 0.0}
    return {
        "queries": scored,
        "vote_accuracy": votes / scored,
        "mean_share": sum(shares) / len(shares),
    }


def rule_majority_baseline(alert_names: Sequence[str],
                           labels: Sequence[str]) -> dict[str, float]:
    """Predict each alert's label from the majority label of its rule.

    The null hypothesis for the whole idea. Leave-one-out, so an alert never
    votes for itself.
    """
    by_name: dict[str, Counter[str]] = defaultdict(Counter)
    for name, label in zip(alert_names, labels):
        by_name[name][label] += 1

    correct = 0
    for name, label in zip(alert_names, labels):
        counts = by_name[name].copy()
        counts[label] -= 1
        if not any(counts.values()):
            continue
        if counts.most_common(1)[0][0] == label:
            correct += 1
    return {"queries": len(labels), "accuracy": correct / len(labels) if labels else 0.0}


def build(corpus: Path, encoder: Callable[[Sequence[str]], np.ndarray],
          limit: int = 0, batch_size: int = 256) -> tuple[AlertIndex, list[dict[str, Any]]]:
    from .embed import embed_texts

    alerts: list[dict[str, Any]] = []
    texts: list[str] = []
    with open(corpus, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            alert = json.loads(line)
            # Only alerts the event-level alignment settled either way.
            if alert.get("label_source") != "event":
                continue
            if alert.get("label") not in ("attack", "benign"):
                continue
            text = alert_to_query(alert)
            if not text:
                continue
            alerts.append(alert)
            texts.append(text)
            if limit and len(texts) >= limit:
                break

    if not texts:
        raise SystemExit("no event-labelled alerts: run event_align.py first")
    print(f"embedding {len(texts)} labelled alerts", file=sys.stderr)
    vectors = embed_texts(texts, encoder, batch_size)
    index = AlertIndex(vectors,
                       [str(a["label"]) for a in alerts],
                       [str(a.get("alert_name") or "") for a in alerts])
    return index, alerts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Measure whether similar alerts carry similar labels.")
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("-k", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--limit", type=int, default=20000,
                    help="Alerts to index. The full scenario is about 32000.")
    ap.add_argument("--queries", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    from .embed import sentence_transformer_encoder

    encoder = sentence_transformer_encoder(args.model, QUERY_PREFIXES.get(args.model, ""))
    index, alerts = build(args.corpus, encoder, args.limit)
    print(f"index: {len(index)} alerts, labels "
          f"{dict(Counter(index.labels).most_common())}", file=sys.stderr)

    # Query rows spread across the index rather than taken from the front.
    step = max(1, len(index) // args.queries)
    rows = list(range(0, len(index), step))[:args.queries]
    truth = [index.labels[r] for r in rows]

    base = rule_majority_baseline(index.names, index.labels)
    report: dict[str, Any] = {
        "corpus": str(args.corpus), "model": args.model,
        "indexed": len(index), "queried": len(rows),
        "label_counts": dict(Counter(index.labels).most_common()),
        "rule_majority_baseline": base,
        "k": {},
    }

    print(f"\nnull hypothesis, majority label of the same rule: "
          f"{base['accuracy']:.3f}")
    print("\n" + "k".rjust(4) + "vote".rjust(10) + "share".rjust(10)
          + "vote*".rjust(10) + "share*".rjust(10) + "   * excludes neighbours of the same rule")
    for k in args.k:
        allhits = index.neighbours(rows, k)
        diffhits = index.neighbours(rows, k, exclude_same_name=True)
        a = agreement(allhits, truth)
        d = agreement(diffhits, truth)
        report["k"][str(k)] = {"all_neighbours": a, "different_rule_only": d}
        print(str(k).rjust(4)
              + f"{a['vote_accuracy']:.3f}".rjust(10) + f"{a['mean_share']:.3f}".rjust(10)
              + f"{d['vote_accuracy']:.3f}".rjust(10) + f"{d['mean_share']:.3f}".rjust(10))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nreport: {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
