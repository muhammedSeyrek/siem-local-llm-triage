"""Score retrieval against the event-level ground truth.

Run this before choosing an embedding model, a value for k, or a threshold. An
eyeball check over a dozen alerts cannot separate a retriever that works from
one that does not: an early check looked plausible until the margin between the
first and second hit turned out to be seven thousandths, which means the
ranking was close to arbitrary.

Ground truth comes from two files. AIT-LDSv2 says which log events the attack
caused, which `event_align.py` carries into the corpus as attack-step labels.
`corpus/annotation/attack_phase_techniques.yaml` maps those steps to the ATT&CK
techniques an alert from that step could reasonably be grounded in, with the
reasoning for each row written out.

Only alerts the event-level alignment confirms as attack alerts are scored.
Window labels say an alert coincided with an attack, which is not the same
thing, and scoring on those would measure the window rather than the retriever.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from ..metrics.retrieval import evaluate as score_rows
from .flat_index import FlatIndex
from .query import QUERY_PREFIXES, alert_to_query

__all__ = ["load_mapping", "relevant_for"]


def load_mapping(path: Path) -> tuple[dict[str, set[str]], set[str]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    phases = {k: set(v["techniques"]) for k, v in (data.get("phases") or {}).items()}
    return phases, set(data.get("not_scored") or ())


def relevant_for(alert: dict[str, Any], phases: dict[str, set[str]],
                 not_scored: set[str]) -> set[str]:
    """The ATT&CK techniques this alert could reasonably be grounded in.

    Event-level attack steps are preferred over the window phase: they say what
    the attack actually did at that event, not merely what was running.
    """
    steps = alert.get("gt_technique")
    if isinstance(steps, str):
        steps = [steps]
    out: set[str] = set()
    for step in steps or ():
        if step in not_scored:
            continue
        out |= phases.get(str(step), set())
    if not out:
        phase = alert.get("attack_phase")
        if phase and phase not in not_scored:
            out |= phases.get(str(phase), set())
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score retrieval against event-level truth.")
    ap.add_argument("--corpus", type=Path, required=True,
                    help="Corpus processed by event_align.py")
    ap.add_argument("--kb", type=Path, default=Path("attack_kb"))
    ap.add_argument("--mapping", type=Path,
                    default=Path("corpus/annotation/attack_phase_techniques.yaml"))
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--limit", type=int, default=0,
                    help="Score at most this many alerts. 0 means all of them.")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    phases, not_scored = load_mapping(args.mapping)
    index = FlatIndex.from_kb(args.kb)
    print(f"index: {len(index)} techniques, mapping: {len(phases)} phases", file=sys.stderr)

    queries: list[str] = []
    relevant: list[set[str]] = []
    alerts: list[dict[str, Any]] = []
    by_step: Counter[str] = Counter()

    with open(args.corpus, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            alert = json.loads(line)
            # Only alerts the event-level alignment confirmed.
            if alert.get("label") != "attack" or alert.get("label_source") != "event":
                continue
            rel = relevant_for(alert, phases, not_scored)
            if not rel:
                continue
            query = alert_to_query(alert)
            if not query:
                continue
            queries.append(query)
            relevant.append(rel)
            alerts.append(alert)
            for s in alert.get("gt_technique") or ():
                by_step[str(s)] += 1
            if args.limit and len(queries) >= args.limit:
                break

    if not queries:
        print("no scorable alerts: run event_align.py on this corpus first", file=sys.stderr)
        return 1
    print(f"scoring {len(queries)} confirmed attack alerts", file=sys.stderr)

    from .embed import sentence_transformer_encoder

    encoder = sentence_transformer_encoder(args.model, QUERY_PREFIXES.get(args.model, ""))
    top_k = max(args.k)
    results = index.search_text(queries, encoder, top_k)
    ranked = [[h.technique_id for h in hits] for hits in results]

    strict = score_rows(zip(ranked, relevant), args.k, lenient=False)
    lenient = score_rows(zip(ranked, relevant), args.k, lenient=True)

    report = {
        "corpus": str(args.corpus),
        "model": args.model,
        "alerts_scored": len(queries),
        "by_attack_step": dict(by_step.most_common()),
        "strict": strict.as_dict(),
        "lenient_parent_match": lenient.as_dict(),
    }

    print("\nstrict", json.dumps(strict.as_dict(), indent=2))
    print("\nlenient (parent match counts)", json.dumps(lenient.as_dict(), indent=2))

    print("\nworst cases (no relevant technique anywhere in the top "
          f"{top_k}):", file=sys.stderr)
    shown = 0
    for alert, query, rank, rel in zip(alerts, queries, ranked, relevant):
        if not set(rank) & rel and shown < 5:
            print(f"\n  want {sorted(rel)}", file=sys.stderr)
            print(f"  query: {query[:120]}", file=sys.stderr)
            print(f"  got:   {rank[:3]}", file=sys.stderr)
            shown += 1

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nreport: {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
