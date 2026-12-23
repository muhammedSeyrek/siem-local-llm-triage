"""Score retrieval methods against the event-level ground truth.

Three methods on the same alerts and the same relevant sets, so the numbers are
comparable:

* `wazuh`  - the ATT&CK identifiers Wazuh's own rules already attach. This is
             the baseline the paper has to beat, not a method under test. It
             covers about a third of alerts in this corpus and nearly all of
             that coverage is one blunt mapping, which is exactly the kind of
             thing a measured comparison shows and a qualitative one does not.
* `bm25`   - lexical matching over the technique texts.
* `dense`  - the embedding index. Needs the embedding model.

Ground truth comes from the event-level alignment and the hand-written phase to
technique mapping, and only alerts the alignment confirms as attack alerts are
scored. Results are broken down by attack step as well as pooled: a method can
be useless on the class that dominates the corpus and fine on the rest, and the
pooled number hides that.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import yaml

from ..metrics.retrieval import evaluate as score_rows
from .query import QUERY_PREFIXES, alert_to_query

__all__ = ["load_mapping", "relevant_for", "wazuh_techniques"]

METHODS = ("wazuh", "bm25", "dense")


def load_mapping(path: Path) -> tuple[dict[str, set[str]], set[str]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    phases = {k: set(v["techniques"]) for k, v in (data.get("phases") or {}).items()}
    return phases, set(data.get("not_scored") or ())


def relevant_for(alert: dict[str, Any], phases: dict[str, set[str]],
                 not_scored: set[str]) -> set[str]:
    """The techniques this alert could reasonably be grounded in.

    Event-level attack steps win over the window phase: they say what the attack
    did at that event, not merely what was running at the time.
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


def wazuh_techniques(alert: dict[str, Any]) -> list[str]:
    """The ATT&CK ids Wazuh's rule already carries, in the order the rule lists.

    Not a retriever: a lookup of work the detector did before the alert reached
    this pipeline at all. It is free, deterministic, and the thing to beat.
    """
    try:
        raw = json.loads(alert.get("raw_json") or "{}")
    except json.JSONDecodeError:
        return []
    rule = raw.get("rule") if isinstance(raw.get("rule"), dict) else {}
    mitre = rule.get("mitre") if isinstance(rule.get("mitre"), dict) else {}
    ids = mitre.get("id")
    return [str(i) for i in ids] if isinstance(ids, list) else []


def _scorable(corpus: Path, phases, not_scored, limit: int, seed: str = "retrieval_eval"):
    """Collect the scorable alerts, stratified by attack step when limited.

    The corpus is in timestamp order, so taking the first n alerts takes one
    attack phase. An earlier run of this evaluator scored two thousand alerts
    of which 1994 were the same step, and the pooled numbers described that one
    class rather than retrieval. When `limit` is set the alerts are drawn evenly
    across the steps present, deterministically.
    """
    buckets: dict[str, list[tuple[dict, str, set[str]]]] = defaultdict(list)
    with open(corpus, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            alert = json.loads(line)
            if alert.get("label") != "attack" or alert.get("label_source") != "event":
                continue
            rel = relevant_for(alert, phases, not_scored)
            if not rel:
                continue
            query = alert_to_query(alert)
            if not query:
                continue
            scored_steps = [s for s in (alert.get("gt_technique") or ())
                            if s not in not_scored and s in phases]
            step = scored_steps[0] if scored_steps else "unknown"
            buckets[step].append((alert, query, rel))

    for step in buckets:
        buckets[step].sort(key=lambda row: hashlib.blake2b(
            str(row[0].get("alert_id", "")).encode(), key=seed.encode(),
            digest_size=8).digest())

    if limit:
        # Round-robin across steps, so a rare phase is not squeezed out by the
        # one that happens to dominate the corpus.
        selected: list[tuple[dict, str, set[str]]] = []
        step_of: list[str] = []
        position = 0
        order = sorted(buckets)
        while len(selected) < limit and any(len(buckets[s]) > position for s in order):
            for step in order:
                if len(selected) >= limit:
                    break
                if len(buckets[step]) > position:
                    selected.append(buckets[step][position])
                    step_of.append(step)
            position += 1
    else:
        selected, step_of = [], []
        for step in sorted(buckets):
            selected.extend(buckets[step])
            step_of.extend([step] * len(buckets[step]))

    alerts = [row[0] for row in selected]
    queries = [row[1] for row in selected]
    relevant = [row[2] for row in selected]
    return alerts, queries, relevant, step_of


def _report(name: str, ranked: Sequence[Sequence[str]], relevant, steps, ks) -> dict[str, Any]:
    strict = score_rows(zip(ranked, relevant), ks)
    lenient = score_rows(zip(ranked, relevant), ks, lenient=True)

    by_step: dict[str, list[int]] = defaultdict(list)
    for i, step in enumerate(steps):
        by_step[step].append(i)
    per_step = {
        step: score_rows(((ranked[i], relevant[i]) for i in idx), (max(ks),)).as_dict()
        for step, idx in sorted(by_step.items())
    }
    empty = sum(1 for r in ranked if not r)
    return {
        "method": name,
        "returned_nothing": empty,
        "strict": strict.as_dict(),
        "lenient_parent_match": lenient.as_dict(),
        "by_attack_step": per_step,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare retrieval methods on the same truth.")
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--kb", type=Path, default=Path("attack_kb"))
    ap.add_argument("--mapping", type=Path,
                    default=Path("corpus/annotation/attack_phase_techniques.yaml"))
    ap.add_argument("--methods", nargs="+", default=["wazuh", "bm25"], choices=METHODS,
                    help="dense needs the embedding model; wazuh and bm25 do not.")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    phases, not_scored = load_mapping(args.mapping)
    alerts, queries, relevant, steps = _scorable(args.corpus, phases, not_scored, args.limit)
    if not queries:
        print("no scorable alerts: run event_align.py on this corpus first", file=sys.stderr)
        return 1

    print(f"scoring {len(queries)} confirmed attack alerts", file=sys.stderr)
    print(f"attack steps: {dict(Counter(steps).most_common())}", file=sys.stderr)

    top_k = max(args.k)
    reports = []

    for method in args.methods:
        if method == "wazuh":
            ranked = [wazuh_techniques(a)[:top_k] for a in alerts]
        elif method == "bm25":
            from .hybrid import BM25Index

            bm = BM25Index.from_kb(args.kb)
            ranked = [[h.technique_id for h in hits]
                      for hits in bm.search_batch(queries, top_k)]
        else:
            from .embed import sentence_transformer_encoder
            from .flat_index import FlatIndex

            index = FlatIndex.from_kb(args.kb)
            encoder = sentence_transformer_encoder(
                args.model, QUERY_PREFIXES.get(args.model, ""))
            ranked = [[h.technique_id for h in hits]
                      for hits in index.search_text(queries, encoder, top_k)]
        reports.append(_report(method, ranked, relevant, steps, args.k))

    width = max(len(r["method"]) for r in reports) + 10
    print("\n" + "method".ljust(width)
          + "".join(f"hit@{k}".rjust(9) for k in args.k) + "mrr".rjust(9) + "empty".rjust(9))
    for r in reports:
        for label, key in (("strict", "strict"), ("parent", "lenient_parent_match")):
            row = r[key]
            print(f"{r['method']} {label}".ljust(width)
                  + "".join(f"{row['hit_at_k'][str(k)]:.3f}".rjust(9) for k in args.k)
                  + f"{row['mrr']:.3f}".rjust(9)
                  + (str(r["returned_nothing"]).rjust(9) if label == "strict" else ""))

    print("\nhit@" + str(top_k) + " by attack step")
    all_steps = sorted({s for r in reports for s in r["by_attack_step"]})
    print("step".ljust(24) + "n".rjust(8)
          + "".join(r["method"].rjust(10) for r in reports))
    counts = Counter(steps)
    for step in all_steps:
        print(step.ljust(24) + str(counts[step]).rjust(8) + "".join(
            f"{r['by_attack_step'].get(step, {}).get('hit_at_k', {}).get(str(top_k), 0.0):.3f}".rjust(10)
            for r in reports))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "corpus": str(args.corpus), "model": args.model,
            "alerts_scored": len(queries),
            "attack_steps": dict(Counter(steps).most_common()),
            "reports": reports,
        }, indent=2) + "\n", encoding="utf-8")
        print(f"\nreport: {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
