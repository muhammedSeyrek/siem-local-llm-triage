"""Draw the stratified evaluation splits from the corpus.

Three splits, nested: `screen_500` is a subset of `core_2000`, which is a subset
of `full_20k`. Nesting means a configuration screened on 500 alerts and then run
on 2000 is measured on the same alerts plus more, so the two numbers are
comparable and the retrieval cache carries over.

Two things are controlled.

Stratification, over (scenario, source, rule-level band, window label), so that a
split is not dominated by whichever scenario happens to be largest. Alert volume
across the eight scenarios ranges over an order of magnitude, and the share of
alerts falling inside an attack window ranges from 7 percent to 89 percent.

A per-alert-name ceiling, because one Wazuh rule, "Web server 400 error code",
accounts for roughly 90 percent of all in-window alerts in every scenario: the
directory and credential brute-forcing phases produce one alert per HTTP request.
Sampling in proportion would make the corpus mostly that single rule, and a model
evaluated on it would be scored almost entirely on its handling of 404s. The
ceiling is a deliberate departure from the population distribution and is
recorded in the split report so that it is visible rather than implicit.

Selection is deterministic: an alert's rank within its stratum is a keyed hash of
its `alert_id`, so the same corpus and seed always yield the same split, and the
split can be regenerated without storing it.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from typing import Any, Iterable

__all__ = ["stratum_of", "level_band", "select", "select_streaming", "SplitReport"]

DEFAULT_SPLITS: tuple[tuple[str, int], ...] = (
    ("full_20k", 20_000),
    ("core_2000", 2_000),
    ("screen_500", 500),
)


def level_band(level: Any) -> str:
    """Coarse rule-level bands. Finer bands would leave strata with one member."""
    if not isinstance(level, int) or isinstance(level, bool):
        return "none"
    if level <= 3:
        return "low"
    if level <= 7:
        return "mid"
    if level <= 11:
        return "high"
    return "critical"


def stratum_of(alert: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(alert.get("scenario")),
        str(alert.get("source")),
        level_band(alert.get("rule_level")),
        str(alert.get("label")),
    )


def _rank(seed: str, alert_id: str) -> int:
    """Keyed hash, so the ordering is stable but not the corpus order."""
    h = hashlib.blake2b(alert_id.encode("utf-8"), key=seed.encode("utf-8"), digest_size=8)
    return int.from_bytes(h.digest(), "big")


def _largest_remainder(counts: dict[Any, int], total: int) -> dict[Any, int]:
    """Allocate `total` across strata in proportion to size, deterministically.

    Plain rounding loses or gains alerts; the largest-remainder method lands on
    exactly `total` and breaks ties by stratum key so the result is reproducible.
    """
    population = sum(counts.values())
    if population == 0:
        return {}
    exact = {k: total * v / population for k, v in counts.items()}
    floors = {k: int(v) for k, v in exact.items()}
    short = total - sum(floors.values())
    order = sorted(counts, key=lambda k: (-(exact[k] - floors[k]), str(k)))
    for k in order[:max(short, 0)]:
        floors[k] += 1
    return {k: min(v, counts[k]) for k, v in floors.items()}


@dataclass
class SplitReport:
    name: str
    requested: int
    selected: int = 0
    name_ceiling: int = 0
    strata: int = 0
    short_by: int = 0
    capped_names: dict[str, int] = field(default_factory=dict)
    by_scenario: Counter[str] = field(default_factory=Counter)
    by_label: Counter[str] = field(default_factory=Counter)
    by_source: Counter[str] = field(default_factory=Counter)
    by_level_band: Counter[str] = field(default_factory=Counter)
    top_names: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "requested": self.requested,
            "selected": self.selected,
            "short_by": self.short_by,
            "strata": self.strata,
            "alert_name_ceiling": self.name_ceiling,
            "names_hitting_the_ceiling": self.capped_names,
            "by_scenario": dict(sorted(self.by_scenario.items())),
            "by_label": dict(self.by_label.most_common()),
            "by_source": dict(self.by_source.most_common()),
            "by_level_band": dict(self.by_level_band.most_common()),
            "top_alert_names": self.top_names,
        }


def select(
    alerts: Iterable[dict[str, Any]],
    size: int,
    seed: str,
    max_name_share: float = 0.10,
    name: str = "split",
) -> tuple[list[dict[str, Any]], SplitReport]:
    """Return `size` alerts, stratified, with no alert name over its ceiling.

    `alerts` is materialized: every call operates on at most the previous split,
    and the largest is 20k records.
    """
    pool = list(alerts)
    report = SplitReport(name=name, requested=size)
    if not pool:
        return [], report

    ceiling = max(1, ceil(size * max_name_share))
    report.name_ceiling = ceiling

    by_stratum: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for alert in pool:
        by_stratum[stratum_of(alert)].append(alert)
    report.strata = len(by_stratum)

    targets = _largest_remainder({k: len(v) for k, v in by_stratum.items()}, size)

    chosen: list[dict[str, Any]] = []
    name_used: Counter[str] = Counter()
    blocked: Counter[str] = Counter()

    # Strata in a fixed order, each sorted by keyed hash.
    for stratum in sorted(by_stratum, key=str):
        want = targets.get(stratum, 0)
        if want <= 0:
            continue
        candidates = sorted(
            by_stratum[stratum], key=lambda a: _rank(seed, str(a.get("alert_id", "")))
        )
        taken = 0
        for alert in candidates:
            if taken >= want:
                break
            alert_name = str(alert.get("alert_name") or "<none>")
            if name_used[alert_name] >= ceiling:
                blocked[alert_name] += 1
                continue
            chosen.append(alert)
            name_used[alert_name] += 1
            taken += 1

    # The ceiling can leave the split short. Fill from whatever is left, still in
    # hash order and still under the ceiling, so the shortfall is only ever caused
    # by the ceiling itself and never by the stratum allocation.
    if len(chosen) < size:
        picked = {id(a) for a in chosen}
        rest = sorted(
            (a for a in pool if id(a) not in picked),
            key=lambda a: _rank(seed, str(a.get("alert_id", ""))),
        )
        for alert in rest:
            if len(chosen) >= size:
                break
            alert_name = str(alert.get("alert_name") or "<none>")
            if name_used[alert_name] >= ceiling:
                continue
            chosen.append(alert)
            name_used[alert_name] += 1

    report.selected = len(chosen)
    report.short_by = max(0, size - len(chosen))
    report.capped_names = {n: c for n, c in blocked.most_common() if name_used[n] >= ceiling}
    for alert in chosen:
        report.by_scenario[str(alert.get("scenario"))] += 1
        report.by_label[str(alert.get("label"))] += 1
        report.by_source[str(alert.get("source"))] += 1
        report.by_level_band[level_band(alert.get("rule_level"))] += 1
    report.top_names = dict(name_used.most_common(15))
    return chosen, report


# Keeping this many times the target per stratum leaves the name ceiling room to
# reject candidates without the split falling short.
CANDIDATE_SLACK = 4


def _iter_alerts(path: Path):
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{n}: {exc}") from exc


def select_streaming(
    path: Path,
    size: int,
    seed: str,
    max_name_share: float = 0.10,
    name: str = "split",
) -> tuple[list[dict[str, Any]], SplitReport]:
    """`select`, but over a file too large to hold in memory.

    The full corpus is roughly two million alerts and nine gigabytes as Python
    objects, so the first split is drawn in three passes, keeping only candidate
    identifiers in memory. The nested splits that follow are small enough for
    `select`. Both paths use the same keyed-hash ordering, so a split drawn here
    is identical to one drawn in memory.
    """
    report = SplitReport(name=name, requested=size)

    # Pass 1: stratum sizes.
    sizes: Counter[tuple[str, ...]] = Counter()
    for alert in _iter_alerts(path):
        sizes[stratum_of(alert)] += 1
    if not sizes:
        return [], report
    report.strata = len(sizes)
    targets = _largest_remainder(dict(sizes), size)

    ceiling = max(1, ceil(size * max_name_share))
    report.name_ceiling = ceiling

    # Pass 2: per stratum, the lowest-ranked candidates. A max-heap keyed on the
    # negated rank evicts the worst candidate once the bound is reached.
    heaps: dict[tuple[str, ...], list[tuple[int, str, str]]] = defaultdict(list)
    bounds = {k: max(1, min(sizes[k], targets.get(k, 0) * CANDIDATE_SLACK)) for k in sizes}

    # Spare candidates are held per alert name, not globally. A global reservoir
    # carries the same skew as the corpus, so once the dominant name hits its
    # ceiling there is almost nothing left to fill with. Bounding per name at the
    # ceiling guarantees the fill phase can always reach the best attainable size,
    # which is the sum over names of min(occurrences, ceiling).
    spare: dict[str, list[tuple[int, str, str]]] = defaultdict(list)

    for alert in _iter_alerts(path):
        alert_id = str(alert.get("alert_id", ""))
        alert_name = str(alert.get("alert_name") or "<none>")
        entry = (-_rank(seed, alert_id), alert_id, alert_name)

        by_name = spare[alert_name]
        if len(by_name) < ceiling:
            heapq.heappush(by_name, entry)
        elif entry > by_name[0]:
            heapq.heapreplace(by_name, entry)

        stratum = stratum_of(alert)
        if targets.get(stratum, 0) <= 0:
            continue
        heap = heaps[stratum]
        if len(heap) < bounds[stratum]:
            heapq.heappush(heap, entry)
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)

    # Assemble, respecting the ceiling, in the same order as the in-memory path.
    selected: dict[str, None] = {}
    name_used: Counter[str] = Counter()
    blocked: Counter[str] = Counter()
    for stratum in sorted(heaps, key=str):
        want = targets.get(stratum, 0)
        taken = 0
        for neg_rank, alert_id, alert_name in sorted(heaps[stratum], key=lambda e: -e[0]):
            if taken >= want:
                break
            if name_used[alert_name] >= ceiling:
                blocked[alert_name] += 1
                continue
            selected[alert_id] = None
            name_used[alert_name] += 1
            taken += 1

    everything = [e for entries in spare.values() for e in entries]
    for neg_rank, alert_id, alert_name in sorted(everything, key=lambda e: -e[0]):
        if len(selected) >= size:
            break
        if alert_id in selected or name_used[alert_name] >= ceiling:
            continue
        selected[alert_id] = None
        name_used[alert_name] += 1

    # Pass 3: materialize, in corpus order.
    chosen: list[dict[str, Any]] = []
    for alert in _iter_alerts(path):
        if str(alert.get("alert_id", "")) in selected:
            chosen.append(alert)

    report.selected = len(chosen)
    report.short_by = max(0, size - len(chosen))
    report.capped_names = {n: c for n, c in blocked.most_common() if name_used[n] >= ceiling}
    for alert in chosen:
        report.by_scenario[str(alert.get("scenario"))] += 1
        report.by_label[str(alert.get("label"))] += 1
        report.by_source[str(alert.get("source"))] += 1
        report.by_level_band[level_band(alert.get("rule_level"))] += 1
    report.top_names = dict(name_used.most_common(15))
    return chosen, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw the stratified evaluation splits.")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Directory, e.g. corpus/splits")
    parser.add_argument("--seed", default="corpus_v1",
                        help="Selection key. Changing it redraws every split.")
    parser.add_argument("--max-name-share", type=float, default=0.10,
                        help="Ceiling on any one alert name's share of a split. Default 0.10")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    reports = []
    current: list[dict[str, Any]] = []

    for i, (split_name, size) in enumerate(DEFAULT_SPLITS):
        if i == 0:
            print(f"Drawing {split_name} from {args.corpus} (streaming) ...", file=sys.stderr)
            current, report = select_streaming(
                args.corpus, size, args.seed, args.max_name_share, split_name)
        else:
            if len(current) < size:
                print(f"  WARNING: only {len(current)} alerts available for {split_name} "
                      f"({size} requested)", file=sys.stderr)
            current, report = select(current, size, args.seed, args.max_name_share, split_name)
        path = args.out / f"{split_name}.jsonl"
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for alert in current:
                fh.write(json.dumps(alert, ensure_ascii=False) + "\n")
        reports.append(report.as_dict())
        print(f"  {split_name}: {report.selected} alerts -> {path}", file=sys.stderr)

    report_path = args.out / "splits_report.json"
    report_path.write_text(
        json.dumps({"seed": args.seed, "max_name_share": args.max_name_share,
                    "nested": True, "splits": reports}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"  report: {report_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
