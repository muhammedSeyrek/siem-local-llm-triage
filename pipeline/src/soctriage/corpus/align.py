"""Assign window-based labels to the normalized corpus.

`labels.csv` gives, per scenario, the start and end epoch time of each attack
phase. Verified against the archive: every scenario's windows fall strictly
inside that scenario's alert time range, so alignment is a timestamp containment
test with no offset correction.

What this stage can and cannot conclude
---------------------------------------
An alert whose timestamp lies outside every attack window of its scenario was
raised while no attack was running. That is a sound `benign` label.

An alert inside a window was raised while an attack was running, which is not the
same as having been caused by it: the scenarios simulate normal user behaviour
throughout, and routine alerts keep firing during the attack phases. Marking
in-window alerts `attack` would write false positives into the ground truth. They
are therefore labelled `ambiguous`, carrying the phase they coincide with, and
positive labels come from two independent sources instead:

* the human-annotated golden subset (`corpus/annotation/adjudicated.csv`), and
* the event-level alignment procedure published by the AIT-ADS authors, applied to
  one scenario as validation.

`label_source` records which of these produced a given label, so the three can be
cross-tabulated rather than silently merged.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

__all__ = ["AttackWindow", "WindowIndex", "load_windows", "align_alert", "LABEL_SOURCE_WINDOW"]

LABEL_SOURCE_WINDOW = "window"

LABEL_BENIGN = "benign"
LABEL_AMBIGUOUS = "ambiguous"
LABEL_ATTACK = "attack"  # never assigned here; see the module docstring


@dataclass(frozen=True, slots=True)
class AttackWindow:
    scenario: str
    attack: str
    start: float
    end: float

    def contains(self, epoch: float) -> bool:
        """Half-open, `[start, end)`.

        Adjacent phases share a boundary in this data set: service_scans ends at
        the exact epoch at which dirb begins. A closed interval would place an
        alert at that instant in both phases, so the rule has to be half-open for
        the phases to tile without overlap. The cost is that an alert at the exact
        end of the final phase falls outside it, which at second resolution over
        windows of minutes to hours is a single instant.
        """
        return self.start <= epoch < self.end


class WindowIndex:
    """Per-scenario attack windows, searchable in logarithmic time.

    The corpus has millions of alerts against 79 windows, so a linear scan per
    alert would dominate the run. Windows are sorted by start time per scenario
    and located with a binary search.
    """

    def __init__(self, windows: Iterable[AttackWindow]) -> None:
        self._by_scenario: dict[str, list[AttackWindow]] = defaultdict(list)
        for w in windows:
            self._by_scenario[w.scenario].append(w)
        for scenario in self._by_scenario:
            self._by_scenario[scenario].sort(key=lambda w: (w.start, w.end))
        self._starts: dict[str, list[float]] = {
            s: [w.start for w in ws] for s, ws in self._by_scenario.items()
        }

    @property
    def scenarios(self) -> set[str]:
        return set(self._by_scenario)

    def windows_for(self, scenario: str) -> list[AttackWindow]:
        return list(self._by_scenario.get(scenario, ()))

    def find(self, scenario: str, epoch: float) -> AttackWindow | None:
        """The attack window containing `epoch`, or None.

        Windows in this data set do not overlap, but the search does not assume
        it: it steps back over any window whose start precedes `epoch` and whose
        end could still cover it, and returns the first match.
        """
        windows = self._by_scenario.get(scenario)
        if not windows:
            return None
        starts = self._starts[scenario]
        i = bisect.bisect_right(starts, epoch)
        for w in reversed(windows[:i]):
            if w.contains(epoch):
                return w
        return None


def load_windows(path: Path) -> WindowIndex:
    """Read `labels.csv`. Raises ValueError naming the row that is malformed."""
    required = {"scenario", "attack", "start", "end"}
    windows: list[AttackWindow] = []
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing column(s) {sorted(missing)}")
        for n, row in enumerate(reader, start=2):
            try:
                start, end = float(row["start"]), float(row["end"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{n}: start and end must be numeric") from exc
            if end < start:
                raise ValueError(f"{path}:{n}: end precedes start")
            scenario = (row["scenario"] or "").strip()
            attack = (row["attack"] or "").strip()
            if not scenario or not attack:
                raise ValueError(f"{path}:{n}: scenario and attack must be non-empty")
            windows.append(AttackWindow(scenario, attack, start, end))
    if not windows:
        raise ValueError(f"{path}: no rows")
    return WindowIndex(windows)


def _epoch_of(timestamp: str | None) -> float | None:
    if not timestamp:
        return None
    try:
        return datetime.fromisoformat(timestamp).timestamp()
    except ValueError:
        return None


def align_alert(alert: dict[str, Any], index: WindowIndex) -> dict[str, Any]:
    """Return `alert` with its label fields filled in. Does not mutate the input.

    An alert with no usable timestamp cannot be placed relative to the windows and
    is left unlabelled rather than defaulted to benign, which would quietly turn a
    parsing problem into a ground-truth claim.
    """
    out = dict(alert)
    epoch = _epoch_of(alert.get("timestamp"))
    if epoch is None:
        out["label"] = None
        out["label_source"] = None
        out["attack_phase"] = None
        return out

    window = index.find(str(alert.get("scenario", "")), epoch)
    if window is None:
        out["label"] = LABEL_BENIGN
        out["attack_phase"] = None
    else:
        out["label"] = LABEL_AMBIGUOUS
        out["attack_phase"] = window.attack
    out["label_source"] = LABEL_SOURCE_WINDOW
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Assign window-based labels to a normalized corpus.",
    )
    parser.add_argument("--corpus", type=Path, required=True,
                        help="Normalized corpus JSONL from normalize.py")
    parser.add_argument("--labels", type=Path, required=True,
                        help="labels.csv from the AIT-ADS archive")
    parser.add_argument("--out", type=Path, required=True,
                        help="Output JSONL. May be the same path as --corpus.")
    args = parser.parse_args(argv)

    index = load_windows(args.labels)

    counts: Counter[str] = Counter()
    by_phase: Counter[str] = Counter()
    # Composition of alerts inside against outside the windows. This is what the
    # attribution rules and the golden-subset sampling will be designed from.
    inside_names: Counter[str] = Counter()
    outside_names: Counter[str] = Counter()
    scenarios_seen: set[str] = set()

    tmp = args.out.with_suffix(args.out.suffix + ".partial")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with open(args.corpus, encoding="utf-8") as src, \
         open(tmp, "w", encoding="utf-8", newline="\n") as dst:
        for n, line in enumerate(src, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                alert = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{args.corpus}:{n}: malformed corpus line: {exc}") from exc

            scenarios_seen.add(str(alert.get("scenario", "")))
            aligned = align_alert(alert, index)
            counts[str(aligned["label"])] += 1
            name = str(aligned.get("alert_name") or "<none>")
            if aligned["label"] == LABEL_AMBIGUOUS:
                by_phase[str(aligned["attack_phase"])] += 1
                inside_names[name] += 1
            elif aligned["label"] == LABEL_BENIGN:
                outside_names[name] += 1
            dst.write(json.dumps(aligned, ensure_ascii=False) + "\n")

    tmp.replace(args.out)

    unknown = scenarios_seen - index.scenarios - {""}
    if unknown:
        print(f"WARNING: no windows for scenario(s): {sorted(unknown)}", file=sys.stderr)

    report = {
        "labels": dict(counts.most_common()),
        "by_attack_phase": dict(by_phase.most_common()),
        "top_alert_names_inside_windows": dict(inside_names.most_common(25)),
        "top_alert_names_outside_windows": dict(outside_names.most_common(25)),
        "note": (
            "ambiguous means the alert coincides with an attack phase, not that it "
            "was caused by it. Positive labels come from the golden subset and from "
            "the event-level alignment, not from this stage."
        ),
    }
    report_path = args.out.with_name(args.out.stem + "_align_report.json")
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    total = sum(counts.values()) or 1
    print(
        f"\n{total} alerts labelled -> {args.out}\n"
        + "".join(f"  {k}: {v} ({100 * v / total:.1f}%)\n" for k, v in counts.most_common())
        + f"  report: {report_path}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
