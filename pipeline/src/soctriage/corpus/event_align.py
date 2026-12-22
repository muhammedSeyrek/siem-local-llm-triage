"""Event-level ground truth from AIT-LDSv2, used to validate the window labels.

`align.py` can only say that an alert coincided with an attack phase. AIT-LDSv2
ships per-line annotations of the original logs, so for the scenarios whose log
data is available the question "was this alert caused by the attack" can be
answered directly, and the window-based labels can be scored against it.

Matching strategy
-----------------
A Wazuh alert carries `full_log`, the verbatim log line that produced it. The
AIT-LDSv2 `labels/` tree mirrors `gather/` file for file, annotating lines by
number. So rather than mapping an alert's `location` onto a gathered path, which
does not hold (`/var/log/apache2/intranet-access.log` is gathered as
`intranet.smith.russellmitchell.com-access.log.2`), this module indexes the
*content* of every line of every labelled log file and looks the alert's
`full_log` up in that index. Nothing has to be hand-mapped, so nothing has to be
justified beyond the data itself.

Three outcomes per alert:

* `attack`    - the line is annotated, and every line with that exact content is
                annotated consistently. `gt_technique` carries the attack steps.
* `benign`    - the line exists in a labelled file but is not annotated, or does
                not appear in any labelled file at all. The data set's convention
                is that an event with no label entry is normal.
* `None`      - the alert carries no `full_log` (most Suricata records), so this
                procedure cannot reach it. Left unlabelled rather than guessed.

An alert whose content matches both annotated and unannotated lines is reported
as a conflict and left `ambiguous`; the count is part of the report, because a
procedure that silently resolved these would be hiding its own error rate.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["LabelIndex", "build_index", "LABEL_SOURCE_EVENT"]

LABEL_SOURCE_EVENT = "event"


@dataclass
class LabelIndex:
    """Maps verbatim log-line content to the attack steps annotated on it."""

    # content -> set of attack-step labels seen on annotated lines with that content
    labelled: dict[str, frozenset[str]] = field(default_factory=dict)
    # content values that also occur on at least one unannotated line
    also_unlabelled: set[str] = field(default_factory=set)
    # every content value seen in a labelled file, annotated or not
    known: set[str] = field(default_factory=set)

    files_indexed: int = 0
    lines_indexed: int = 0
    annotations_read: int = 0
    annotations_unmatched: int = 0

    def lookup(self, content: str) -> tuple[str, frozenset[str]]:
        """Return (outcome, attack steps) for one log line.

        Outcomes: "attack", "benign", "conflict".
        """
        labels = self.labelled.get(content)
        if labels is None:
            return "benign", frozenset()
        if content in self.also_unlabelled:
            return "conflict", labels
        return "attack", labels


def build_index(root: Path) -> LabelIndex:
    """Index every log file under `root/gather` that has a `root/labels` twin."""
    labels_root = root / "labels"
    gather_root = root / "gather"
    if not labels_root.is_dir():
        raise FileNotFoundError(f"no labels directory under {root}")
    if not gather_root.is_dir():
        raise FileNotFoundError(f"no gather directory under {root}")

    index = LabelIndex()
    annotated_content: dict[str, set[str]] = defaultdict(set)

    for label_file in sorted(p for p in labels_root.rglob("*") if p.is_file()):
        rel = label_file.relative_to(labels_root)
        log_file = gather_root / rel
        if not log_file.is_file():
            print(f"  WARNING: no gathered log for {rel}", file=sys.stderr)
            continue

        # Line numbers in the label file are 1-based into the log file.
        annotations: dict[int, frozenset[str]] = {}
        with open(label_file, encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    entry = json.loads(raw)
                    line_no = int(entry["line"])
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
                steps = entry.get("labels") or []
                if isinstance(steps, list):
                    annotations[line_no] = frozenset(str(s) for s in steps)
                index.annotations_read += 1

        with open(log_file, encoding="utf-8", errors="replace") as fh:
            for line_no, line in enumerate(fh, start=1):
                content = line.rstrip("\n").rstrip("\r")
                index.known.add(content)
                index.lines_indexed += 1
                steps = annotations.pop(line_no, None)
                if steps is None:
                    index.also_unlabelled.add(content)
                else:
                    annotated_content[content] |= steps

        # Annotations pointing past the end of the log file: report, never ignore.
        index.annotations_unmatched += len(annotations)
        index.files_indexed += 1

    index.labelled = {c: frozenset(s) for c, s in annotated_content.items()}
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Assign event-level labels from AIT-LDSv2 and score the window labels.",
    )
    parser.add_argument("--corpus", type=Path, required=True,
                        help="Corpus JSONL, already window-aligned by align.py")
    parser.add_argument("--ldsv2", type=Path, required=True,
                        help="Extracted AIT-LDSv2 scenario root, holding labels/ and gather/")
    parser.add_argument("--scenario", required=True,
                        help="Scenario this log data belongs to, e.g. russellmitchell")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    print(f"Indexing {args.ldsv2} ...", file=sys.stderr)
    index = build_index(args.ldsv2)
    print(
        f"  {index.files_indexed} files, {index.lines_indexed} lines, "
        f"{index.annotations_read} annotations, "
        f"{index.annotations_unmatched} annotations past end of file",
        file=sys.stderr,
    )

    outcomes: Counter[str] = Counter()
    steps_seen: Counter[str] = Counter()
    # window label against event label, for the scenario this log data covers
    confusion: Counter[tuple[str, str]] = Counter()
    skipped_other_scenario = 0
    no_full_log = 0

    tmp = args.out.with_suffix(args.out.suffix + ".partial")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with open(args.corpus, encoding="utf-8") as src, \
         open(tmp, "w", encoding="utf-8", newline="\n") as dst:
        for line in src:
            line = line.strip()
            if not line:
                continue
            alert = json.loads(line)

            if alert.get("scenario") != args.scenario:
                skipped_other_scenario += 1
                dst.write(json.dumps(alert, ensure_ascii=False) + "\n")
                continue

            window_label = str(alert.get("label"))
            try:
                full_log = json.loads(alert["raw_json"]).get("full_log")
            except (KeyError, json.JSONDecodeError):
                full_log = None

            if not isinstance(full_log, str) or not full_log:
                no_full_log += 1
                outcomes["uncoverable"] += 1
                confusion[(window_label, "uncoverable")] += 1
                dst.write(json.dumps(alert, ensure_ascii=False) + "\n")
                continue

            outcome, steps = index.lookup(full_log.rstrip("\n").rstrip("\r"))
            outcomes[outcome] += 1
            confusion[(window_label, outcome)] += 1

            if outcome == "attack":
                alert["label"] = "attack"
                alert["gt_technique"] = sorted(steps)
                for s in steps:
                    steps_seen[s] += 1
            elif outcome == "benign":
                alert["label"] = "benign"
                alert["gt_technique"] = None
            else:
                alert["label"] = "ambiguous"
                alert["gt_technique"] = sorted(steps)
            alert["label_source"] = LABEL_SOURCE_EVENT

            dst.write(json.dumps(alert, ensure_ascii=False) + "\n")

    tmp.replace(args.out)

    report = {
        "scenario": args.scenario,
        "index": {
            "files": index.files_indexed,
            "lines": index.lines_indexed,
            "annotations": index.annotations_read,
            "annotations_past_end_of_file": index.annotations_unmatched,
            "distinct_annotated_contents": len(index.labelled),
        },
        "outcomes": dict(outcomes.most_common()),
        "alerts_without_full_log": no_full_log,
        "alerts_in_other_scenarios_untouched": skipped_other_scenario,
        "attack_steps": dict(steps_seen.most_common()),
        "window_label_vs_event_label": {
            f"{w} -> {e}": n for (w, e), n in sorted(confusion.items())
        },
    }
    report_path = args.out.with_name(args.out.stem + "_event_align_report.json")
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"\n{args.out}\n  outcomes: {dict(outcomes.most_common())}\n"
          f"  report: {report_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
