"""Build the golden-subset annotation workbook and its answer key.

Draws the golden subset from `core_2000`, so the human labels land on alerts that
are already in the split the main results are computed on.

Two files come out:

* `annotation_set.csv` - what each annotator fills in. Every label the pipeline
  has already derived is stripped: the window label, the attack phase, the label
  source and any event-level label. Rows are shuffled, because leaving them in
  timestamp order would make the attack block obvious from the surrounding rows
  and would defeat the point of withholding the window label.
* `annotation_key.csv` - alert_id against the withheld labels, for scoring once
  annotation is finished. This file must not be shown to annotators.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

__all__ = ["ANNOTATOR_COLUMNS", "KEY_COLUMNS", "build"]

# What the annotator sees. `label` and `reason` are the two they fill in.
ANNOTATOR_COLUMNS = (
    "alert_id",
    "scenario",
    "timestamp",
    "source",
    "rule_level",
    "rule_id",
    "alert_name",
    "host",
    "agent_ip",
    "location",
    "raw_line",
    "label",
    "reason",
)

KEY_COLUMNS = ("alert_id", "window_label", "attack_phase", "label_source", "gt_technique")

WITHHELD = ("label", "label_source", "attack_phase", "gt_technique", "annotator_agreement")


def _shuffle_key(seed: str, alert_id: str) -> int:
    h = hashlib.blake2b(alert_id.encode("utf-8"), key=seed.encode("utf-8"), digest_size=8)
    return int.from_bytes(h.digest(), "big")


def _raw_line(alert: dict[str, Any]) -> str:
    """The log line the alert was raised on, or the closest thing available.

    Wazuh alerts carry `full_log`. Suricata records do not; for those the
    signature and the addresses are what an analyst would have to go on.
    """
    try:
        raw = json.loads(alert.get("raw_json") or "{}")
    except json.JSONDecodeError:
        return ""
    full_log = raw.get("full_log")
    if isinstance(full_log, str) and full_log.strip():
        return full_log.strip()

    data = raw.get("data") if isinstance(raw.get("data"), dict) else {}
    alert_part = data.get("alert") if isinstance(data.get("alert"), dict) else {}
    bits = [
        str(alert_part.get("signature") or ""),
        f"{data.get('src_ip', '?')}:{data.get('src_port', '?')}"
        f" -> {data.get('dest_ip', '?')}:{data.get('dest_port', '?')}",
        str(data.get("proto") or ""),
        str(alert_part.get("category") or ""),
    ]
    return "  ".join(b for b in bits if b).strip()


def build(corpus: Path, out_dir: Path, size: int, seed: str) -> tuple[int, dict[str, int]]:
    alerts: list[dict[str, Any]] = []
    with open(corpus, encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                alerts.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{corpus}:{n}: {exc}") from exc

    if len(alerts) < size:
        print(f"WARNING: {corpus} holds {len(alerts)} alerts, {size} requested",
              file=sys.stderr)

    # Deterministic shuffle, then take the first `size`.
    alerts.sort(key=lambda a: _shuffle_key(seed, str(a.get("alert_id", ""))))
    chosen = alerts[:size]

    out_dir.mkdir(parents=True, exist_ok=True)
    set_path = out_dir / "annotation_set.csv"
    key_path = out_dir / "annotation_key.csv"

    with open(set_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ANNOTATOR_COLUMNS))
        w.writeheader()
        for a in chosen:
            row = {c: a.get(c, "") for c in ANNOTATOR_COLUMNS}
            row["raw_line"] = _raw_line(a)
            row["label"] = ""
            row["reason"] = ""
            w.writerow(row)

    with open(key_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(KEY_COLUMNS))
        w.writeheader()
        for a in chosen:
            gt = a.get("gt_technique")
            w.writerow({
                "alert_id": a.get("alert_id", ""),
                "window_label": a.get("label", ""),
                "attack_phase": a.get("attack_phase") or "",
                "label_source": a.get("label_source") or "",
                "gt_technique": ";".join(gt) if isinstance(gt, list) else (gt or ""),
            })

    by_scenario: dict[str, int] = {}
    for a in chosen:
        key = str(a.get("scenario"))
        by_scenario[key] = by_scenario.get(key, 0) + 1
    return len(chosen), by_scenario


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build the golden-subset annotation workbook.")
    p.add_argument("--corpus", type=Path, default=Path("corpus/splits/core_2000.jsonl"))
    p.add_argument("--out", type=Path, default=Path("corpus/annotation"))
    p.add_argument("--size", type=int, default=500)
    p.add_argument("--seed", default="golden_v1")
    args = p.parse_args(argv)

    n, by_scenario = build(args.corpus, args.out, args.size, args.seed)
    print(f"{n} alerts -> {args.out / 'annotation_set.csv'}", file=sys.stderr)
    print(f"  key (do not share with annotators): {args.out / 'annotation_key.csv'}",
          file=sys.stderr)
    print(f"  by scenario: {dict(sorted(by_scenario.items()))}", file=sys.stderr)
    print(f"  withheld from the workbook: {', '.join(WITHHELD)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
