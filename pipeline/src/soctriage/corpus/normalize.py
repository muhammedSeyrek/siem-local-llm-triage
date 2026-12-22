"""Normalize raw AIT-ADS alerts into the corpus schema.

Reads `<scenario>_wazuh.json` files, which despite the name hold alerts from two
detectors: rule-based Wazuh alerts and network-based Suricata alerts. Both are
JSON Lines, one alert per line, so everything here streams; the largest scenario
file is around 650 MB and must never be loaded whole.

Labels are deliberately NOT assigned here. This stage produces the structural
normalization only, and leaves every label field null for `align.py` to fill from
`labels.csv`. Keeping the two apart means a change to the label alignment
procedure does not force a re-parse of 2.7 GB of raw alerts.

The raw files are untrusted third-party input: paths are taken as arguments, every
field is read defensively, and a line that cannot be parsed is counted and skipped
rather than aborting the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

__all__ = ["NormalizedAlert", "normalize_line", "normalize_file", "Stats"]

# Field order of the corpus schema. Kept explicit so that a reordering shows up as
# a diff here rather than silently changing every downstream file.
CORPUS_FIELDS = (
    "alert_id",
    "source",
    "scenario",
    "timestamp",
    "rule_id",
    "rule_level",
    "rule_description",
    "alert_name",
    "agent_name",
    "agent_ip",
    "host",
    "location",
    "source_alert_id",
    "raw_json",
    "label",
    "label_source",
    "attack_phase",
    "gt_technique",
    "annotator_agreement",
)


@dataclass(slots=True)
class NormalizedAlert:
    """One alert in the corpus schema.

    `alert_name`, `agent_ip` and `host` exist because `labels.csv` identifies an
    alert by name, ip and host rather than by any id present in the alert itself;
    `align.py` needs all three. `source_alert_id` keeps the detector's own id,
    which is not unique across scenarios and so cannot serve as `alert_id`.
    """

    alert_id: str
    source: str
    scenario: str
    timestamp: str | None
    rule_id: str | None
    rule_level: int | None
    rule_description: str | None
    alert_name: str | None
    agent_name: str | None
    agent_ip: str | None
    host: str | None
    location: str | None
    source_alert_id: str | None
    raw_json: str
    # Filled by align.py, never here.
    label: str | None = None
    label_source: str | None = None
    attack_phase: str | None = None
    gt_technique: str | None = None
    annotator_agreement: float | None = None

    def to_json(self) -> str:
        d = asdict(self)
        return json.dumps({k: d[k] for k in CORPUS_FIELDS}, ensure_ascii=False)


@dataclass
class Stats:
    """Counters for one normalization run, written beside the corpus."""

    lines_read: int = 0
    alerts_written: int = 0
    parse_failures: int = 0
    dropped_below_level: int = 0
    by_source: Counter[str] = field(default_factory=Counter)
    by_scenario: Counter[str] = field(default_factory=Counter)
    rule_level_hist: Counter[int] = field(default_factory=Counter)
    key_shapes: Counter[str] = field(default_factory=Counter)
    missing_timestamp: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "lines_read": self.lines_read,
            "alerts_written": self.alerts_written,
            "parse_failures": self.parse_failures,
            "dropped_below_level": self.dropped_below_level,
            "missing_timestamp": self.missing_timestamp,
            "by_source": dict(self.by_source.most_common()),
            "by_scenario": dict(sorted(self.by_scenario.items())),
            "rule_level_hist": {str(k): v for k, v in sorted(self.rule_level_hist.items())},
            "key_shapes": dict(self.key_shapes.most_common(20)),
        }


def _detect_source(obj: dict[str, Any]) -> str:
    """Suricata alerts arrive nested under `data`; Wazuh log alerts do not.

    The discriminator is `data.alert`, which only Suricata emits. `data` alone is
    not enough: Wazuh decoders also populate it for parsed log fields.
    """
    data = obj.get("data")
    if isinstance(data, dict) and isinstance(data.get("alert"), dict):
        return "suricata"
    return "wazuh"


def _as_int(value: Any) -> int | None:
    """Rule levels arrive as both int and str across the corpus."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _canonical_timestamp(raw: Any) -> str | None:
    """`2022-01-21T00:02:27.000000Z` to `2022-01-21T00:02:27+00:00`.

    Returns None rather than guessing when the value is absent or unparseable;
    an alert with no timestamp cannot be aligned and must be visible as such.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.isoformat()


def _alert_id(scenario: str, line: str) -> str:
    """Deterministic content hash.

    The detector's own `id` is not unique across scenarios, and line numbers are
    not stable if the upstream archive is ever re-released. Hashing the scenario
    together with the verbatim line gives an id that is reproducible from the raw
    data alone and that makes exact duplicates collide visibly.
    """
    h = hashlib.sha256()
    h.update(scenario.encode("utf-8"))
    h.update(b"\x00")
    h.update(line.encode("utf-8"))
    return h.hexdigest()[:16]


def normalize_line(line: str, scenario: str) -> NormalizedAlert | None:
    """Normalize one JSONL line. Returns None when the line is not a JSON object."""
    stripped = line.strip()
    if not stripped:
        return None
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None

    source = _detect_source(obj)
    rule = obj.get("rule") if isinstance(obj.get("rule"), dict) else {}
    agent = obj.get("agent") if isinstance(obj.get("agent"), dict) else {}
    predecoder = obj.get("predecoder") if isinstance(obj.get("predecoder"), dict) else {}
    data = obj.get("data") if isinstance(obj.get("data"), dict) else {}
    suricata_alert = data.get("alert") if isinstance(data.get("alert"), dict) else {}

    rule_description = rule.get("description")
    # The name labels.csv matches on: Suricata identifies an alert by its signature,
    # Wazuh by its rule description.
    alert_name = suricata_alert.get("signature") if source == "suricata" else rule_description

    # Host is reported in three different places depending on the alert shape.
    host = predecoder.get("hostname") or data.get("hostname") or agent.get("name")

    return NormalizedAlert(
        alert_id=_alert_id(scenario, stripped),
        source=source,
        scenario=scenario,
        timestamp=_canonical_timestamp(obj.get("@timestamp")),
        rule_id=str(rule["id"]) if rule.get("id") is not None else None,
        rule_level=_as_int(rule.get("level")),
        rule_description=rule_description,
        alert_name=alert_name,
        agent_name=agent.get("name"),
        agent_ip=agent.get("ip"),
        host=host,
        location=obj.get("location"),
        source_alert_id=str(obj["id"]) if obj.get("id") is not None else None,
        raw_json=stripped,
    )


def _scenario_of(path: Path) -> str:
    """`russellmitchell_wazuh.json` to `russellmitchell`."""
    return path.name.split("_")[0]


def normalize_file(
    path: Path,
    stats: Stats,
    min_rule_level: int = 0,
) -> Iterator[NormalizedAlert]:
    """Stream one `<scenario>_wazuh.json` file."""
    scenario = _scenario_of(path)
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            stats.lines_read += 1
            alert = normalize_line(line, scenario)
            if alert is None:
                stats.parse_failures += 1
                continue

            try:
                shape = ",".join(sorted(json.loads(line.strip())))
            except json.JSONDecodeError:
                shape = "<unparsed>"
            stats.key_shapes[shape] += 1

            if alert.rule_level is not None:
                stats.rule_level_hist[alert.rule_level] += 1
            if alert.timestamp is None:
                stats.missing_timestamp += 1

            # The operational funnel. Suricata alerts carry a Wazuh rule level too,
            # so the threshold applies uniformly; an alert with no level is kept and
            # shows up in the stats as such, rather than being silently discarded.
            if min_rule_level and alert.rule_level is not None:
                if alert.rule_level < min_rule_level:
                    stats.dropped_below_level += 1
                    continue

            stats.by_source[alert.source] += 1
            stats.by_scenario[alert.scenario] += 1
            stats.alerts_written += 1
            yield alert


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Normalize raw AIT-ADS alerts into the corpus schema.",
    )
    parser.add_argument(
        "--raw",
        type=Path,
        required=True,
        help="Directory holding the raw data, e.g. corpus/raw. Read as untrusted input.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output JSONL, e.g. corpus/corpus_v1.jsonl",
    )
    parser.add_argument(
        "--dataset",
        default="ait_ads",
        help="Subdirectory of --raw to read. Default: ait_ads",
    )
    parser.add_argument(
        "--min-rule-level",
        type=int,
        default=0,
        help=(
            "Operational funnel: drop alerts below this Wazuh rule level. "
            "Default 0 keeps everything, so the threshold can be chosen from the "
            "rule_level histogram this run writes rather than guessed."
        ),
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        metavar="NAME",
        help=(
            "Process only these scenarios, e.g. --scenarios russellmitchell. "
            "Phase 7 splits train and test by scenario, so this is also how those "
            "subsets are built. Default: all scenarios found."
        ),
    )
    parser.add_argument(
        "--limit-per-file",
        type=int,
        default=0,
        help="Stop after this many lines per file. For smoke-testing only.",
    )
    args = parser.parse_args(argv)

    raw_dir: Path = args.raw / args.dataset
    if not raw_dir.is_dir():
        parser.error(f"not a directory: {raw_dir}")

    # Sorted, so the corpus is byte-identical across runs on the same input.
    files = sorted(raw_dir.glob("*_wazuh.json"))
    if args.scenarios:
        wanted = set(args.scenarios)
        available = {_scenario_of(f) for f in files}
        unknown = wanted - available
        if unknown:
            parser.error(
                f"unknown scenario(s) {sorted(unknown)}; available: {sorted(available)}"
            )
        files = [f for f in files if _scenario_of(f) in wanted]
    if not files:
        parser.error(f"no *_wazuh.json files under {raw_dir}")

    stats = Stats()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".partial")

    with open(tmp, "w", encoding="utf-8", newline="\n") as out:
        for path in files:
            print(f"  {path.name} ({path.stat().st_size / 1e6:.0f} MB)", file=sys.stderr)
            written_here = 0
            for alert in normalize_file(path, stats, args.min_rule_level):
                out.write(alert.to_json() + "\n")
                written_here += 1
                if args.limit_per_file and written_here >= args.limit_per_file:
                    break

    tmp.replace(args.out)

    stats_path = args.out.with_name(args.out.stem + "_normalize_stats.json")
    stats_path.write_text(
        json.dumps(stats.as_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(
        f"\n{stats.alerts_written} alerts written to {args.out}\n"
        f"  by source: {dict(stats.by_source.most_common())}\n"
        f"  parse failures: {stats.parse_failures}\n"
        f"  missing timestamp: {stats.missing_timestamp}\n"
        f"  stats: {stats_path}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
