"""Tests for the annotation workbook builder."""

import csv
import json

from soctriage.corpus.make_annotation_set import ANNOTATOR_COLUMNS, WITHHELD, build


def alert(i, scenario="fox", label="ambiguous", full_log="GET /x", phase="dirb"):
    return {
        "alert_id": f"id{i}", "scenario": scenario, "timestamp": f"2022-01-2{i % 9}T00:00:00+00:00",
        "source": "wazuh", "rule_level": 5, "rule_id": "31101",
        "alert_name": "Web server 400 error code.", "host": "intranet",
        "agent_ip": "10.0.0.1", "location": "/var/log/apache2/a.log",
        "raw_json": json.dumps({"full_log": full_log}),
        "label": label, "label_source": "window", "attack_phase": phase,
        "gt_technique": ["dirb", "foothold"], "annotator_agreement": None,
    }


def _corpus(tmp_path, alerts):
    p = tmp_path / "core.jsonl"
    p.write_text("\n".join(json.dumps(a) for a in alerts) + "\n", encoding="utf-8")
    return p


def _rows(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_workbook_has_the_annotator_columns_only(tmp_path):
    build(_corpus(tmp_path, [alert(i) for i in range(50)]), tmp_path / "out", 20, "s")
    rows = _rows(tmp_path / "out" / "annotation_set.csv")
    assert len(rows) == 20
    assert list(rows[0]) == list(ANNOTATOR_COLUMNS)


def test_every_derived_label_is_withheld(tmp_path):
    build(_corpus(tmp_path, [alert(i) for i in range(50)]), tmp_path / "out", 20, "s")
    text = (tmp_path / "out" / "annotation_set.csv").read_text(encoding="utf-8")
    for field in WITHHELD:
        if field == "label":
            continue  # present, but as an empty column for the annotator to fill
        assert field not in text.split("\n")[0]
    rows = _rows(tmp_path / "out" / "annotation_set.csv")
    assert all(r["label"] == "" and r["reason"] == "" for r in rows)
    assert "ambiguous" not in text and "dirb" not in text


def test_key_carries_the_withheld_labels(tmp_path):
    build(_corpus(tmp_path, [alert(i) for i in range(50)]), tmp_path / "out", 20, "s")
    key = _rows(tmp_path / "out" / "annotation_key.csv")
    assert len(key) == 20
    assert key[0]["window_label"] == "ambiguous"
    assert key[0]["gt_technique"] == "dirb;foothold"


def test_rows_are_not_in_timestamp_order(tmp_path):
    pool = [alert(i) for i in range(200)]
    build(_corpus(tmp_path, pool), tmp_path / "out", 100, "s")
    ids = [r["alert_id"] for r in _rows(tmp_path / "out" / "annotation_set.csv")]
    assert ids != [a["alert_id"] for a in pool[:100]]


def test_selection_is_deterministic(tmp_path):
    pool = [alert(i) for i in range(200)]
    build(_corpus(tmp_path, pool), tmp_path / "a", 50, "s")
    build(_corpus(tmp_path, pool), tmp_path / "b", 50, "s")
    assert _rows(tmp_path / "a" / "annotation_set.csv") == \
           _rows(tmp_path / "b" / "annotation_set.csv")


def test_suricata_records_get_a_readable_line(tmp_path):
    a = alert(1)
    a["raw_json"] = json.dumps({"data": {
        "alert": {"signature": "ET SCAN Nmap Scripting Engine", "category": "Attempted Recon"},
        "src_ip": "10.0.0.9", "src_port": "4444",
        "dest_ip": "10.0.0.1", "dest_port": "80", "proto": "TCP"}})
    build(_corpus(tmp_path, [a]), tmp_path / "out", 1, "s")
    line = _rows(tmp_path / "out" / "annotation_set.csv")[0]["raw_line"]
    assert "ET SCAN Nmap Scripting Engine" in line
    assert "10.0.0.9:4444 -> 10.0.0.1:80" in line


def test_key_and_workbook_cover_the_same_alerts(tmp_path):
    build(_corpus(tmp_path, [alert(i) for i in range(80)]), tmp_path / "out", 30, "s")
    a = {r["alert_id"] for r in _rows(tmp_path / "out" / "annotation_set.csv")}
    b = {r["alert_id"] for r in _rows(tmp_path / "out" / "annotation_key.csv")}
    assert a == b
