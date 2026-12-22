"""Tests for the AIT-ADS normalizer.

Fixtures are trimmed copies of real lines from `russellmitchell_wazuh.json`, so
the shapes exercised here are shapes that actually occur in the archive.
"""

import json

import pytest

from soctriage.corpus.normalize import (
    CORPUS_FIELDS,
    Stats,
    normalize_file,
    normalize_line,
)

WAZUH_LOG = json.dumps({
    "predecoder": {"hostname": "mail", "program_name": "freshclam",
                   "timestamp": "Jan 21 00:02:27"},
    "agent": {"ip": "172.19.130.4", "name": "wazuh-client", "id": "19"},
    "manager": {"name": "wazuh.manager"},
    "rule": {"firedtimes": 1, "mail": False, "level": 3,
             "description": "ClamAV database update",
             "groups": ["clamd", "freshclam", "virus"], "id": "52507"},
    "decoder": {"name": "freshclam"},
    "full_log": "Jan 21 00:02:27 mail freshclam[31104]: ClamAV update process started",
    "input": {"type": "log"},
    "@timestamp": "2022-01-21T00:02:27.000000Z",
    "location": "/var/log/syslog",
    "id": "1685715378.241",
})

SURICATA = json.dumps({
    "agent": {"ip": "10.143.0.103", "name": "wazuh-client", "id": "16"},
    "manager": {"name": "wazuh.manager"},
    "data": {
        "app_proto": "http", "in_iface": "ens3", "src_ip": "10.143.0.103",
        "src_port": "44510", "event_type": "alert",
        "alert": {"severity": "3", "signature_id": "2013504",
                  "signature": "ET POLICY GNU/Linux APT User-Agent Outbound",
                  "action": "allowed", "category": "Not Suspicious Traffic"},
        "dest_ip": "91.189.95.85", "proto": "TCP",
    },
    "decoder": {"name": "json"},
    "rule": {"level": 3, "description": "Suricata: Alert - ET POLICY", "id": "86601"},
    "input": {"type": "log"},
    "@timestamp": "2022-01-21T00:05:11.000000Z",
    "location": "/var/log/suricata/eve.json",
    "id": "1685715379.512",
})

# Wazuh decoders also populate `data`, but without `alert`. This must not be
# mistaken for a Suricata record.
WAZUH_WITH_DATA = json.dumps({
    "agent": {"ip": "10.143.0.12", "name": "wazuh-client", "id": "4"},
    "data": {"srcip": "10.143.0.254", "srcuser": "root"},
    "rule": {"level": 5, "description": "SSH authentication failure", "id": "5716"},
    "decoder": {"name": "sshd"},
    "full_log": "Failed password for root",
    "@timestamp": "2022-01-21T03:14:00.000000Z",
    "location": "/var/log/auth.log",
    "id": "1685715380.001",
})


def test_wazuh_log_alert():
    a = normalize_line(WAZUH_LOG, "russellmitchell")
    assert a is not None
    assert a.source == "wazuh"
    assert a.scenario == "russellmitchell"
    assert a.rule_id == "52507"
    assert a.rule_level == 3
    assert a.rule_description == "ClamAV database update"
    assert a.alert_name == "ClamAV database update"
    assert a.host == "mail"
    assert a.agent_ip == "172.19.130.4"
    assert a.source_alert_id == "1685715378.241"
    assert a.timestamp == "2022-01-21T00:02:27+00:00"


def test_suricata_alert_is_detected_by_data_alert():
    a = normalize_line(SURICATA, "russellmitchell")
    assert a is not None
    assert a.source == "suricata"
    # labels.csv matches Suricata alerts on the signature, not the Wazuh wrapper text.
    assert a.alert_name == "ET POLICY GNU/Linux APT User-Agent Outbound"
    assert a.rule_description == "Suricata: Alert - ET POLICY"
    assert a.rule_level == 3


def test_data_without_alert_is_still_wazuh():
    a = normalize_line(WAZUH_WITH_DATA, "shaw")
    assert a is not None
    assert a.source == "wazuh"
    assert a.alert_name == "SSH authentication failure"
    # No predecoder: host falls back to the agent name.
    assert a.host == "wazuh-client"


def test_label_fields_are_left_for_align():
    a = normalize_line(WAZUH_LOG, "fox")
    assert (a.label, a.label_source, a.attack_phase, a.gt_technique,
            a.annotator_agreement) == (None, None, None, None, None)


def test_raw_json_is_preserved_verbatim():
    a = normalize_line(WAZUH_LOG, "fox")
    assert json.loads(a.raw_json) == json.loads(WAZUH_LOG)


def test_serialized_field_order_matches_the_schema():
    a = normalize_line(WAZUH_LOG, "fox")
    assert list(json.loads(a.to_json())) == list(CORPUS_FIELDS)


def test_alert_id_is_deterministic_and_scenario_scoped():
    one = normalize_line(WAZUH_LOG, "fox")
    same = normalize_line(WAZUH_LOG, "fox")
    other = normalize_line(WAZUH_LOG, "shaw")
    assert one.alert_id == same.alert_id
    assert one.alert_id != other.alert_id
    assert len(one.alert_id) == 16


@pytest.mark.parametrize("line", ["", "   ", "not json", "[1,2,3]", '"a string"', "null"])
def test_unparseable_lines_return_none(line):
    assert normalize_line(line, "fox") is None


def test_missing_fields_do_not_raise():
    a = normalize_line("{}", "fox")
    assert a is not None
    assert (a.rule_id, a.rule_level, a.timestamp, a.host) == (None, None, None, None)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2022-01-21T00:02:27.000000Z", "2022-01-21T00:02:27+00:00"),
        ("2022-01-21T00:02:27+03:00", "2022-01-21T00:02:27+03:00"),
        ("not a date", None),
        ("", None),
        (None, None),
        (12345, None),
    ],
)
def test_timestamp_canonicalization(raw, expected):
    a = normalize_line(json.dumps({"@timestamp": raw}), "fox")
    assert a.timestamp == expected


@pytest.mark.parametrize(
    ("level", "expected"),
    [(3, 3), ("3", 3), (" 7 ", 7), (None, None), ("high", None), (True, None)],
)
def test_rule_level_accepts_int_and_string(level, expected):
    a = normalize_line(json.dumps({"rule": {"level": level}}), "fox")
    assert a.rule_level == expected


def _write(tmp_path, name, lines):
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_normalize_file_counts_and_scenario(tmp_path):
    p = _write(tmp_path, "russellmitchell_wazuh.json",
               [WAZUH_LOG, SURICATA, "garbage", "", WAZUH_WITH_DATA])
    stats = Stats()
    alerts = list(normalize_file(p, stats))
    assert len(alerts) == 3
    assert stats.parse_failures == 1
    assert stats.by_source == {"wazuh": 2, "suricata": 1}
    assert stats.by_scenario == {"russellmitchell": 3}
    assert all(a.scenario == "russellmitchell" for a in alerts)


def test_min_rule_level_filters_and_counts(tmp_path):
    p = _write(tmp_path, "fox_wazuh.json", [WAZUH_LOG, SURICATA, WAZUH_WITH_DATA])
    stats = Stats()
    alerts = list(normalize_file(p, stats, min_rule_level=5))
    assert [a.rule_level for a in alerts] == [5]
    assert stats.dropped_below_level == 2


def test_rule_level_histogram_is_collected(tmp_path):
    p = _write(tmp_path, "fox_wazuh.json", [WAZUH_LOG, SURICATA, WAZUH_WITH_DATA])
    stats = Stats()
    list(normalize_file(p, stats))
    assert stats.rule_level_hist == {3: 2, 5: 1}


def test_scenario_filter_selects_and_validates(tmp_path, capsys):
    from soctriage.corpus.normalize import main

    raw = tmp_path / "raw" / "ait_ads"
    raw.mkdir(parents=True)
    for scenario in ("fox", "shaw"):
        (raw / f"{scenario}_wazuh.json").write_text(WAZUH_LOG + "\n", encoding="utf-8")
    out = tmp_path / "corpus.jsonl"

    assert main(["--raw", str(tmp_path / "raw"), "--out", str(out),
                 "--scenarios", "fox"]) == 0
    written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert {a["scenario"] for a in written} == {"fox"}

    with pytest.raises(SystemExit):
        main(["--raw", str(tmp_path / "raw"), "--out", str(out),
              "--scenarios", "nosuch"])
