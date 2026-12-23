"""Tests for the Wazuh rule-based ATT&CK baseline."""

import json

from soctriage.retrieval.evaluate import wazuh_techniques


def alert(mitre=None, extra=None):
    rule = {"id": "9701", "description": "Dovecot Authentication Success."}
    if mitre is not None:
        rule["mitre"] = mitre
    raw = {"rule": rule}
    if extra:
        raw.update(extra)
    return {"raw_json": json.dumps(raw)}


def test_reads_the_ids_the_rule_carries():
    assert wazuh_techniques(alert({"id": ["T1078"], "tactic": ["Defense Evasion"]})) == ["T1078"]


def test_several_ids_keep_their_order():
    assert wazuh_techniques(alert({"id": ["T1110", "T1078"]})) == ["T1110", "T1078"]


def test_a_rule_without_a_mapping_returns_nothing():
    # About two thirds of this corpus, including every Suricata alert.
    assert wazuh_techniques(alert()) == []


def test_a_mitre_block_without_ids():
    assert wazuh_techniques(alert({"tactic": ["Discovery"]})) == []


def test_malformed_raw_json():
    assert wazuh_techniques({"raw_json": "not json"}) == []


def test_missing_raw_json():
    assert wazuh_techniques({}) == []


def test_non_list_ids_are_ignored():
    assert wazuh_techniques(alert({"id": "T1078"})) == []


def test_ids_are_returned_as_strings():
    assert wazuh_techniques(alert({"id": ["T1078"]})) == ["T1078"]
