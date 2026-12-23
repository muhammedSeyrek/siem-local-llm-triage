"""Tests for building a retrieval query from an alert."""

import json

import pytest

from soctriage.retrieval.query import (
    BGE_QUERY_PREFIX,
    QUERY_PREFIXES,
    alert_to_query,
    scrub,
    with_prefix,
)


def alert(name="Web server 400 error code.", description=None, raw=None, location=None):
    return {
        "alert_name": name,
        "rule_description": description if description is not None else name,
        "raw_json": json.dumps(raw or {}),
        "location": location,
    }


@pytest.mark.parametrize(
    ("raw", "gone"),
    [
        ("connection from 172.19.131.174 refused", "172.19.131.174"),
        ("peer fe80::1ff:fe23:4567:890a closed", "fe80::1ff:fe23:4567:890a"),
        ("Jan 21 00:02:27 mail freshclam update", "Jan 21 00:02:27"),
        ('GET / HTTP/1.1 [24/Jan/2022:03:57:01 +0000]', "24/Jan/2022"),
        ("started at 2022-01-21T00:02:27.000000Z ok", "2022-01-21T00:02:27"),
        ("session a3f9c2d84b1e7f60aa11 opened", "a3f9c2d84b1e7f60aa11"),
        ("freshclam[31104]: update", "[31104]"),
    ],
)
def test_volatile_identifiers_are_removed(raw, gone):
    assert gone not in scrub(raw)


def test_scrub_keeps_the_words():
    assert "freshclam update" in scrub("Jan 21 00:02:27 mail freshclam[31104] update")


def test_scrub_collapses_whitespace():
    assert scrub("a    b\n\nc") == "a b c"


def test_description_leads_the_query():
    q = alert_to_query(alert(name="Web server 400 error code."))
    assert q.startswith("Web server 400 error code")


def test_a_repeated_description_is_not_doubled():
    # Suricata records wrap the signature in a rule description that repeats it.
    q = alert_to_query(alert(name="SURICATA TLS invalid record/traffic",
                             description="SURICATA TLS invalid record/traffic"))
    assert q.lower().count("suricata tls invalid record") == 1


def test_a_distinct_description_is_kept():
    q = alert_to_query(alert(name="ET SCAN Nmap Scripting Engine",
                             description="Suricata: Alert - scan detected"))
    assert "ET SCAN Nmap Scripting Engine" in q
    assert "scan detected" in q


def test_suricata_category_is_included():
    q = alert_to_query(alert(raw={"data": {"alert": {"category": "Attempted Recon"}}}))
    assert "Attempted Recon" in q


def test_uninformative_category_is_dropped():
    q = alert_to_query(alert(raw={"data": {"alert": {"category": "Not Suspicious Traffic"}}}))
    assert "Not Suspicious Traffic" not in q


def test_http_evidence_is_summarised():
    q = alert_to_query(alert(raw={"data": {"http": {
        "http_method": "GET", "url": "/wp-login.php", "status": "401"}}}))
    assert "GET" in q and "/wp-login.php" in q


def test_full_log_is_scrubbed_before_it_is_added():
    q = alert_to_query(alert(raw={"full_log":
        '172.19.131.174 - - [24/Jan/2022:03:57:01 +0000] "GET /nmaplowercheck HTTP/1.1" 404'}))
    assert "/nmaplowercheck" in q
    assert "172.19.131.174" not in q
    assert "24/Jan/2022" not in q


def test_location_is_used_only_without_http_evidence():
    with_http = alert_to_query(alert(
        raw={"data": {"http": {"http_method": "GET", "url": "/a"}}},
        location="/var/log/apache2/access.log"))
    assert "source /var/log" not in with_http

    without = alert_to_query(alert(location="/var/log/auth.log"))
    assert "source /var/log/auth.log" in without


def test_query_is_bounded():
    q = alert_to_query(alert(raw={"full_log": "word " * 500}), max_chars=120)
    assert len(q) <= 120


def test_empty_alert_gives_an_empty_query():
    assert alert_to_query({"alert_name": "", "rule_description": "",
                           "raw_json": "{}"}) == ""


def test_malformed_raw_json_does_not_raise():
    assert alert_to_query({"alert_name": "X", "raw_json": "not json"}) == "X"


def test_bge_models_carry_the_documented_instruction():
    assert QUERY_PREFIXES["BAAI/bge-small-en-v1.5"] == BGE_QUERY_PREFIX
    assert with_prefix("an alert", "BAAI/bge-small-en-v1.5").startswith(BGE_QUERY_PREFIX)


def test_models_without_an_instruction_are_left_alone():
    assert with_prefix("an alert", "BAAI/bge-m3") == "an alert"
    assert with_prefix("an alert", "some/unknown-model") == "an alert"


def test_e5_uses_its_own_convention():
    assert with_prefix("an alert", "intfloat/e5-large-v2") == "query: an alert"
