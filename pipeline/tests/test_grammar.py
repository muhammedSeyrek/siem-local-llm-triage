"""Tests for the triage response schema.

The grammar makes most of these impossible at generation time. They are kept
because a run against a server started without the grammar would otherwise
produce results that look valid and are not.
"""

import json

import pytest

from soctriage.inference.grammar import (
    CLASSIFICATIONS,
    MAX_ANALYSIS_CHARS,
    MAX_TECHNIQUES,
    SEVERITIES,
    TRIAGE_GBNF,
    GrammarError,
    parse_response,
)


def response(**over):
    base = {
        "classification": "attack",
        "confidence": 0.82,
        "severity": "high",
        "techniques": ["T1110.001"],
        "analysis": "Repeated failed SSH authentication from a single source address.",
        "recommendation": "Block the source address and review the account.",
    }
    base.update(over)
    return json.dumps(base)


def test_parses_a_well_formed_response():
    r = parse_response(response())
    assert r.classification == "attack"
    assert r.confidence == pytest.approx(0.82)
    assert r.techniques == ("T1110.001",)


def test_round_trips_through_as_dict():
    assert parse_response(json.dumps(parse_response(response()).as_dict())) == \
           parse_response(response())


@pytest.mark.parametrize("value", CLASSIFICATIONS)
def test_every_classification_is_accepted(value):
    assert parse_response(response(classification=value)).classification == value


@pytest.mark.parametrize("value", SEVERITIES)
def test_every_severity_is_accepted(value):
    assert parse_response(response(severity=value)).severity == value


def test_ambiguous_is_a_first_class_answer():
    # Calibration and coverage-risk analysis depend on the model being able to
    # decline, so this must never be treated as a failure.
    assert parse_response(response(classification="ambiguous")).classification == "ambiguous"


@pytest.mark.parametrize("raw", ["", "not json", "[1,2]", '"a string"', "null", "42"])
def test_non_objects_are_rejected(raw):
    with pytest.raises(GrammarError):
        parse_response(raw)


def test_prose_around_the_json_is_rejected():
    with pytest.raises(GrammarError, match="not JSON"):
        parse_response("Here is my analysis:\n" + response())


def test_missing_field():
    obj = json.loads(response())
    del obj["severity"]
    with pytest.raises(GrammarError, match="missing field"):
        parse_response(json.dumps(obj))


def test_extra_field():
    obj = json.loads(response())
    obj["reasoning"] = "..."
    with pytest.raises(GrammarError, match="unexpected field"):
        parse_response(json.dumps(obj))


@pytest.mark.parametrize("value", ["Attack", "malicious", "", "true positive"])
def test_invalid_classification(value):
    with pytest.raises(GrammarError, match="classification"):
        parse_response(response(classification=value))


@pytest.mark.parametrize("value", [-0.1, 1.5, "0.8", True, None])
def test_invalid_confidence(value):
    with pytest.raises(GrammarError, match="confidence"):
        parse_response(response(confidence=value))


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0, 1, 0])
def test_confidence_bounds_are_inclusive(value):
    assert 0.0 <= parse_response(response(confidence=value)).confidence <= 1.0


@pytest.mark.parametrize(
    "value",
    [["T110"], ["t1110"], ["T1110.1"], ["T1110.0001"], ["1110"], [""], ["T1110 "], [123]],
)
def test_malformed_technique_ids(value):
    with pytest.raises(GrammarError, match="technique"):
        parse_response(response(techniques=value))


@pytest.mark.parametrize("value", [["T1110"], ["T1110.001"], [], ["T1059", "T1190"]])
def test_valid_technique_lists(value):
    assert list(parse_response(response(techniques=value)).techniques) == value


def test_too_many_techniques():
    with pytest.raises(GrammarError, match="at most"):
        parse_response(response(techniques=[f"T11{i:02d}" for i in range(MAX_TECHNIQUES + 1)]))


def test_duplicate_techniques_are_rejected():
    with pytest.raises(GrammarError, match="duplicate"):
        parse_response(response(techniques=["T1110", "T1110"]))


def test_techniques_must_be_a_list():
    with pytest.raises(GrammarError, match="techniques"):
        parse_response(response(techniques="T1110"))


@pytest.mark.parametrize("field", ["analysis", "recommendation"])
def test_empty_prose_is_rejected(field):
    with pytest.raises(GrammarError, match=field):
        parse_response(response(**{field: "   "}))


def test_overlong_analysis_is_rejected():
    with pytest.raises(GrammarError, match="analysis"):
        parse_response(response(analysis="x" * (MAX_ANALYSIS_CHARS + 1)))


def test_grammar_declares_every_enum_value():
    for value in CLASSIFICATIONS + SEVERITIES:
        assert f'"\\"{value}\\""' in TRIAGE_GBNF


def test_grammar_has_a_root_and_the_six_fields():
    assert TRIAGE_GBNF.lstrip().startswith("root ::=")
    for field in ("classification", "confidence", "severity",
                  "techniques", "analysis", "recommendation"):
        assert f'\\"{field}\\"' in TRIAGE_GBNF
