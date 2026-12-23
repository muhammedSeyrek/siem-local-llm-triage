"""Tests for mapping alerts onto their relevant technique set."""

import pathlib

import pytest
import yaml

from soctriage.retrieval.evaluate import load_mapping, relevant_for

MAPPING = {
    "phases": {
        "dirb": {"techniques": ["T1595.003", "T1083"], "rationale": "x"},
        "cracking": {"techniques": ["T1110"], "rationale": "x"},
    },
    "not_scored": ["attacker", "foothold"],
}


@pytest.fixture
def mapping(tmp_path):
    p = tmp_path / "m.yaml"
    p.write_text(yaml.safe_dump(MAPPING), encoding="utf-8")
    return load_mapping(p)


def test_loads_phases_and_the_unscored_list(mapping):
    phases, not_scored = mapping
    assert phases["dirb"] == {"T1595.003", "T1083"}
    assert "foothold" in not_scored


def test_event_level_steps_drive_the_relevant_set(mapping):
    phases, not_scored = mapping
    alert = {"gt_technique": ["dirb"], "attack_phase": "cracking"}
    # The event label wins over the window phase.
    assert relevant_for(alert, phases, not_scored) == {"T1595.003", "T1083"}


def test_several_steps_union_their_sets(mapping):
    phases, not_scored = mapping
    alert = {"gt_technique": ["dirb", "cracking"]}
    assert relevant_for(alert, phases, not_scored) == {"T1595.003", "T1083", "T1110"}


def test_unscored_steps_are_ignored(mapping):
    phases, not_scored = mapping
    alert = {"gt_technique": ["attacker", "foothold"]}
    assert relevant_for(alert, phases, not_scored) == set()


def test_unscored_steps_do_not_block_a_scorable_one(mapping):
    phases, not_scored = mapping
    alert = {"gt_technique": ["attacker", "dirb"]}
    assert relevant_for(alert, phases, not_scored) == {"T1595.003", "T1083"}


def test_falls_back_to_the_window_phase(mapping):
    phases, not_scored = mapping
    alert = {"gt_technique": [], "attack_phase": "cracking"}
    assert relevant_for(alert, phases, not_scored) == {"T1110"}


def test_a_string_step_is_accepted(mapping):
    phases, not_scored = mapping
    assert relevant_for({"gt_technique": "dirb"}, phases, not_scored) == {"T1595.003", "T1083"}


def test_an_unknown_step_maps_to_nothing(mapping):
    phases, not_scored = mapping
    assert relevant_for({"gt_technique": ["something_else"]}, phases, not_scored) == set()


def test_no_labels_at_all(mapping):
    phases, not_scored = mapping
    assert relevant_for({}, phases, not_scored) == set()


def test_the_real_mapping_file_parses_and_covers_every_phase():
    # Resolved from this file, not the working directory.
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    phases, not_scored = load_mapping(
        repo_root / "corpus" / "annotation" / "attack_phase_techniques.yaml")
    expected = {"network_scans", "service_scans", "dirb", "wpscan", "webshell",
                "cracking", "reverse_shell", "privilege_escalation", "service_stop",
                "dnsteal"}
    assert set(phases) == expected
    assert all(phases.values()), "every phase needs at least one technique"
    assert "foothold" in not_scored


def _corpus(tmp_path, rows):
    import json
    p = tmp_path / "c.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


def _attack(i, step):
    import json
    return {
        "alert_id": f"id{i}", "label": "attack", "label_source": "event",
        "gt_technique": [step], "alert_name": f"alert about {step}",
        "rule_description": f"alert about {step}",
        "raw_json": json.dumps({"full_log": f"line {i} for {step}"}),
    }


def test_limited_sampling_spreads_across_attack_steps(tmp_path):
    """The corpus is timestamp ordered, so the first n alerts are one phase."""
    from soctriage.retrieval.evaluate import _scorable

    rows = [_attack(i, "dirb") for i in range(500)]
    rows += [_attack(1000 + i, "cracking") for i in range(10)]
    rows += [_attack(2000 + i, "dnsteal") for i in range(10)]
    mapping = tmp_path / "m.yaml"
    mapping.write_text(yaml.safe_dump({
        "phases": {s: {"techniques": ["T1110"], "rationale": "x"}
                   for s in ("dirb", "cracking", "dnsteal")},
        "not_scored": [],
    }), encoding="utf-8")
    phases, not_scored = load_mapping(mapping)

    _, _, _, steps = _scorable(_corpus(tmp_path, rows), phases, not_scored, limit=30)
    counts = {s: steps.count(s) for s in set(steps)}
    assert set(counts) == {"dirb", "cracking", "dnsteal"}
    assert counts["cracking"] == 10 and counts["dnsteal"] == 10


def test_sampling_is_deterministic(tmp_path):
    from soctriage.retrieval.evaluate import _scorable

    rows = [_attack(i, "dirb") for i in range(200)]
    mapping = tmp_path / "m.yaml"
    mapping.write_text(yaml.safe_dump({
        "phases": {"dirb": {"techniques": ["T1595.003"], "rationale": "x"}},
        "not_scored": [],
    }), encoding="utf-8")
    phases, not_scored = load_mapping(mapping)
    path = _corpus(tmp_path, rows)
    a, _, _, _ = _scorable(path, phases, not_scored, limit=20)
    b, _, _, _ = _scorable(path, phases, not_scored, limit=20)
    assert [x["alert_id"] for x in a] == [x["alert_id"] for x in b]


def test_sampling_is_not_merely_corpus_order(tmp_path):
    from soctriage.retrieval.evaluate import _scorable

    rows = [_attack(i, "dirb") for i in range(200)]
    mapping = tmp_path / "m.yaml"
    mapping.write_text(yaml.safe_dump({
        "phases": {"dirb": {"techniques": ["T1595.003"], "rationale": "x"}},
        "not_scored": [],
    }), encoding="utf-8")
    phases, not_scored = load_mapping(mapping)
    picked, _, _, _ = _scorable(_corpus(tmp_path, rows), phases, not_scored, limit=20)
    assert [x["alert_id"] for x in picked] != [r["alert_id"] for r in rows[:20]]


def test_without_a_limit_everything_scorable_is_returned(tmp_path):
    from soctriage.retrieval.evaluate import _scorable

    rows = [_attack(i, "dirb") for i in range(7)]
    rows.append({"alert_id": "x", "label": "benign", "label_source": "event"})
    mapping = tmp_path / "m.yaml"
    mapping.write_text(yaml.safe_dump({
        "phases": {"dirb": {"techniques": ["T1595.003"], "rationale": "x"}},
        "not_scored": [],
    }), encoding="utf-8")
    phases, not_scored = load_mapping(mapping)
    alerts, _, _, _ = _scorable(_corpus(tmp_path, rows), phases, not_scored, limit=0)
    assert len(alerts) == 7
