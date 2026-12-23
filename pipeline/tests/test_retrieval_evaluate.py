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
