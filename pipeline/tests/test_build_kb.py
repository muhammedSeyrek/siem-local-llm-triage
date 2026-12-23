"""Tests for the ATT&CK knowledge base builder."""

import json

import pytest

from soctriage.attack_kb.build_kb import (
    DEFAULT_VERSION,
    bundle_url,
    clean_description,
    extract_techniques,
    load_catalog,
    unknown_techniques,
)


def pattern(tid, name="Brute Force", sub=False, revoked=False, deprecated=False,
            tactics=("credential-access",), description="Adversaries may guess passwords."):
    obj = {
        "type": "attack-pattern",
        "name": name,
        "description": description,
        "external_references": [
            {"source_name": "mitre-attack", "external_id": tid,
             "url": f"https://attack.mitre.org/techniques/{tid.replace('.', '/')}"},
            {"source_name": "Some Blog", "url": "https://example.com"},
        ],
        "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": t}
                              for t in tactics]
        + [{"kill_chain_name": "other-framework", "phase_name": "ignored"}],
        "x_mitre_platforms": ["Linux", "Windows"],
        "x_mitre_is_subtechnique": sub,
    }
    if revoked:
        obj["revoked"] = True
    if deprecated:
        obj["x_mitre_deprecated"] = True
    return obj


def bundle(*objects):
    return {"type": "bundle", "objects": list(objects)}


def test_extracts_the_basic_fields():
    t = extract_techniques(bundle(pattern("T1110")))[0]
    assert t.technique_id == "T1110"
    assert t.name == "Brute Force"
    assert t.tactics == ("credential-access",)
    assert t.platforms == ("Linux", "Windows")
    assert t.url.endswith("/T1110")
    assert t.is_subtechnique is False
    assert t.parent_id is None


def test_subtechnique_carries_its_parent():
    t = extract_techniques(bundle(pattern("T1110.001", sub=True)))[0]
    assert t.is_subtechnique is True
    assert t.parent_id == "T1110"


@pytest.mark.parametrize("flag", [{"revoked": True}, {"deprecated": True}])
def test_revoked_and_deprecated_are_dropped(flag):
    # A revoked id is exactly what a model hallucinates, so it must not be
    # retrievable as if it were current.
    assert extract_techniques(bundle(pattern("T1142", **flag))) == []


def test_non_attack_patterns_are_ignored():
    objs = bundle(pattern("T1110"), {"type": "malware", "name": "x"},
                  {"type": "relationship"})
    assert [t.technique_id for t in extract_techniques(objs)] == ["T1110"]


def test_patterns_without_an_attack_id_are_ignored():
    obj = pattern("T1110")
    obj["external_references"] = [{"source_name": "Some Blog", "url": "https://example.com"}]
    assert extract_techniques(bundle(obj)) == []


def test_only_mitre_kill_chain_phases_are_kept():
    assert extract_techniques(bundle(pattern("T1110")))[0].tactics == ("credential-access",)


def test_output_is_sorted_so_the_file_is_stable():
    objs = bundle(pattern("T1059.003", sub=True), pattern("T1110"),
                  pattern("T1059"), pattern("T1110.001", sub=True))
    ids = [t.technique_id for t in extract_techniques(objs)]
    assert ids == ["T1059", "T1059.003", "T1110", "T1110.001"]


def test_embedding_text_repeats_name_and_tactics():
    t = extract_techniques(bundle(pattern("T1110")))[0]
    assert t.text.startswith("Brute Force. Tactics: credential access.")
    assert "guess passwords" in t.text


def test_description_is_truncated():
    long = "x" * 5000
    t = extract_techniques(bundle(pattern("T1110", description=long)), max_description=100)[0]
    assert len(t.description) == 100


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Adversaries may brute force.(Citation: TrendMicro 2020)", "Adversaries may brute force."),
        ("See [the docs](https://example.com) for more", "See the docs for more"),
        ("Run <code>net user</code> to list", "Run net user to list"),
        ("line one\n\n  line two", "line one line two"),
        ("", ""),
        (None, ""),
    ],
)
def test_description_cleaning(raw, expected):
    assert clean_description(raw) == expected


def test_catalog_round_trips(tmp_path):
    techniques = extract_techniques(bundle(pattern("T1110"), pattern("T1110.001", sub=True)))
    path = tmp_path / "techniques.jsonl"
    path.write_text("\n".join(t.to_json() for t in techniques) + "\n", encoding="utf-8")
    catalog = load_catalog(path)
    assert set(catalog) == {"T1110", "T1110.001"}
    assert catalog["T1110.001"].parent_id == "T1110"
    assert catalog["T1110"].tactics == ("credential-access",)


def test_catalog_rejects_a_malformed_line(tmp_path):
    path = tmp_path / "techniques.jsonl"
    path.write_text('{"technique_id": "T1110"}\nnot json\n', encoding="utf-8")
    with pytest.raises((ValueError, KeyError)):
        load_catalog(path)


def test_unknown_techniques_catches_the_hallucinated_id():
    catalog = {t.technique_id: t for t in extract_techniques(bundle(pattern("T1110")))}
    # T1142 is the id llama 3.1 8B produced for a brute-force alert in the probe.
    assert unknown_techniques(["T1142"], catalog) == ("T1142",)
    assert unknown_techniques(["T1110"], catalog) == ()
    assert unknown_techniques(["T1110", "T1142"], catalog) == ("T1142",)
    assert unknown_techniques([], catalog) == ()


def test_bundle_url_is_pinned_to_a_version():
    assert DEFAULT_VERSION in bundle_url()
    assert "master" in bundle_url()
    assert bundle_url("16.1").endswith("enterprise-attack-16.1.json")
