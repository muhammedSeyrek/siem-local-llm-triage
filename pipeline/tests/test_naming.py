"""The configuration-name template is frozen (STRUCTURE.md section 3).

These tests exist so that a change to the template fails loudly rather than
silently invalidating every result path already produced.
"""

import pytest

from soctriage.naming import ConfigName, is_valid_config_name, parse_config_name, seed_file

CANONICAL = [
    ("llama8b_q4_singlepass_k3", ConfigName("llama", "8b", "q4", "singlepass", 3)),
    ("qwen14b_q4_pcj_k3", ConfigName("qwen", "14b", "q4", "pcj", 3)),
    ("llama3b_fp16_singlepass_k1", ConfigName("llama", "3b", "fp16", "singlepass", 1)),
    ("mixtral8x7b_q4_selfcons_k5", ConfigName("mixtral", "8x7b", "q4", "selfcons", 5)),
    ("qwen32b_q8_pcj_k0", ConfigName("qwen", "32b", "q8", "pcj", 0)),
]


@pytest.mark.parametrize(("name", "expected"), CANONICAL)
def test_parses_to_expected_fields(name, expected):
    assert parse_config_name(name) == expected


@pytest.mark.parametrize(("name", "_expected"), CANONICAL)
def test_round_trips(name, _expected):
    assert str(parse_config_name(name)) == name


@pytest.mark.parametrize(
    "name",
    [
        "Llama8B_q4_singlepass_k3",   # upper case
        "llama8b_q4_single_pass_k3",  # `_` inside a field
        "llama8b_q4_singlepass",      # no k
        "llama8b_q4_singlepass_k03",  # non-canonical k
        "llama8b_q4_singlepass_k",    # k with no value
        "llama_q4_singlepass_k3",     # no size
        "8b_q4_singlepass_k3",        # no model family
        "llama8b_q4_singlepass_k3 ",  # trailing space
        "",
    ],
)
def test_rejects_non_conforming(name):
    assert not is_valid_config_name(name)
    with pytest.raises(ValueError):
        parse_config_name(name)


def test_result_path_is_the_frozen_mapping():
    assert seed_file("llama8b_q4_singlepass_k3", 0).as_posix() == (
        "results/llama8b_q4_singlepass_k3/seed_0.jsonl"
    )


def test_seeds_are_zero_indexed():
    assert seed_file("qwen14b_q4_pcj_k3", 2).name == "seed_2.jsonl"
    with pytest.raises(ValueError):
        seed_file("qwen14b_q4_pcj_k3", -1)


def test_result_path_validates_the_name():
    with pytest.raises(ValueError):
        seed_file("not a config name", 0)
