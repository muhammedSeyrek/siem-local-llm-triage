"""The manifest schema is frozen (STRUCTURE.md section 4) and cannot be back-filled."""

import json

import pytest

from soctriage.manifest import (
    MANIFEST_NAME,
    RunRecord,
    append_run,
    file_sha256,
    new_run_id,
    now_iso,
    read_runs,
    run_exists,
)

SCHEMA_ORDER = [
    "run_id", "config_name", "config_sha256", "corpus_file", "corpus_sha256",
    "attack_kb_version", "attack_kb_sha256", "model_name", "model_quant",
    "model_digest", "seed", "n_alerts", "started_at", "finished_at",
    "git_commit", "host", "llama_cpp_version", "latency_p50_ms",
    "latency_p95_ms", "peak_vram_mb", "energy_wh",
]


def make(**over):
    base = dict(
        run_id=new_run_id(),
        config_name="llama8b_q4_singlepass_k3",
        config_sha256="a" * 64,
        corpus_file="corpus/splits/core_2000.jsonl",
        corpus_sha256="b" * 64,
        attack_kb_version="v16.1",
        attack_kb_sha256="c" * 64,
        model_name="llama-3.1-8b-instruct",
        model_quant="Q4_K_M",
        model_digest="sha256:d" + "0" * 63,
        seed=0,
        n_alerts=2000,
        started_at="2026-12-03T22:14:07+03:00",
        finished_at="2026-12-04T00:41:52+03:00",
        git_commit="e" * 40,
        host="env.md#workstation-1",
        llama_cpp_version="b4321",
        latency_p50_ms=6410,
        latency_p95_ms=9820,
        peak_vram_mb=7340,
        energy_wh=112.4,
    )
    base.update(over)
    return RunRecord(**base)


def test_field_order_matches_the_frozen_schema():
    assert list(json.loads(make().to_json())) == SCHEMA_ORDER


def test_append_then_read_round_trips(tmp_path):
    rec = make()
    path = append_run(rec, tmp_path)
    assert path.name == MANIFEST_NAME
    assert list(read_runs(tmp_path)) == [rec]


def test_append_is_one_line_per_run(tmp_path):
    for seed in range(3):
        append_run(make(seed=seed), tmp_path)
    text = (tmp_path / MANIFEST_NAME).read_text(encoding="utf-8")
    assert text.count("\n") == 3
    assert len(list(read_runs(tmp_path))) == 3


def test_duplicate_run_id_is_refused(tmp_path):
    rec = make()
    append_run(rec, tmp_path)
    with pytest.raises(ValueError, match="already recorded"):
        append_run(rec, tmp_path)
    assert len(list(read_runs(tmp_path))) == 1


def test_run_exists(tmp_path):
    rec = make()
    assert not run_exists(rec.run_id, tmp_path)
    append_run(rec, tmp_path)
    assert run_exists(rec.run_id, tmp_path)


def test_reading_a_missing_manifest_yields_nothing(tmp_path):
    assert list(read_runs(tmp_path)) == []


def test_malformed_line_names_its_line_number(tmp_path):
    append_run(make(), tmp_path)
    with open(tmp_path / MANIFEST_NAME, "a", encoding="utf-8") as fh:
        fh.write("{not json}\n")
    with pytest.raises(ValueError, match=r":2:"):
        list(read_runs(tmp_path))


def test_unknown_field_is_refused(tmp_path):
    raw = json.loads(make().to_json())
    raw["extra_field"] = 1
    with pytest.raises(ValueError, match="unknown manifest field"):
        RunRecord.from_dict(raw)


def test_missing_field_is_refused():
    raw = json.loads(make().to_json())
    del raw["model_digest"]
    with pytest.raises(ValueError, match="missing manifest field"):
        RunRecord.from_dict(raw)


def test_energy_wh_may_be_null():
    rec = make(energy_wh=None)
    assert json.loads(rec.to_json())["energy_wh"] is None
    assert RunRecord.from_dict(json.loads(rec.to_json())) == rec


@pytest.mark.parametrize(
    "over",
    [
        {"config_name": "Llama8B_q4_singlepass_k3"},
        {"corpus_sha256": ""},
        {"seed": -1},
        {"n_alerts": 0},
        {"latency_p95_ms": 10, "latency_p50_ms": 20},
        {"energy_wh": -1.0},
        {"started_at": "2026-12-03 22:14:07"},
        {"finished_at": "2026-12-02T00:00:00+03:00"},
    ],
)
def test_invalid_records_are_refused(over):
    with pytest.raises(ValueError):
        make(**over)


def test_file_sha256_streams(tmp_path):
    import hashlib

    p = tmp_path / "x.jsonl"
    payload = b'{"a":1}\n' * 10_000
    p.write_bytes(payload)
    assert file_sha256(p) == hashlib.sha256(payload).hexdigest()


def test_now_iso_carries_an_offset():
    import datetime as dt

    assert dt.datetime.fromisoformat(now_iso()).utcoffset() is not None
