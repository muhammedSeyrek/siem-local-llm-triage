"""Tests for window-based label alignment.

The windows below are the real russellmitchell rows from labels.csv.
"""

import json

import pytest

from soctriage.corpus.align import (
    LABEL_AMBIGUOUS,
    LABEL_BENIGN,
    LABEL_SOURCE_WINDOW,
    AttackWindow,
    WindowIndex,
    align_alert,
    load_windows,
)

CSV = """scenario,attack,start,end
russellmitchell,network_scans,1642993260.0,1642996606.0
russellmitchell,service_scans,1642996606.0,1642996645.0
russellmitchell,dirb,1642996645.0,1642996668.0
fox,network_scans,1642507140.0,1642508220.0
"""


def _alert(ts, scenario="russellmitchell", name="ClamAV database update"):
    return {"alert_id": "x", "scenario": scenario, "timestamp": ts, "alert_name": name,
            "label": None, "label_source": None, "attack_phase": None}


def _iso(epoch):
    import datetime as dt
    return dt.datetime.fromtimestamp(epoch, dt.timezone.utc).isoformat()


@pytest.fixture
def index(tmp_path):
    p = tmp_path / "labels.csv"
    p.write_text(CSV, encoding="utf-8")
    return load_windows(p)


def test_loads_all_rows(index):
    assert index.scenarios == {"russellmitchell", "fox"}
    assert len(index.windows_for("russellmitchell")) == 3


def test_outside_every_window_is_benign(index):
    out = align_alert(_alert(_iso(1642900000.0)), index)
    assert out["label"] == LABEL_BENIGN
    assert out["attack_phase"] is None
    assert out["label_source"] == LABEL_SOURCE_WINDOW


def test_inside_a_window_is_ambiguous_not_attack(index):
    out = align_alert(_alert(_iso(1642993300.0)), index)
    assert out["label"] == LABEL_AMBIGUOUS
    assert out["attack_phase"] == "network_scans"


def test_windows_are_half_open(index):
    # Start is included.
    out = align_alert(_alert(_iso(1642993260.0)), index)
    assert out["label"] == LABEL_AMBIGUOUS
    assert out["attack_phase"] == "network_scans"

    # A shared boundary belongs to the window that starts there, not the one
    # that ends there: service_scans ends exactly where dirb begins.
    out = align_alert(_alert(_iso(1642996645.0)), index)
    assert out["attack_phase"] == "dirb"

    # The end of the last window is outside it.
    out = align_alert(_alert(_iso(1642996668.0)), index)
    assert out["label"] == LABEL_BENIGN


def test_phase_is_resolved_correctly_across_adjacent_windows(index):
    out = align_alert(_alert(_iso(1642996650.0)), index)
    assert out["attack_phase"] == "dirb"


def test_windows_are_scoped_per_scenario(index):
    # An epoch inside a russellmitchell window, but on a fox alert.
    out = align_alert(_alert(_iso(1642993300.0), scenario="fox"), index)
    assert out["label"] == LABEL_BENIGN


def test_unknown_scenario_is_benign_not_crash(index):
    out = align_alert(_alert(_iso(1642993300.0), scenario="nosuch"), index)
    assert out["label"] == LABEL_BENIGN


@pytest.mark.parametrize("ts", [None, "", "not a timestamp"])
def test_unusable_timestamp_is_left_unlabelled(index, ts):
    out = align_alert(_alert(ts), index)
    assert out["label"] is None
    assert out["label_source"] is None


def test_input_is_not_mutated(index):
    a = _alert(_iso(1642993300.0))
    before = json.dumps(a, sort_keys=True)
    align_alert(a, index)
    assert json.dumps(a, sort_keys=True) == before


def test_no_attack_label_is_ever_assigned_by_this_stage(index):
    epochs = [1642900000.0, 1642993260.0, 1642993300.0, 1642996650.0, 1643100000.0]
    labels = {align_alert(_alert(_iso(e)), index)["label"] for e in epochs}
    assert "attack" not in labels


def test_binary_search_matches_linear_scan():
    import random

    rng = random.Random(0)
    windows = []
    t = 1_000_000.0
    for i in range(200):
        start = t + rng.uniform(1, 50)
        end = start + rng.uniform(1, 40)
        windows.append(AttackWindow("s", f"a{i}", start, end))
        t = end
    index = WindowIndex(windows)
    for _ in range(2000):
        probe = rng.uniform(1_000_000.0, t + 50)
        expected = next((w for w in windows if w.contains(probe)), None)
        assert index.find("s", probe) == expected


@pytest.mark.parametrize(
    ("csv_text", "match"),
    [
        ("scenario,attack,start\na,b,1\n", "missing column"),
        ("scenario,attack,start,end\na,b,x,2\n", "must be numeric"),
        ("scenario,attack,start,end\na,b,5,1\n", "end precedes start"),
        ("scenario,attack,start,end\n,b,1,2\n", "must be non-empty"),
        ("scenario,attack,start,end\n", "no rows"),
    ],
)
def test_malformed_label_files_are_rejected(tmp_path, csv_text, match):
    p = tmp_path / "labels.csv"
    p.write_text(csv_text, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_windows(p)
