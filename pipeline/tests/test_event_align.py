"""Tests for event-level alignment against AIT-LDSv2 annotations."""

import json

import pytest

from soctriage.corpus.event_align import build_index

LOG = [
    "10.143.2.91 - - [23/Jan/2022:06:36:13 +0000] \"GET / HTTP/1.1\" 200 6203",
    "172.19.131.174 - - [24/Jan/2022:03:57:01 +0000] \"GET /nmaplowercheck HTTP/1.1\" 404 360",
    "10.143.2.91 - - [23/Jan/2022:06:36:14 +0000] \"GET /style.css HTTP/1.1\" 200 10846",
    "172.19.131.174 - - [24/Jan/2022:03:57:01 +0000] \"GET /nmaplowercheck HTTP/1.1\" 404 360",
]


def _scenario(tmp_path, log_lines, annotations, rel="host/logs/apache2/access.log"):
    root = tmp_path / "russellmitchell"
    log = root / "gather" / rel
    lab = root / "labels" / rel
    log.parent.mkdir(parents=True)
    lab.parent.mkdir(parents=True)
    log.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    lab.write_text(
        "\n".join(json.dumps({"line": n, "labels": ls}) for n, ls in annotations) + "\n",
        encoding="utf-8",
    )
    return root


def test_annotated_line_is_attack(tmp_path):
    # Both copies of the nmap probe are annotated, so the content is unambiguous.
    root = _scenario(tmp_path, LOG, [(2, ["service_scan", "foothold"]),
                                     (4, ["service_scan", "foothold"])])
    index = build_index(root)
    outcome, steps = index.lookup(LOG[1])
    assert outcome == "attack"
    assert steps == frozenset({"service_scan", "foothold"})


def test_unannotated_line_is_benign(tmp_path):
    root = _scenario(tmp_path, LOG, [(2, ["service_scan"]), (4, ["service_scan"])])
    assert build_index(root).lookup(LOG[0])[0] == "benign"


def test_line_absent_from_every_labelled_file_is_benign(tmp_path):
    root = _scenario(tmp_path, LOG, [(2, ["service_scan"]), (4, ["service_scan"])])
    assert build_index(root).lookup("a line that was never logged")[0] == "benign"


def test_duplicate_content_annotated_only_once_is_a_conflict(tmp_path):
    # The same request appears twice but only one copy is annotated: the content
    # alone cannot decide, and the procedure must say so instead of guessing.
    root = _scenario(tmp_path, LOG, [(2, ["service_scan"])])
    index = build_index(root)
    outcome, steps = index.lookup(LOG[1])
    assert outcome == "conflict"
    assert steps == frozenset({"service_scan"})


def test_attack_steps_are_unioned_across_matching_lines(tmp_path):
    root = _scenario(tmp_path, LOG, [(2, ["service_scan"]), (4, ["foothold"])])
    assert build_index(root).lookup(LOG[1])[1] == frozenset({"service_scan", "foothold"})


def test_counters(tmp_path):
    root = _scenario(tmp_path, LOG, [(2, ["service_scan"]), (4, ["foothold"])])
    index = build_index(root)
    assert index.files_indexed == 1
    assert index.lines_indexed == 4
    assert index.annotations_read == 2
    assert index.annotations_unmatched == 0


def test_annotation_past_end_of_file_is_counted_not_ignored(tmp_path):
    root = _scenario(tmp_path, LOG, [(2, ["service_scan"]), (99, ["ghost"])])
    assert build_index(root).annotations_unmatched == 1


def test_label_file_without_a_gathered_log_is_skipped_with_a_warning(tmp_path, capsys):
    root = _scenario(tmp_path, LOG, [(2, ["service_scan"])])
    orphan = root / "labels" / "host" / "logs" / "orphan.log"
    orphan.write_text(json.dumps({"line": 1, "labels": ["x"]}) + "\n", encoding="utf-8")
    index = build_index(root)
    assert index.files_indexed == 1
    assert "no gathered log" in capsys.readouterr().err


def test_malformed_annotation_lines_are_skipped(tmp_path):
    root = tmp_path / "s"
    (root / "gather" / "h").mkdir(parents=True)
    (root / "labels" / "h").mkdir(parents=True)
    (root / "gather" / "h" / "a.log").write_text("one\ntwo\n", encoding="utf-8")
    (root / "labels" / "h" / "a.log").write_text(
        "not json\n" + json.dumps({"no_line_key": 1}) + "\n"
        + json.dumps({"line": 1, "labels": ["ok"]}) + "\n",
        encoding="utf-8",
    )
    index = build_index(root)
    assert index.lookup("one") == ("attack", frozenset({"ok"}))
    assert index.lookup("two")[0] == "benign"


@pytest.mark.parametrize("missing", ["labels", "gather"])
def test_missing_directory_raises(tmp_path, missing):
    root = tmp_path / "s"
    (root / ("gather" if missing == "labels" else "labels")).mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match=missing):
        build_index(root)
