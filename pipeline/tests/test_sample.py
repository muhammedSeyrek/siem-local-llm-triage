"""Tests for stratified split selection."""

from collections import Counter

import pytest

from soctriage.corpus.sample import level_band, select, stratum_of


def alert(i, scenario="fox", source="wazuh", level=3, label="benign", name="A"):
    return {"alert_id": f"id{i}", "scenario": scenario, "source": source,
            "rule_level": level, "label": label, "alert_name": name}


@pytest.mark.parametrize(
    ("level", "band"),
    [(None, "none"), ("3", "none"), (True, "none"), (0, "low"), (3, "low"),
     (4, "mid"), (7, "mid"), (8, "high"), (11, "high"), (12, "critical"), (15, "critical")],
)
def test_level_bands(level, band):
    assert level_band(level) == band


def test_stratum_is_the_four_documented_dimensions():
    assert stratum_of(alert(1, "shaw", "suricata", 9, "ambiguous")) == (
        "shaw", "suricata", "high", "ambiguous")


def test_selection_is_deterministic_for_a_seed():
    pool = [alert(i, name=f"N{i % 40}") for i in range(2000)]
    a, _ = select(pool, 200, seed="k")
    b, _ = select(pool, 200, seed="k")
    assert [x["alert_id"] for x in a] == [x["alert_id"] for x in b]


def test_a_different_seed_draws_a_different_split():
    pool = [alert(i, name=f"N{i % 40}") for i in range(2000)]
    a, _ = select(pool, 200, seed="k1")
    b, _ = select(pool, 200, seed="k2")
    assert {x["alert_id"] for x in a} != {x["alert_id"] for x in b}


def test_selection_is_not_merely_corpus_order():
    pool = [alert(i, name=f"N{i % 40}") for i in range(2000)]
    chosen, _ = select(pool, 200, seed="k")
    assert [x["alert_id"] for x in chosen] != [x["alert_id"] for x in pool[:200]]


def test_exact_size_is_returned():
    pool = [alert(i, name=f"N{i % 50}") for i in range(5000)]
    chosen, report = select(pool, 777, seed="k")
    assert len(chosen) == 777 == report.selected
    assert report.short_by == 0


def test_name_ceiling_is_enforced():
    # 90 percent of the pool is one alert name, as in the real corpus.
    pool = [alert(i, name="Web server 400 error code.") for i in range(9000)]
    pool += [alert(9000 + i, name=f"other{i}") for i in range(1000)]
    chosen, report = select(pool, 1000, seed="k", max_name_share=0.10)
    counts = {}
    for a in chosen:
        counts[a["alert_name"]] = counts.get(a["alert_name"], 0) + 1
    assert counts["Web server 400 error code."] <= report.name_ceiling == 100


def test_ceiling_reports_what_it_blocked():
    pool = [alert(i, name="dominant") for i in range(900)]
    pool += [alert(900 + i, name=f"o{i}") for i in range(100)]
    _, report = select(pool, 200, seed="k", max_name_share=0.10)
    assert "dominant" in report.capped_names


def test_split_is_short_only_when_the_ceiling_forces_it():
    # Everything shares one name, so at a 10 percent ceiling only 10 can be drawn.
    pool = [alert(i, name="only") for i in range(1000)]
    chosen, report = select(pool, 100, seed="k", max_name_share=0.10)
    assert len(chosen) == 10
    assert report.short_by == 90


def test_strata_are_represented_rather_than_the_largest_dominating():
    # fox is ten times the size of shaw; proportional allocation alone would give
    # shaw about 9 of 100, and it must not be squeezed out entirely.
    pool = [alert(i, scenario="fox", name=f"n{i % 30}") for i in range(10000)]
    pool += [alert(10000 + i, scenario="shaw", name=f"n{i % 30}") for i in range(1000)]
    _, report = select(pool, 100, seed="k")
    assert report.by_scenario["shaw"] > 0
    assert report.by_scenario["fox"] > report.by_scenario["shaw"]


def test_every_stratum_with_a_target_contributes():
    pool = []
    i = 0
    for scenario in ("fox", "shaw"):
        for label in ("benign", "ambiguous"):
            for _ in range(500):
                pool.append(alert(i, scenario=scenario, label=label, name=f"n{i % 25}"))
                i += 1
    _, report = select(pool, 400, seed="k")
    assert set(report.by_scenario) == {"fox", "shaw"}
    assert set(report.by_label) == {"benign", "ambiguous"}


def test_nesting_each_split_is_a_subset_of_the_previous():
    pool = [alert(i, scenario=f"s{i % 8}", name=f"n{i % 60}") for i in range(30000)]
    big, _ = select(pool, 20000, seed="k", name="full")
    mid, _ = select(big, 2000, seed="k", name="core")
    small, _ = select(mid, 500, seed="k", name="screen")
    big_ids = {a["alert_id"] for a in big}
    mid_ids = {a["alert_id"] for a in mid}
    assert mid_ids <= big_ids
    assert {a["alert_id"] for a in small} <= mid_ids


def test_empty_pool():
    chosen, report = select([], 100, seed="k")
    assert chosen == [] and report.selected == 0


def test_pool_smaller_than_the_request():
    pool = [alert(i, name=f"n{i}") for i in range(10)]
    chosen, report = select(pool, 100, seed="k")
    assert len(chosen) == 10
    assert report.short_by == 90


def _corpus(tmp_path, alerts):
    import json as _json
    p = tmp_path / "c.jsonl"
    p.write_text("\n".join(_json.dumps(a) for a in alerts) + "\n", encoding="utf-8")
    return p


def test_streaming_matches_the_in_memory_selection(tmp_path):
    from soctriage.corpus.sample import select_streaming

    pool = [alert(i, scenario=f"s{i % 6}", level=(i % 13), name=f"n{i % 45}")
            for i in range(12000)]
    want, _ = select(pool, 600, seed="k")
    got, _ = select_streaming(_corpus(tmp_path, pool), 600, seed="k")
    assert {a["alert_id"] for a in got} == {a["alert_id"] for a in want}


def test_streaming_enforces_the_ceiling(tmp_path):
    from soctriage.corpus.sample import select_streaming

    pool = [alert(i, name="dominant") for i in range(9000)]
    pool += [alert(9000 + i, name=f"o{i % 90}") for i in range(1000)]
    got, report = select_streaming(_corpus(tmp_path, pool), 1000, seed="k")
    counts = Counter(a["alert_name"] for a in got)
    assert counts["dominant"] <= report.name_ceiling == 100


def test_streaming_emits_in_corpus_order(tmp_path):
    from soctriage.corpus.sample import select_streaming

    pool = [alert(i, scenario=f"s{i % 4}", name=f"n{i % 30}") for i in range(4000)]
    got, _ = select_streaming(_corpus(tmp_path, pool), 200, seed="k")
    ids = [a["alert_id"] for a in got]
    order = {a["alert_id"]: n for n, a in enumerate(pool)}
    assert ids == sorted(ids, key=lambda i: order[i])


def test_streaming_on_an_empty_corpus(tmp_path):
    from soctriage.corpus.sample import select_streaming

    got, report = select_streaming(_corpus(tmp_path, []), 100, seed="k")
    assert got == [] and report.selected == 0


def test_streaming_reaches_the_best_attainable_size_under_the_ceiling(tmp_path):
    """With a skewed corpus the fill phase must still reach sum(min(count, ceiling))."""
    from soctriage.corpus.sample import select_streaming

    pool = [alert(i, name="dominant") for i in range(50000)]
    for n in range(30):
        pool += [alert(100000 + n * 500 + i, name=f"rare{n}") for i in range(500)]
    got, report = select_streaming(_corpus(tmp_path, pool), 2000, seed="k")
    # ceiling is 200: 200 from "dominant" plus 30 rare names of 200 each is ample.
    assert report.selected == 2000
    counts = Counter(a["alert_name"] for a in got)
    assert counts["dominant"] == 200
    assert len(counts) > 10
