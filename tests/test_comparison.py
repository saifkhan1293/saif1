"""Driver-vs-driver comparison for one session: the rules on hand-built sessions,
the real Bahrain 2024 VER/PER figure, and the route. Offline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from saif1.comparison import CAVEAT_DIFFERENT_TEAM, CAVEAT_SAME_TEAM, REFUSAL_REASONS, ComparisonRefused, compare_drivers
from saif1.config import DEFAULT_RESULTS_DIR
from tests.conftest import assert_importable_with_blocked

RESULTS = Path(DEFAULT_RESULTS_DIR)


def excl(count_pit=2):
    return {"excluded_laps": count_pit, "excluded_by_reason": {"pit_in": {"count": count_pit, "lap_numbers": [10, 30][:count_pit]}}}


def pace(driver, median, mean, usable=50, total=57):
    return {"driver": driver, "policy": "x", "median_lap_time_s": median, "mean_lap_time_s": mean, "best_lap_time_s": 90.0,
            "usable_laps": usable, "total_laps": total}


def make_doc(a=("AAA", "Red", 90.0, 90.5), b=("BBB", "Red", 91.0, 91.2), b_usable=50):
    rows = []
    for i, (code, team, _med, _mean) in enumerate((a, b), start=1):
        rows.append({"driver": code, "full_name": f"{code} Name", "team": team, "grid_position": i, "finish_position": i, "status": "Finished",
                     "points": 25 - 7 * (i - 1), "laps_completed": 57})
    return {
        "session": {"year": 2099, "round_number": 1, "session_type": "R", "event_name": "Test GP", "session_date": "2099-01-01T13:00:00"},
        "drivers": rows,
        "race_pace": {
            "representative_race_pace": [pace(a[0], a[2], a[3]), pace(b[0], b[2] if b_usable else None, b[3] if b_usable else None, b_usable)],
            "green_flag_pace": [pace(a[0], a[2] + 0.1, a[3] + 0.1),
                                pace(b[0], (b[2] + 0.1) if b_usable else None, (b[3] + 0.1) if b_usable else None, b_usable)],
        },
        "lap_exclusions": [{"driver": d[0], "laps_recorded": 57, "excluded_laps_detail": [],
                            "policies": {"representative_race_pace": excl(), "green_flag_pace": excl(1), "all_usable_laps": excl()}} for d in (a, b)],
        "position_changes": [{"driver": a[0], "positions_gained": 0}, {"driver": b[0], "positions_gained": 0}],
        "stints": [{"driver": a[0], "stint_number": 1, "compound": "SOFT", "start_lap": 1, "end_lap": 20, "stint_length": 20},
                   {"driver": a[0], "stint_number": 2, "compound": "HARD", "start_lap": 21, "end_lap": 57, "stint_length": 37},
                   {"driver": b[0], "stint_number": 1, "compound": "MEDIUM", "start_lap": 1, "end_lap": 57, "stint_length": 57}],
        "pit_stops": [{"driver": a[0], "in_lap": 20, "compound_before": "SOFT", "compound_after": "HARD", "pit_lane_time_s": 24.0,
                       "tyre_life_in_lap": 20, "tyre_life_out_lap": 1, "fresh_before": False, "fresh_after": True}],
    }


# ------------------------------------------------------------ the numbers

def test_difference_is_a_minus_b_so_positive_means_a_was_slower():
    r = compare_drivers(make_doc(), "AAA", "BBB")
    p = r["pairs"][0]["policies"]["representative_race_pace"]
    assert p["median_difference_s"] == -1.0 and p["mean_difference_s"] == -0.7      # A (90.0) is quicker than B (91.0)
    assert p["faster_by_median"] == "AAA" and p["margin_by_median_s"] == 1.0
    swapped = compare_drivers(make_doc(), "BBB", "AAA")["pairs"][0]["policies"]["representative_race_pace"]
    assert swapped["median_difference_s"] == 1.0 and swapped["faster_by_median"] == "AAA"      # same fact, opposite sign


def test_every_policy_is_named_and_the_primary_statistic_is_the_median():
    r = compare_drivers(make_doc(), "AAA", "BBB")
    assert set(r["pairs"][0]["policies"]) == {"representative_race_pace", "green_flag_pace"}
    assert all(v["policy"] == k for k, v in r["pairs"][0]["policies"].items())
    assert r["pace"]["primary_policy"] == "representative_race_pace" and r["pace"]["primary_statistic"] == "median"
    assert "positive means `first` was slower" in r["pace"]["sign_convention"]


def test_the_flag_says_when_mean_and_median_disagree_about_who_was_faster():
    doc = make_doc(a=("AAA", "Red", 90.0, 91.5), b=("BBB", "Red", 90.4, 90.9))         # A better on median, worse on mean
    p = compare_drivers(doc, "AAA", "BBB")["pairs"][0]["policies"]["representative_race_pace"]
    assert p["faster_by_median"] == "AAA" and p["faster_by_mean"] == "BBB" and p["median_and_mean_agree"] is False


def test_a_driver_with_no_usable_laps_gives_a_null_difference_and_says_why():
    r = compare_drivers(make_doc(b_usable=0), "AAA", "BBB")
    p = r["pairs"][0]["policies"]["representative_race_pace"]
    assert p["median_difference_s"] is None and p["mean_difference_s"] is None and p["faster_by_median"] is None
    assert p["not_computable"] == {"reason": "no_usable_laps", "drivers": ["BBB"]}
    # exactly these six fields go null, and median_and_mean_agree is null - not false - so it is boolean | null
    assert [k for k in ("median_difference_s", "mean_difference_s", "faster_by_median", "faster_by_mean", "margin_by_median_s", "median_and_mean_agree")
            if p[k] is None] == ["median_difference_s", "mean_difference_s", "faster_by_median", "faster_by_mean", "margin_by_median_s", "median_and_mean_agree"]
    assert p["median_and_mean_agree"] is None and compare_drivers(make_doc(), "AAA", "BBB")["pairs"][0]["policies"]["representative_race_pace"]["not_computable"] is None
    assert r["drivers"][1]["pace"]["representative_race_pace"]["total_laps"] == 57          # the rest of the comparison is still there
    assert r["drivers"][0]["pit_stops"]["count"] == 1


def test_a_level_result_is_level_not_a_winner():
    p = compare_drivers(make_doc(a=("AAA", "Red", 90.0, 90.5), b=("BBB", "Red", 90.0, 90.5)), "AAA", "BBB")["pairs"][0]["policies"]["representative_race_pace"]
    assert p["median_difference_s"] == 0 and p["faster_by_median"] == "level"


# ------------------------------------------------------------ the caveat

def test_same_team_gets_the_same_car_caveat_and_different_team_gets_the_different_car_one():
    same = compare_drivers(make_doc(), "AAA", "BBB")
    diff = compare_drivers(make_doc(b=("BBB", "Blue", 91.0, 91.2)), "AAA", "BBB")
    assert same["pairs"][0]["same_team"] is True and same["pairs"][0]["caveat"] == {"kind": "same_team", "text": CAVEAT_SAME_TEAM}
    assert diff["pairs"][0]["same_team"] is False and diff["pairs"][0]["caveat"] == {"kind": "different_team", "text": CAVEAT_DIFFERENT_TEAM}
    assert CAVEAT_SAME_TEAM != CAVEAT_DIFFERENT_TEAM
    assert "cannot separate" in CAVEAT_SAME_TEAM and "NOT of driver performance" in CAVEAT_DIFFERENT_TEAM


def test_a_missing_team_is_never_treated_as_the_same_team():
    doc = make_doc()
    for row in doc["drivers"]:
        row["team"] = None
    assert compare_drivers(doc, "AAA", "BBB")["pairs"][0]["same_team"] is False


# ------------------------------------------------------------ the evidence per driver

def test_each_driver_carries_result_stints_pit_stops_and_the_exclusion_breakdown():
    r = compare_drivers(make_doc(), "AAA", "BBB")
    a, b = r["drivers"][0], r["drivers"][1]
    assert (a["driver"], a["grid_position"], a["finish_position"], a["positions_gained"], a["status"], a["points"]) == ("AAA", 1, 1, 0, "Finished", 25)
    assert a["stints"]["count"] == 2 and a["stints"]["compounds"] == ["SOFT", "HARD"] and b["stints"]["count"] == 1
    assert a["pit_stops"]["count"] == 1 and a["pit_stops"]["in_laps"] == [20] and b["pit_stops"]["count"] == 0
    assert a["pit_stops"]["items"][0]["tyre_life_in_lap"] == 20
    ex = a["pace"]["representative_race_pace"]
    assert ex["usable_laps"] == 50 and ex["total_laps"] == 57 and ex["excluded_by_reason"]["pit_in"]["count"] == 2


# ------------------------------------------------------------ refusals

def test_refusals_use_the_existing_vocabulary():
    from saif1.agent.tools import NO_DATA_REASONS
    assert set(REFUSAL_REASONS) <= set(NO_DATA_REASONS)
    with pytest.raises(ComparisonRefused) as e:
        compare_drivers(None, "AAA", "BBB")
    assert e.value.reason == "session_not_persisted"
    with pytest.raises(ComparisonRefused) as e:
        compare_drivers(make_doc(), "AAA", "ZZZ")
    assert (e.value.reason, e.value.driver) == ("driver_not_in_session", "ZZZ")


def test_a_roster_driver_with_no_laps_is_did_not_run():
    doc = make_doc()
    doc["race_pace"]["representative_race_pace"] = [r for r in doc["race_pace"]["representative_race_pace"] if r["driver"] != "BBB"]
    with pytest.raises(ComparisonRefused) as e:
        compare_drivers(doc, "AAA", "BBB")
    assert (e.value.reason, e.value.driver) == ("driver_did_not_run", "BBB")


def test_comparing_a_driver_with_themselves_is_a_caller_error():
    with pytest.raises(ValueError):
        compare_drivers(make_doc(), "AAA", "AAA")


def test_module_imports_with_every_heavy_dependency_blocked():
    assert_importable_with_blocked("saif1.comparison", ["fastf1", "anthropic", "openai", "pandas", "numpy"])


# ------------------------------------------------------------ real persisted data

real = pytest.mark.skipif(not (RESULTS / "2024_01_bahrain-grand-prix_R.json").exists(), reason="no persisted results present")


def bahrain():
    return json.loads((RESULTS / "2024_01_bahrain-grand-prix_R.json").read_text(encoding="utf-8"))


@real
def test_bahrain_2024_ver_vs_per_is_0_6375_seconds_with_verstappen_ahead():
    doc = bahrain()
    rp = doc["race_pace"]["representative_race_pace"]
    assert next(x for x in rp if x["driver"] == "VER")["median_lap_time_s"] == 95.581                # the persisted inputs
    assert next(x for x in rp if x["driver"] == "PER")["median_lap_time_s"] == 96.2185
    r = compare_drivers(doc, "VER", "PER")
    p = r["pairs"][0]["policies"]["representative_race_pace"]
    assert p["median_difference_s"] == -0.6375 and p["margin_by_median_s"] == 0.6375 and p["faster_by_median"] == "VER"
    assert p["mean_difference_s"] == -0.3568 and p["median_and_mean_agree"] is True
    assert p["usable_laps"] == {"VER": 51, "PER": 52}
    assert r["pairs"][0]["same_team"] is True and r["pairs"][0]["caveat"]["kind"] == "same_team"
    assert r["drivers"][0]["pit_stops"]["in_laps"] == [17, 37] and r["drivers"][1]["pit_stops"]["in_laps"] == [12, 36]


@real
def test_bahrain_2024_ver_vs_ham_is_a_different_team_comparison():
    r = compare_drivers(bahrain(), "VER", "HAM")
    assert r["pairs"][0]["same_team"] is False and r["pairs"][0]["caveat"]["text"] == CAVEAT_DIFFERENT_TEAM


@real
def test_a_did_not_start_driver_in_a_real_race_is_refused():
    doc = json.loads((RESULTS / "2026_02_chinese-grand-prix_R.json").read_text(encoding="utf-8"))
    with pytest.raises(ComparisonRefused) as e:
        compare_drivers(doc, "NOR", "VER")
    assert e.value.reason == "driver_did_not_run" and e.value.driver == "NOR"


# ------------------------------------------------------------ the route

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from saif1.api.app import create_app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(RESULTS))


@real
def test_route_returns_the_comparison_and_accepts_lowercase_codes(client):
    body = client.get("/sessions/2024/1/R/compare?driver_a=ver&driver_b=per").json()
    assert body == compare_drivers(bahrain(), "VER", "PER")
    assert body["pairs"][0]["policies"]["representative_race_pace"]["median_difference_s"] == -0.6375


@real
@pytest.mark.parametrize("url,reason,driver", [
    ("/sessions/2024/1/R/compare?driver_a=VER&driver_b=ZZZ", "driver_not_in_session", "ZZZ"),
    ("/sessions/2026/2/R/compare?driver_a=NOR&driver_b=VER", "driver_did_not_run", "NOR"),
    ("/sessions/2099/1/R/compare?driver_a=VER&driver_b=PER", "session_not_persisted", None),
])
def test_route_refuses_with_the_existing_vocabulary(client, url, reason, driver):
    r = client.get(url)
    assert r.status_code == 404 and r.json()["detail"] == {"status": "no_data", "reason": reason, "driver": driver}


def test_route_rejects_bad_requests(client):
    assert client.get("/sessions/2024/1/R/compare?driver_a=VER&driver_b=VER").status_code == 422
    assert client.get("/sessions/2024/1/R/compare?driver_a=VER").status_code == 422
    assert client.get("/sessions/2024/1/R/compare").status_code == 422
    assert client.post("/sessions/2024/1/R/compare?driver_a=VER&driver_b=PER").status_code == 405


# ------------------------------------------------------------ the duplicate: analysis.pace.compare_driver_pace

def test_persisted_comparison_agrees_with_compare_driver_pace_on_the_same_laps(two_driver_race_laps):
    """Two implementations of 'the pace difference between two drivers' exist:
    compare_driver_pace (raw FastF1 laps, the CLI) and compare_drivers (persisted
    values, the API). They must never drift apart, so both are run on the SAME
    laps - the persisted race_pace rows are built by the real persistence code -
    and their differences, sign and usable-lap counts are required to match."""
    from saif1.analysis.pace import compare_driver_pace
    from saif1.persistence import _build_race_pace

    laps = two_driver_race_laps
    doc = {
        "session": {"year": 2099, "round_number": 1, "session_type": "R"},
        "drivers": [{"driver": "VER", "team": "Red Bull Racing"}, {"driver": "HAM", "team": "Mercedes"}],
        "race_pace": _build_race_pace(laps, ["VER", "HAM"]),
    }
    for first, second in (("VER", "HAM"), ("HAM", "VER")):
        raw = compare_driver_pace(laps, first, second)
        persisted = compare_drivers(doc, first, second)["pairs"][0]["policies"]["representative_race_pace"]
        assert persisted["median_difference_s"] == pytest.approx(raw["median_pace_difference_s"], abs=1e-4)
        assert persisted["mean_difference_s"] == pytest.approx(raw["mean_pace_difference_s"], abs=1e-4)
        assert persisted["usable_laps"] == {first: raw["usable_laps_driver_1"], second: raw["usable_laps_driver_2"]}
        assert (persisted["median_difference_s"] < 0) == (raw["median_pace_difference_s"] < 0)      # same sign convention


@real
def test_2023_bahrain_ver_vs_per_is_the_documented_median_mean_disagreement():
    """The example the contract quotes for why median_and_mean_agree exists."""
    doc = json.loads((RESULTS / "2023_01_bahrain-grand-prix_R.json").read_text(encoding="utf-8"))
    p = compare_drivers(doc, "VER", "PER")["pairs"][0]["policies"]["representative_race_pace"]
    assert (p["faster_by_median"], p["faster_by_mean"], p["median_and_mean_agree"]) == ("PER", "VER", False)
    assert p["median_difference_s"] == 0.183 and p["mean_difference_s"] == -0.2316       # A = VER here, so the signs flip vs PER-first


# ------------------------------------------------------------ three drivers: one shape, caveats per pair

def make_doc3(rows):
    """rows: [(code, team, median, mean, usable)] - a hand-built session for n drivers."""
    doc = make_doc()
    doc["drivers"] = [{"driver": c, "full_name": f"{c} Name", "team": t, "grid_position": i, "finish_position": i, "status": "Finished",
                       "points": 0, "laps_completed": 57} for i, (c, t, *_rest) in enumerate(rows, start=1)]
    doc["race_pace"] = {
        "representative_race_pace": [pace(c, med if u else None, mean if u else None, u) for c, _t, med, mean, u in rows],
        "green_flag_pace": [pace(c, (med + 0.1) if u else None, (mean + 0.1) if u else None, u) for c, _t, med, mean, u in rows],
    }
    doc["lap_exclusions"] = [{"driver": r[0], "laps_recorded": 57, "excluded_laps_detail": [],
                              "policies": {k: excl() for k in ("representative_race_pace", "green_flag_pace", "all_usable_laps")}} for r in rows]
    doc["position_changes"] = [{"driver": r[0], "positions_gained": 0} for r in rows]
    doc["stints"], doc["pit_stops"] = [], []
    return doc


def test_one_shape_two_drivers_is_one_pair_and_three_drivers_is_three_pairs_in_the_documented_order():
    r2 = compare_drivers(make_doc(), "AAA", "BBB")
    assert r2["requested"] == ["AAA", "BBB"] and [(p["first"], p["second"]) for p in r2["pairs"]] == [("AAA", "BBB")]
    r3 = compare_drivers(make_doc3([("AAA", "Red", 90.0, 90.5, 50), ("BBB", "Red", 91.0, 91.2, 50), ("CCC", "Blue", 92.0, 92.1, 50)]), "CCC", "AAA", "BBB")
    assert r3["requested"] == ["CCC", "AAA", "BBB"] and [d["driver"] for d in r3["drivers"]] == ["CCC", "AAA", "BBB"]   # requested order, not roster order
    assert [(p["first"], p["second"]) for p in r3["pairs"]] == [("CCC", "AAA"), ("CCC", "BBB"), ("AAA", "BBB")]          # (1,2) (1,3) (2,3)
    assert "(1,2), (1,3), (2,3)" in r3["pair_order"]


def test_no_a_b_slots_survive_anywhere_in_the_new_body():
    r = compare_drivers(make_doc3([("AAA", "Red", 90.0, 90.5, 50), ("BBB", "Blue", 91.0, 91.2, 50), ("CCC", "Green", 92.0, 92.1, 50)]), "AAA", "BBB", "CCC")
    text = json.dumps(r)
    for dead in ('"driver_a"', '"driver_b"', '"a":', '"b":'):
        assert dead not in text, dead
    assert "same_team" not in r and "caveat" not in r                                  # no top-level pairwise fields


def test_three_drivers_with_a_same_team_pair_carry_the_right_caveat_on_each_pair():
    r = compare_drivers(make_doc3([("VER", "Red Bull", 95.0, 95.1, 50), ("PER", "Red Bull", 95.6, 95.7, 50), ("HAM", "Mercedes", 96.2, 96.3, 50)]),
                        "VER", "PER", "HAM")
    same, cross1, cross2 = r["pairs"]
    assert same["same_team"] is True and same["caveat"] == {"kind": "same_team", "text": CAVEAT_SAME_TEAM}
    for cross in (cross1, cross2):
        assert cross["same_team"] is False and cross["caveat"] == {"kind": "different_team", "text": CAVEAT_DIFFERENT_TEAM}


def test_the_same_team_pair_can_be_any_two_of_the_three_not_just_the_first_pair():
    r = compare_drivers(make_doc3([("HAM", "Mercedes", 96.2, 96.3, 50), ("VER", "Red Bull", 95.0, 95.1, 50), ("PER", "Red Bull", 95.6, 95.7, 50)]),
                        "HAM", "VER", "PER")
    assert [p["same_team"] for p in r["pairs"]] == [False, False, True]
    assert r["pairs"][2]["caveat"]["text"] == CAVEAT_SAME_TEAM and (r["pairs"][2]["first"], r["pairs"][2]["second"]) == ("VER", "PER")


def test_three_different_teams_give_three_different_team_caveats():
    r = compare_drivers(make_doc3([("AAA", "Red", 90.0, 90.5, 50), ("BBB", "Blue", 91.0, 91.2, 50), ("CCC", "Green", 92.0, 92.1, 50)]), "AAA", "BBB", "CCC")
    assert [p["same_team"] for p in r["pairs"]] == [False, False, False]
    assert all(p["caveat"] == {"kind": "different_team", "text": CAVEAT_DIFFERENT_TEAM} for p in r["pairs"])


def test_a_driver_with_no_usable_laps_makes_two_pairs_not_computable_and_leaves_the_third_numeric():
    r = compare_drivers(make_doc3([("AAA", "Red", 90.0, 90.5, 50), ("BBB", "Blue", 91.0, 91.2, 0), ("CCC", "Green", 92.0, 92.1, 50)]), "AAA", "BBB", "CCC")
    ab, ac, bc = (p["policies"]["representative_race_pace"] for p in r["pairs"])
    for nc in (ab, bc):
        assert nc["median_difference_s"] is None and nc["median_and_mean_agree"] is None
        assert nc["not_computable"] == {"reason": "no_usable_laps", "drivers": ["BBB"]}
    assert ac["median_difference_s"] == -2.0 and ac["not_computable"] is None and ac["faster_by_median"] == "AAA"
    assert r["pace"]["ranking"]["representative_race_pace"]["not_ranked"] == ["BBB"]
    assert r["pace"]["ranking"]["representative_race_pace"]["by_median"] == ["AAA", "CCC"]


def test_pairwise_differences_are_additive_within_rounding_not_exactly():
    rows = [("AAA", "Red", 90.12341, 90.5, 50), ("BBB", "Blue", 91.23456, 91.2, 50), ("CCC", "Green", 92.34567, 92.1, 50)]
    r = compare_drivers(make_doc3(rows), "AAA", "BBB", "CCC")
    ab, ac, bc = (p["policies"]["representative_race_pace"]["median_difference_s"] for p in r["pairs"])
    assert ab + bc == pytest.approx(ac, abs=2e-4)                      # three roundings of up to 5e-5 each
    # each pair comes from the persisted values, not from the other two: 4dp of the exact difference
    assert ac == round(90.12341 - 92.34567, 4) and ab == round(90.12341 - 91.23456, 4) and bc == round(91.23456 - 92.34567, 4)


def test_the_per_pair_median_mean_flag_is_independent_and_the_ranking_flags_orderings_that_differ():
    rows = [("AAA", "Red", 90.0, 91.5, 50), ("BBB", "Blue", 90.4, 90.9, 50), ("CCC", "Green", 92.0, 92.1, 50)]
    r = compare_drivers(make_doc3(rows), "AAA", "BBB", "CCC")
    ab, ac, bc = (p["policies"]["representative_race_pace"]["median_and_mean_agree"] for p in r["pairs"])
    assert (ab, ac, bc) == (False, True, True)                         # only the AAA/BBB pair disagrees
    rank = r["pace"]["ranking"]["representative_race_pace"]
    assert rank["by_median"] == ["AAA", "BBB", "CCC"] and rank["by_mean"] == ["BBB", "AAA", "CCC"]
    assert rank["median_and_mean_orderings_agree"] is False


def test_validation_rejects_fewer_than_two_more_than_three_and_repeated_codes():
    doc = make_doc3([("AAA", "Red", 90.0, 90.5, 50), ("BBB", "Blue", 91.0, 91.2, 50), ("CCC", "Green", 92.0, 92.1, 50)])
    for codes in (("AAA",), ("AAA", "AAA"), ("AAA", "BBB", "AAA"), ("AAA", "BBB", "CCC", "DDD")):
        with pytest.raises(ValueError):
            compare_drivers(doc, *codes)


def test_a_missing_third_driver_refuses_naming_that_driver_never_returning_the_other_two():
    doc = make_doc3([("AAA", "Red", 90.0, 90.5, 50), ("BBB", "Blue", 91.0, 91.2, 50)])
    with pytest.raises(ComparisonRefused) as e:
        compare_drivers(doc, "AAA", "BBB", "ZZZ")
    assert (e.value.reason, e.value.driver) == ("driver_not_in_session", "ZZZ")


@real
def test_real_bahrain_2024_ver_per_ham_same_team_pair_plus_an_outsider():
    r = compare_drivers(bahrain(), "VER", "PER", "HAM")
    ver_per, ver_ham, per_ham = r["pairs"]
    p = ver_per["policies"]["representative_race_pace"]
    assert ver_per["same_team"] is True and p["median_difference_s"] == -0.6375 and p["faster_by_median"] == "VER"   # the pinned figure, new shape
    assert ver_ham["same_team"] is False and per_ham["same_team"] is False
    assert ver_ham["policies"]["representative_race_pace"]["median_difference_s"] == -1.0685
    assert r["pace"]["ranking"]["representative_race_pace"]["by_median"] == ["VER", "PER", "HAM"]
    assert (p["median_difference_s"] + per_ham["policies"]["representative_race_pace"]["median_difference_s"]
            == pytest.approx(ver_ham["policies"]["representative_race_pace"]["median_difference_s"], abs=2e-4))


@real
def test_no_team_fields_more_than_two_drivers_in_any_persisted_session():
    """The premise the three-driver design rests on: three drivers is either three
    teams or exactly one same-team pair plus two cross-team pairs."""
    from collections import Counter
    for path in sorted(RESULTS.glob("[0-9][0-9][0-9][0-9]_*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        per_team = Counter(d["team"] for d in doc["drivers"] if d.get("team") and d.get("laps_completed"))
        assert max(per_team.values()) <= 2, (path.name, per_team)


@real
def test_route_three_drivers_and_the_strict_refusals(client):
    body = client.get("/sessions/2024/1/R/compare?driver_a=VER&driver_b=PER&driver_c=HAM").json()
    assert body == compare_drivers(bahrain(), "VER", "PER", "HAM") and len(body["pairs"]) == 3
    assert client.get("/sessions/2024/1/R/compare?driver_a=VER&driver_b=PER&driver_c=per").status_code == 422        # duplicate, case-insensitive
    four = client.get("/sessions/2024/1/R/compare?driver_a=VER&driver_b=PER&driver_c=HAM&driver_d=LEC")
    assert four.status_code == 422 and "driver_d" in four.json()["detail"]
    missing = client.get("/sessions/2024/1/R/compare?driver_a=VER&driver_b=PER&driver_c=ZZZ")
    assert missing.status_code == 404 and missing.json()["detail"] == {"status": "no_data", "reason": "driver_not_in_session", "driver": "ZZZ"}
    not_run = client.get("/sessions/2026/2/R/compare?driver_a=VER&driver_b=RUS&driver_c=NOR")
    assert not_run.status_code == 404 and not_run.json()["detail"]["driver"] == "NOR"


@real
def test_response_size_two_vs_three_drivers_is_recorded(client):
    two = len(client.get("/sessions/2024/1/R/compare?driver_a=VER&driver_b=PER").content)
    three = len(client.get("/sessions/2024/1/R/compare?driver_a=VER&driver_b=PER&driver_c=HAM").content)
    assert two < three < 3 * two                                       # one more driver block and two more pairs, not a blow-up
    print(f"\nSIZE two={two} B three={three} B ratio={three / two:.2f}")
