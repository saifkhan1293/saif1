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


# ------------------------------------------------------------ the session-level conditions caveat

from saif1.comparison import CONDITIONS_KINDS, WET_COMPOUNDS, conditions_block  # noqa: E402


def weather(classification="dry", **over):
    base = {"available": True, "unavailable_reason": None, "classification": classification,
            "rain": {"relevant_episodes": [], "seconds_between_last_relevant_rain_and_start": None}}
    base.update(over)
    return base


def with_conditions(classification="dry", wet_stints=(), weather_override=None, no_weather_key=False):
    """make_doc() plus a weather block and any wet-compound stints ((driver, compound), ...)."""
    doc = make_doc()
    if not no_weather_key:
        doc["weather"] = weather_override if weather_override is not None else weather(classification)
    for i, (driver, compound) in enumerate(wet_stints, start=10):
        doc["stints"].append({"driver": driver, "stint_number": i, "compound": compound, "start_lap": 1, "end_lap": 5, "stint_length": 5})
    return doc


def cond(doc, drivers=("AAA", "BBB")):
    return compare_drivers(doc, *drivers)["conditions"]


def test_a_dry_session_with_no_wet_tyres_raises_no_caveat_but_still_reports_what_it_checked():
    c = cond(with_conditions("dry"))
    assert c["caveat"] is None and c["weather_classification"] == "dry" and c["wet_tyre_stints"] == 0 and c["weather_available"] is True


def test_a_mixed_session_raises_the_track_changed_state_caveat_and_says_what_it_means_for_the_comparison():
    ep = {"relation": "before_start", "flagged_samples": 47}
    c = cond(with_conditions(weather_override=weather("mixed", rain={"relevant_episodes": [ep], "seconds_between_last_relevant_rain_and_start": 955.1})))
    assert c["caveat"]["kind"] == "track_changed_state"
    t = c["caveat"]["text"]
    assert "may not describe the same race" in t and "not all run in the same conditions" in t
    assert "stopped about 16 minutes before the start" in t                      # what triggered it
    assert "No driver in the session ran wet-weather tyres" in t


def test_a_mixed_session_with_rain_during_the_race_says_so():
    ep = {"relation": "during_race"}
    t = cond(with_conditions(weather_override=weather("mixed", rain={"relevant_episodes": [ep]})))["caveat"]["text"]
    assert "sustained rain was recorded during the race" in t


def test_a_wet_session_raises_the_wet_session_caveat():
    c = cond(with_conditions("wet"))
    assert c["caveat"]["kind"] == "wet_session" and "may not describe the same race" in c["caveat"]["text"]


def test_a_dry_classification_with_wet_tyres_still_raises_a_caveat():
    """The case the classification alone would miss (Canada 2026 R, Bahrain 2026 R)."""
    c = cond(with_conditions("dry", wet_stints=[("ZZZ", "INTERMEDIATE")]))
    assert c["caveat"]["kind"] == "wet_tyres_in_dry_classification"
    t = c["caveat"]["text"]
    assert "no sustained rain" in t and "not uniformly dry" in t and "may not describe the same race" in t
    assert "used by 1 driver in the session (1 stint)" in t and "Neither of the compared drivers did." in t


def test_one_wet_stint_by_any_driver_is_enough_not_a_percentage_and_the_driver_need_not_be_compared():
    c = cond(with_conditions("dry", wet_stints=[("QQQ", "WET")]), ("AAA", "BBB"))          # QQQ is not one of the compared drivers
    assert c["caveat"] is not None and c["wet_tyre_drivers"] == ["QQQ"] and c["requested_drivers_on_wet_tyres"] == []


@pytest.mark.parametrize("compound", list(WET_COMPOUNDS))
def test_both_wet_compounds_trigger(compound):
    assert cond(with_conditions("dry", wet_stints=[("AAA", compound)]))["caveat"] is not None


@pytest.mark.parametrize("compound", ["SOFT", "MEDIUM", "HARD", "UNRECOGNIZED", None])
def test_dry_compounds_and_unrecognized_compounds_do_not_trigger(compound):
    assert cond(with_conditions("dry", wet_stints=[("AAA", compound)]))["caveat"] is None


def test_the_compared_drivers_on_wet_tyres_are_named_in_the_text():
    c = cond(with_conditions("mixed", wet_stints=[("AAA", "INTERMEDIATE"), ("BBB", "INTERMEDIATE"), ("QQQ", "WET")]))
    assert c["requested_drivers_on_wet_tyres"] == ["AAA", "BBB"] and c["wet_tyre_drivers"] == ["AAA", "BBB", "QQQ"]
    assert "including AAA and BBB of the compared drivers" in c["caveat"]["text"] and "3 drivers" in c["caveat"]["text"]


def test_unknown_conditions_is_never_read_as_a_clean_dry_race():
    unavailable = {"available": False, "unavailable_reason": "no_weather_data", "classification": "unknown"}
    c = cond(with_conditions(weather_override=unavailable))
    assert c["caveat"]["kind"] == "conditions_unknown" and c["weather_available"] is False and c["weather_unavailable_reason"] == "no_weather_data"
    assert "could not be determined" in c["caveat"]["text"] and "NOT a clean dry race" in c["caveat"]["text"] and "weaker-confidence" in c["caveat"]["text"]


def test_a_session_with_no_weather_block_at_all_is_unknown_not_dry():
    c = cond(with_conditions(no_weather_key=True))
    assert c["caveat"]["kind"] == "conditions_unknown" and c["weather_classification"] == "unknown"


def test_unknown_conditions_that_also_show_wet_tyres_say_so():
    unavailable = {"available": False, "unavailable_reason": "no_weather_data", "classification": "unknown"}
    t = cond(with_conditions(weather_override=unavailable, wet_stints=[("AAA", "WET")]))["caveat"]["text"]
    assert "Wet-weather tyres were used by 1 driver" in t


def test_an_unexpected_classification_value_is_treated_as_unknown_not_dry():
    assert cond(with_conditions(weather_override=weather("sunny?")))["caveat"]["kind"] == "conditions_unknown"


def test_every_kind_is_a_documented_kind():
    for kind in {cond(with_conditions(c))["caveat"]["kind"] for c in ("mixed", "wet")} | {cond(with_conditions(no_weather_key=True))["caveat"]["kind"],
                                                                                         cond(with_conditions("dry", wet_stints=[("AAA", "WET")]))["caveat"]["kind"]}:
        assert kind in CONDITIONS_KINDS


# ---- placement: session-level, top of the response, never per pair

def test_conditions_is_one_top_level_object_beside_session_not_inside_pairs():
    doc = with_conditions("mixed")
    for codes in (("AAA", "BBB"), ):
        r = compare_drivers(doc, *codes)
        assert list(r)[:2] == ["session", "conditions"]
        assert all("conditions" not in json.dumps(p) and "weather" not in json.dumps(p) for p in r["pairs"])


def test_with_three_drivers_the_conditions_caveat_appears_exactly_once_not_per_pair():
    doc = make_doc3([("AAA", "Red", 90.0, 90.5, 50), ("BBB", "Red", 91.0, 91.2, 50), ("CCC", "Blue", 92.0, 92.1, 50)])
    doc["weather"] = weather("mixed")
    r = compare_drivers(doc, "AAA", "BBB", "CCC")
    text = r["conditions"]["caveat"]["text"]
    assert len(r["pairs"]) == 3 and json.dumps(r).count(text) == 1               # one copy, however many pairs


# ---- nothing else changes: the team caveats, the numbers, and the stored classification

def test_the_per_pair_team_caveats_and_every_other_field_are_unchanged_by_conditions():
    rows = [("VER", "Red Bull", 95.0, 95.1, 50), ("PER", "Red Bull", 95.6, 95.7, 50), ("HAM", "Mercedes", 96.2, 96.3, 50)]
    dry, wet = make_doc3(rows), make_doc3(rows)
    dry["weather"], wet["weather"] = weather("dry"), weather("wet")
    a, b = compare_drivers(dry, "VER", "PER", "HAM"), compare_drivers(wet, "VER", "PER", "HAM")
    assert a["conditions"]["caveat"] is None and b["conditions"]["caveat"] is not None
    assert {k: v for k, v in a.items() if k != "conditions"} == {k: v for k, v in b.items() if k != "conditions"}   # pairs, drivers, pace identical
    assert [p["caveat"]["text"] for p in b["pairs"]] == [CAVEAT_SAME_TEAM, CAVEAT_DIFFERENT_TEAM, CAVEAT_DIFFERENT_TEAM]
    assert [p["same_team"] for p in b["pairs"]] == [True, False, False]


def test_the_stored_weather_classification_is_never_modified_by_the_caveat():
    doc = with_conditions("dry", wet_stints=[("AAA", "INTERMEDIATE")])
    before = json.dumps(doc, sort_keys=True)
    r = compare_drivers(doc, "AAA", "BBB")
    assert json.dumps(doc, sort_keys=True) == before                              # input untouched
    assert doc["weather"]["classification"] == "dry" and r["conditions"]["weather_classification"] == "dry"   # still the honest 'rain recorded?' answer
    assert r["conditions"]["caveat"]["kind"] == "wet_tyres_in_dry_classification"                           # the caveat answers a different question


# ---- the real persisted sessions

def stored(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


@real
def test_real_belgium_2025_is_the_mixed_case_and_names_the_compared_drivers_on_inters():
    r = compare_drivers(stored("2025_13_belgian-grand-prix_R.json"), "ALO", "HUL")
    c = r["conditions"]
    assert c["weather_classification"] == "mixed" and c["caveat"]["kind"] == "track_changed_state"
    assert c["requested_drivers_on_wet_tyres"] == ["ALO", "HUL"] and "stopped about 16 minutes before the start" in c["caveat"]["text"]


@real
@pytest.mark.parametrize("name,drivers", [("2026_05_canadian-grand-prix_R.json", None), ("2026_16_bahrain-grand-prix_R.json", None)])
def test_real_sessions_dry_by_classification_but_on_wet_tyres_still_get_a_caveat(name, drivers):
    doc = stored(name)
    ran = [x["driver"] for x in doc["race_pace"]["representative_race_pace"]]
    c = compare_drivers(doc, ran[0], ran[1])["conditions"]
    assert c["weather_classification"] == "dry" and c["wet_tyre_stints"] > 0
    assert c["caveat"]["kind"] == "wet_tyres_in_dry_classification"


@real
def test_a_real_dry_race_raises_no_caveat():
    doc = stored("2024_01_bahrain-grand-prix_R.json")
    assert compare_drivers(doc, "VER", "PER")["conditions"]["caveat"] is None


@real
def test_over_the_whole_corpus_the_caveat_is_raised_exactly_when_not_dry_or_wet_tyres_and_never_for_unknown_as_dry():
    triggered = by_class_only = by_tyres_only = 0
    for path in sorted(RESULTS.glob("[0-9][0-9][0-9][0-9]_*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        ran = [x["driver"] for x in doc["race_pace"]["representative_race_pace"]]
        c = conditions_block(doc, ran[:2])
        not_dry = c["weather_classification"] != "dry"
        wet_tyres = c["wet_tyre_stints"] > 0
        assert (c["caveat"] is not None) == (not_dry or wet_tyres), path.name
        if c["caveat"]:
            triggered += 1
            by_tyres_only += (not not_dry) and wet_tyres
            by_class_only += not_dry and not wet_tyres
    assert triggered >= 18 and by_tyres_only >= 2                                # at least the sessions recorded when this was built


@real
def test_route_carries_the_conditions_caveat(client_cond):
    body = client_cond.get("/sessions/2025/13/R/compare?driver_a=ALO&driver_b=HUL").json()
    assert body["conditions"]["caveat"]["kind"] == "track_changed_state" and list(body)[:2] == ["session", "conditions"]
    assert body == compare_drivers(stored("2025_13_belgian-grand-prix_R.json"), "ALO", "HUL")


@pytest.fixture(scope="module")
def client_cond():
    return TestClient(create_app(RESULTS))


def test_when_none_of_the_compared_drivers_ran_wet_tyres_the_text_says_so():
    doc = make_doc3([("AAA", "Red", 90.0, 90.5, 50), ("BBB", "Blue", 91.0, 91.2, 50), ("CCC", "Green", 92.0, 92.1, 50)])
    doc["weather"] = weather("dry")
    doc["stints"].append({"driver": "QQQ", "stint_number": 1, "compound": "INTERMEDIATE", "start_lap": 1, "end_lap": 3, "stint_length": 3})
    assert "None of the compared drivers did." in compare_drivers(doc, "AAA", "BBB", "CCC")["conditions"]["caveat"]["text"]
