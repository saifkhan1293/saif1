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
    p = r["pace"]["policies"]["representative_race_pace"]
    assert p["median_difference_s"] == -1.0 and p["mean_difference_s"] == -0.7      # A (90.0) is quicker than B (91.0)
    assert p["faster_by_median"] == "AAA" and p["margin_by_median_s"] == 1.0
    swapped = compare_drivers(make_doc(), "BBB", "AAA")["pace"]["policies"]["representative_race_pace"]
    assert swapped["median_difference_s"] == 1.0 and swapped["faster_by_median"] == "AAA"      # same fact, opposite sign


def test_every_policy_is_named_and_the_primary_statistic_is_the_median():
    r = compare_drivers(make_doc(), "AAA", "BBB")
    assert set(r["pace"]["policies"]) == {"representative_race_pace", "green_flag_pace"}
    assert all(v["policy"] == k for k, v in r["pace"]["policies"].items())
    assert r["pace"]["primary_policy"] == "representative_race_pace" and r["pace"]["primary_statistic"] == "median"
    assert "positive means driver_a was slower" in r["pace"]["sign_convention"]


def test_the_flag_says_when_mean_and_median_disagree_about_who_was_faster():
    doc = make_doc(a=("AAA", "Red", 90.0, 91.5), b=("BBB", "Red", 90.4, 90.9))         # A better on median, worse on mean
    p = compare_drivers(doc, "AAA", "BBB")["pace"]["policies"]["representative_race_pace"]
    assert p["faster_by_median"] == "AAA" and p["faster_by_mean"] == "BBB" and p["median_and_mean_agree"] is False


def test_a_driver_with_no_usable_laps_gives_a_null_difference_and_says_why():
    r = compare_drivers(make_doc(b_usable=0), "AAA", "BBB")
    p = r["pace"]["policies"]["representative_race_pace"]
    assert p["median_difference_s"] is None and p["mean_difference_s"] is None and p["faster_by_median"] is None
    assert p["not_computable"] == {"reason": "no_usable_laps", "drivers": ["BBB"]}
    # exactly these six fields go null, and median_and_mean_agree is null - not false - so it is boolean | null
    assert [k for k in ("median_difference_s", "mean_difference_s", "faster_by_median", "faster_by_mean", "margin_by_median_s", "median_and_mean_agree")
            if p[k] is None] == ["median_difference_s", "mean_difference_s", "faster_by_median", "faster_by_mean", "margin_by_median_s", "median_and_mean_agree"]
    assert p["median_and_mean_agree"] is None and compare_drivers(make_doc(), "AAA", "BBB")["pace"]["policies"]["representative_race_pace"]["not_computable"] is None
    assert r["drivers"]["b"]["pace"]["representative_race_pace"]["total_laps"] == 57          # the rest of the comparison is still there
    assert r["drivers"]["a"]["pit_stops"]["count"] == 1


def test_a_level_result_is_level_not_a_winner():
    p = compare_drivers(make_doc(a=("AAA", "Red", 90.0, 90.5), b=("BBB", "Red", 90.0, 90.5)), "AAA", "BBB")["pace"]["policies"]["representative_race_pace"]
    assert p["median_difference_s"] == 0 and p["faster_by_median"] == "level"


# ------------------------------------------------------------ the caveat

def test_same_team_gets_the_same_car_caveat_and_different_team_gets_the_different_car_one():
    same = compare_drivers(make_doc(), "AAA", "BBB")
    diff = compare_drivers(make_doc(b=("BBB", "Blue", 91.0, 91.2)), "AAA", "BBB")
    assert same["same_team"] is True and same["caveat"] == {"kind": "same_team", "text": CAVEAT_SAME_TEAM}
    assert diff["same_team"] is False and diff["caveat"] == {"kind": "different_team", "text": CAVEAT_DIFFERENT_TEAM}
    assert CAVEAT_SAME_TEAM != CAVEAT_DIFFERENT_TEAM
    assert "cannot separate" in CAVEAT_SAME_TEAM and "NOT of driver performance" in CAVEAT_DIFFERENT_TEAM


def test_a_missing_team_is_never_treated_as_the_same_team():
    doc = make_doc()
    for row in doc["drivers"]:
        row["team"] = None
    assert compare_drivers(doc, "AAA", "BBB")["same_team"] is False


# ------------------------------------------------------------ the evidence per driver

def test_each_driver_carries_result_stints_pit_stops_and_the_exclusion_breakdown():
    r = compare_drivers(make_doc(), "AAA", "BBB")
    a, b = r["drivers"]["a"], r["drivers"]["b"]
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
    p = r["pace"]["policies"]["representative_race_pace"]
    assert p["median_difference_s"] == -0.6375 and p["margin_by_median_s"] == 0.6375 and p["faster_by_median"] == "VER"
    assert p["mean_difference_s"] == -0.3568 and p["median_and_mean_agree"] is True
    assert p["usable_laps"] == {"a": 51, "b": 52}
    assert r["same_team"] is True and r["caveat"]["kind"] == "same_team"
    assert r["drivers"]["a"]["pit_stops"]["in_laps"] == [17, 37] and r["drivers"]["b"]["pit_stops"]["in_laps"] == [12, 36]


@real
def test_bahrain_2024_ver_vs_ham_is_a_different_team_comparison():
    r = compare_drivers(bahrain(), "VER", "HAM")
    assert r["same_team"] is False and r["caveat"]["text"] == CAVEAT_DIFFERENT_TEAM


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
    assert body["pace"]["policies"]["representative_race_pace"]["median_difference_s"] == -0.6375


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
        persisted = compare_drivers(doc, first, second)["pace"]["policies"]["representative_race_pace"]
        assert persisted["median_difference_s"] == pytest.approx(raw["median_pace_difference_s"], abs=1e-4)
        assert persisted["mean_difference_s"] == pytest.approx(raw["mean_pace_difference_s"], abs=1e-4)
        assert persisted["usable_laps"] == {"a": raw["usable_laps_driver_1"], "b": raw["usable_laps_driver_2"]}
        assert (persisted["median_difference_s"] < 0) == (raw["median_pace_difference_s"] < 0)      # same sign convention


@real
def test_2023_bahrain_ver_vs_per_is_the_documented_median_mean_disagreement():
    """The example the contract quotes for why median_and_mean_agree exists."""
    doc = json.loads((RESULTS / "2023_01_bahrain-grand-prix_R.json").read_text(encoding="utf-8"))
    p = compare_drivers(doc, "VER", "PER")["pace"]["policies"]["representative_race_pace"]
    assert (p["faster_by_median"], p["faster_by_mean"], p["median_and_mean_agree"]) == ("PER", "VER", False)
    assert p["median_difference_s"] == 0.183 and p["mean_difference_s"] == -0.2316       # A = VER here, so the signs flip vs PER-first
