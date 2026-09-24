"""Season standings: the aggregation rules (hand-built sessions, so each rule is
pinned in isolation), the fixed 2024 expectation against the real persisted
files, and the /seasons/{year}/standings route. Offline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from saif1.config import DEFAULT_RESULTS_DIR
from saif1.standings import RULES, compute_standings
from tests.conftest import assert_importable_with_blocked

RESULTS = Path(DEFAULT_RESULTS_DIR)


def row(code, pos, points, status="Finished", team="Team A", name=None):
    return {"driver": code, "full_name": name or f"{code} Name", "team": team, "finish_position": pos, "status": status, "points": points}


def sess(rnd, stype, rows, year=2099, date=None):
    return {"session": {"year": year, "round_number": rnd, "session_type": stype, "session_date": date or f"2099-01-{rnd:02d}T13:00:00"},
            "drivers": rows}


def by(result):
    return {d["driver"]: d for d in result["drivers"]}


# ------------------------------------------------------------ rules, in isolation

def test_sprint_points_count_but_sprint_results_never_count_as_wins_podiums_or_races():
    r = compute_standings(2099, [
        sess(1, "S", [row("AAA", 1, 8), row("BBB", 2, 7)]),
        sess(1, "R", [row("BBB", 1, 25), row("AAA", 2, 18)]),
    ])
    a, b = by(r)["AAA"], by(r)["BBB"]
    assert (a["points"], a["points_race"], a["points_sprint"]) == (26, 18, 8)      # the sprint's 8 counts towards points
    assert (a["wins"], a["podiums"], a["races_started"], a["best_finish"]) == (0, 1, 1, 2)   # ...but the sprint win is not a race win
    assert (b["wins"], b["podiums"], b["races_started"]) == (1, 1, 1)
    assert r["coverage"]["races_counted"] == 1 and r["coverage"]["sprints_counted"] == 1


def test_did_not_start_and_null_finish_are_not_starts_and_retirements_are_not_finishes():
    r = compute_standings(2099, [
        sess(1, "R", [row("AAA", 1, 25), row("BBB", 20, 0, "Did not start"), row("CCC", None, 0, "Withdrew"), row("DDD", 3, 0, "Retired")]),
    ])
    d = by(r)
    assert d["BBB"]["races_started"] == 0 and d["CCC"]["races_started"] == 0
    assert d["DDD"]["races_started"] == 1 and d["DDD"]["races_finished"] == 0
    assert d["DDD"]["podiums"] == 0 and d["DDD"]["best_finish"] is None       # a retirement's position is not a result
    assert d["AAA"]["races_finished"] == 1


def test_lapped_counts_as_finished_and_disqualified_does_not():
    r = compute_standings(2099, [sess(1, "R", [row("AAA", 1, 25), row("BBB", 15, 0, "Lapped"), row("CCC", 19, 0, "Disqualified")])])
    d = by(r)
    assert d["BBB"]["races_finished"] == 1 and d["BBB"]["best_finish"] == 15
    assert d["CCC"]["races_started"] == 1 and d["CCC"]["races_finished"] == 0 and d["CCC"]["best_finish"] is None


def test_null_points_are_zero_not_an_error():
    r = compute_standings(2099, [sess(1, "R", [{"driver": "AAA", "full_name": "A", "team": "T", "finish_position": 1, "status": "Finished", "points": None}])])
    assert by(r)["AAA"]["points"] == 0


def test_ranking_by_points_then_countback_over_races_only():
    # AAA and BBB both end on 25 points. AAA has a race win; BBB got there from a sprint win plus a race 2nd.
    r = compute_standings(2099, [
        sess(1, "S", [row("BBB", 1, 8), row("AAA", 5, 0)]),
        sess(1, "R", [row("AAA", 1, 25), row("BBB", 2, 17)]),
    ])
    assert [d["driver"] for d in r["drivers"]][:2] == ["AAA", "BBB"] and by(r)["AAA"]["points"] == by(r)["BBB"]["points"] == 25
    assert [d["standing"] for d in r["drivers"]] == [1, 2]


def test_second_places_break_a_tie_once_wins_are_level():
    r = compute_standings(2099, [
        sess(1, "R", [row("AAA", 1, 10), row("BBB", 3, 5)]),
        sess(2, "R", [row("BBB", 1, 10), row("AAA", 3, 5)]),
        sess(3, "R", [row("AAA", 2, 3), row("BBB", 4, 3)]),
    ])
    assert by(r)["AAA"]["points"] == by(r)["BBB"]["points"] == 18       # both 18, one win each; AAA has the extra 2nd
    assert [d["driver"] for d in r["drivers"]] == ["AAA", "BBB"]


def test_a_full_tie_falls_back_to_driver_code_with_distinct_ranks():
    r = compute_standings(2099, [sess(1, "R", [row("ZZZ", 5, 10), row("AAA", 5, 10)])])
    assert [(d["driver"], d["standing"]) for d in r["drivers"]] == [("AAA", 1), ("ZZZ", 2)]


def test_a_mid_season_driver_appears_with_their_own_short_record_and_teams_are_ordered():
    r = compute_standings(2099, [
        sess(1, "R", [row("AAA", 1, 25, team="Red"), row("BBB", 2, 18, team="Blue")]),
        sess(2, "R", [row("AAA", 1, 25, team="Red"), row("CCC", 2, 18, team="Blue")]),           # CCC first appears in round 2
        sess(3, "R", [row("AAA", 1, 25, team="Red"), row("BBB", 2, 18, team="Green")]),          # BBB changes team
    ])
    d = by(r)
    assert d["CCC"]["races_started"] == 1
    assert d["BBB"]["teams"] == ["Blue", "Green"] and d["BBB"]["team"] == "Green"           # latest team, full history in order


def test_the_most_recent_name_wins_when_a_code_is_spelled_two_ways():
    r = compute_standings(2099, [
        sess(1, "R", [row("ANT", 1, 25, name="Andrea Kimi Antonelli")]),
        sess(2, "R", [row("ANT", 1, 25, name="Kimi Antonelli")]),
    ])
    assert by(r)["ANT"]["full_name"] == "Kimi Antonelli"


def test_coverage_states_the_last_round_and_any_gap_below_it():
    r = compute_standings(2099, [sess(1, "R", [row("AAA", 1, 25)]), sess(2, "S", [row("AAA", 1, 8)]), sess(4, "R", [row("AAA", 1, 25)])])
    c = r["coverage"]
    assert (c["races_counted"], c["sprints_counted"], c["sessions_counted"]) == (2, 1, 3)
    assert c["last_round_included"] == 4 and c["race_rounds_included"] == [1, 4]
    assert c["rounds_before_last_with_no_race_persisted"] == [2, 3]                # round 2 has only a sprint; round 3 nothing
    assert "after round" in c["note"]


def test_other_years_and_other_session_types_are_ignored_and_an_empty_season_is_none():
    docs = [sess(1, "R", [row("AAA", 1, 25)], year=2098), sess(1, "Q", [row("AAA", 1, 99)])]
    assert compute_standings(2099, docs) is None
    r = compute_standings(2098, docs)
    assert r["coverage"]["sessions_counted"] == 1 and by(r)["AAA"]["points"] == 25


def test_every_stat_states_which_session_types_it_counts():
    for stat in ("points", "wins", "podiums", "best_finish", "races_started", "races_finished", "standing"):
        assert RULES[stat]["session_types"] and RULES[stat]["definition"]
    assert RULES["points"]["session_types"] == ["R", "S"]
    assert all(RULES[s]["session_types"] == ["R"] for s in ("wins", "podiums", "best_finish", "races_started", "races_finished"))
    r = compute_standings(2099, [sess(1, "R", [row("AAA", 1, 25)])])
    assert r["rules"] == RULES                                           # the response carries the rules, not just the code


def test_standings_module_imports_with_every_heavy_dependency_blocked():
    assert_importable_with_blocked("saif1.standings", ["fastf1", "anthropic", "openai", "pandas", "numpy"])


# ------------------------------------------------------------ real persisted data

real = pytest.mark.skipif(not list(RESULTS.glob("2024_*_R.json")), reason="no persisted results present")


def load_year(year):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob(f"{year}_*.json")) if p.name[:4].isdigit()]


@real
def test_2024_standings_match_the_official_championship_top_five_points():
    r = compute_standings(2024, load_year(2024))
    top = [(d["standing"], d["driver"], d["points"]) for d in r["drivers"][:5]]
    assert top == [(1, "VER", 437.0), (2, "NOR", 374.0), (3, "LEC", 356.0), (4, "PIA", 292.0), (5, "SAI", 290.0)]


@real
def test_2024_race_only_stats_are_not_the_naive_all_session_numbers():
    d = by(compute_standings(2024, load_year(2024)))
    assert d["VER"]["races_started"] == 24 and d["NOR"]["races_started"] == 24     # not 30 (24 races + 6 sprints)
    assert d["VER"]["best_finish"] == 1 and d["SAI"]["races_started"] == 23           # Sainz missed a race (appendicitis)
    assert d["VER"]["podiums"] == 14 and d["VER"]["wins"] == 9                        # 18 in the naive count that included sprints
    assert d["VER"]["points_race"] + d["VER"]["points_sprint"] == d["VER"]["points"] == 437.0


@real
def test_2024_coverage_is_the_complete_season_and_2024_mid_season_drivers_are_present():
    r = compute_standings(2024, load_year(2024))
    c = r["coverage"]
    assert (c["races_counted"], c["sprints_counted"], c["last_round_included"]) == (24, 6, 24)
    assert c["rounds_before_last_with_no_race_persisted"] == []
    d = by(r)
    for code in ("COL", "BEA", "LAW", "DOO"):
        assert code in d and d[code]["races_started"] < 24
    assert by(r)["BEA"]["teams"] == ["Ferrari", "Haas F1 Team"]


@real
@pytest.mark.parametrize("year,expected", [
    (2023, [("VER", 575.0), ("PER", 285.0), ("HAM", 234.0), ("ALO", 206.0), ("LEC", 206.0)]),      # ALO/LEC level: countback decides
    (2025, [("NOR", 423.0), ("VER", 421.0), ("PIA", 410.0), ("RUS", 319.0), ("LEC", 242.0)]),
])
def test_other_complete_seasons_match_the_official_points(year, expected):
    r = compute_standings(year, load_year(year))
    assert [(d["driver"], d["points"]) for d in r["drivers"][:5]] == expected


@real
def test_a_partial_season_says_so():
    r = compute_standings(2026, load_year(2026))
    c = r["coverage"]
    assert c["last_round_included"] == max(c["race_rounds_included"]) and c["sessions_counted"] == c["races_counted"] + c["sprints_counted"]


# ------------------------------------------------------------ the route

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from saif1.api.app import create_app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(RESULTS))


@real
def test_route_serves_the_same_numbers(client):
    body = client.get("/seasons/2024/standings").json()
    assert body == compute_standings(2024, load_year(2024))
    assert body["year"] == 2024 and set(body) == {"year", "coverage", "rules", "drivers"}


@real
def test_route_orders_drivers_by_standing_and_carries_every_documented_field(client):
    drivers = client.get("/seasons/2024/standings").json()["drivers"]
    assert [d["standing"] for d in drivers] == list(range(1, len(drivers) + 1))
    assert [d["points"] for d in drivers] == sorted((d["points"] for d in drivers), reverse=True)
    assert set(drivers[0]) == {"standing", "driver", "full_name", "team", "teams", "points", "points_race", "points_sprint",
                               "wins", "podiums", "best_finish", "races_started", "races_finished"}


def test_route_404s_for_an_unknown_season_and_422s_for_a_bad_year(client):
    assert client.get("/seasons/1999/standings").status_code == 404
    assert client.get("/seasons/abc/standings").status_code == 422


def test_route_reflects_an_in_place_overwrite_which_a_correction_pass_would_do(tmp_path):
    f = tmp_path / "2099_01_test-gp_R.json"
    doc = {"schema_version": "1.4", **sess(1, "R", [row("AAA", 1, 25), row("BBB", 2, 18)]),
           "session": {"year": 2099, "round_number": 1, "event_name": "Test GP", "session_type": "R", "session_date": "2099-01-01T13:00:00"}}
    f.write_text(json.dumps(doc), encoding="utf-8")
    c = TestClient(create_app(tmp_path))
    assert [d["driver"] for d in c.get("/seasons/2099/standings").json()["drivers"]] == ["AAA", "BBB"]
    doc["drivers"] = [row("AAA", 2, 18), row("BBB", 1, 25)]                                # a post-race penalty swaps them, file overwritten in place
    f.write_text(json.dumps(doc) + " ", encoding="utf-8")                                   # (size differs, so the cache signature changes)
    assert [d["driver"] for d in c.get("/seasons/2099/standings").json()["drivers"]] == ["BBB", "AAA"]
