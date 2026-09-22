"""Unit tests for analysis.race_control, analysis.pit_context and
strategy.build_position_progression on synthetic data (no live FastF1)."""

from __future__ import annotations

import json

import pandas as pd

from saif1.analysis.pit_context import pit_stops_with_conditions
from saif1.analysis.race_control import extract_race_control_messages, is_notable_message
from saif1.analysis.strategy import build_position_progression
from tests.conftest import make_laps

ROSTER = [
    {"driver": "AAA", "driver_number": "1"},
    {"driver": "BBB", "driver_number": "22"},
    {"driver": "CCC", "driver_number": "3"},
]


def _messages(rows):
    defaults = {"Status": None, "Flag": None, "Scope": None, "Sector": float("nan"), "RacingNumber": None, "Lap": 1}
    return pd.DataFrame([{**defaults, **r} for r in rows])


def _row(message, **kw):
    return {"Time": pd.Timestamp("2024-03-02T15:00:00"), "Category": "Other", "Message": message, **kw}


# --- extract_race_control_messages ---


def test_racing_number_resolves_to_the_roster_code():
    df = _messages([_row("BLUE FLAG", Category="Flag", Flag="BLUE", Scope="Driver", RacingNumber="22")])
    assert extract_race_control_messages(df, ROSTER)[0]["drivers"] == ["BBB"]


def test_codes_in_text_are_found_when_there_is_no_racing_number():
    df = _messages([_row("FIA STEWARDS: 5 SECOND TIME PENALTY FOR CAR 1 (AAA) - CAUSING A COLLISION")])
    assert extract_race_control_messages(df, ROSTER)[0]["drivers"] == ["AAA"]


def test_two_drivers_in_one_message_and_no_duplicate_when_number_and_text_agree():
    df = _messages([
        _row("TURN 1 INCIDENT INVOLVING CARS 1 (AAA) AND 22 (BBB) NOTED"),
        _row("CAR 3 (CCC) OFF TRACK", RacingNumber="3"),
    ])
    records = extract_race_control_messages(df, ROSTER)
    assert records[0]["drivers"] == ["AAA", "BBB"]
    assert records[1]["drivers"] == ["CCC"]


def test_parenthesised_non_driver_words_never_become_drivers():
    df = _messages([_row("CAR 1 (AAA) LAP DELETED - TRACK LIMITS AT TURN 9 LAP 31 14:52:46 (PIT)")])
    assert extract_race_control_messages(df, ROSTER)[0]["drivers"] == ["AAA"]


def test_a_code_not_on_the_roster_is_not_attributed():
    df = _messages([_row("CAR 99 (ZZZ) NOTED")])
    assert extract_race_control_messages(df, ROSTER)[0]["drivers"] == []


def test_missing_values_become_none_and_the_record_is_json_safe():
    df = _messages([_row("PINK HEAD PADDING MATERIAL MUST BE USED", Lap=float("nan"))])
    record = extract_race_control_messages(df, ROSTER)[0]
    assert record["lap"] is None and record["sector"] is None and record["flag"] is None
    assert record["racing_number"] is None and record["status"] is None
    json.dumps(record, allow_nan=False)


def test_typed_fields_lap_sector_time_are_plain_python():
    df = _messages([_row("YELLOW IN TRACK SECTOR 7", Category="Flag", Flag="YELLOW", Scope="Sector", Sector=7.0, Lap=3)])
    record = extract_race_control_messages(df, ROSTER)[0]
    assert record["sector"] == 7 and isinstance(record["sector"], int)
    assert record["lap"] == 3 and isinstance(record["lap"], int)
    assert record["time"] == "2024-03-02T15:00:00"


def test_order_is_preserved_and_text_is_verbatim_even_with_replacement_characters():
    df = _messages([_row("B FIRST"), _row("A SECOND � ESCAPE ROAD")])
    records = extract_race_control_messages(df, ROSTER)
    assert [r["message"] for r in records] == ["B FIRST", "A SECOND � ESCAPE ROAD"]


def test_no_messages_is_an_empty_list():
    assert extract_race_control_messages(None, ROSTER) == []
    assert extract_race_control_messages(_messages([]), ROSTER) == []


# --- build_position_progression ---


def _progression_laps():
    rows = []
    for lap in range(1, 6):
        rows.append({"Driver": "AAA", "LapNumber": lap, "Position": 1})
    for lap in (2, 3, 5):  # BBB: starts on lap 2 and has no row for lap 4
        rows.append({"Driver": "BBB", "LapNumber": lap, "Position": 2})
    rows.append({"Driver": "CCC", "LapNumber": 1, "Position": None})
    return make_laps(rows)


def test_progression_is_compact_and_indexed_from_first_lap():
    progression = {p["driver"]: p for p in build_position_progression(_progression_laps(), ["AAA", "BBB", "CCC"])}
    assert progression["AAA"] == {"driver": "AAA", "first_lap": 1, "positions": [1, 1, 1, 1, 1]}
    assert progression["BBB"]["first_lap"] == 2


def test_progression_gap_lap_is_none_and_does_not_shift_later_laps():
    bbb = next(p for p in build_position_progression(_progression_laps(), ["BBB"]))
    assert bbb["positions"] == [2, 2, None, 2]  # laps 2,3,(4 missing),5


def test_progression_missing_position_is_none_and_driver_without_laps_is_omitted():
    progression = build_position_progression(_progression_laps(), ["CCC", "DDD"])
    assert progression == [{"driver": "CCC", "first_lap": 1, "positions": [None]}]


# --- pit_stops_with_conditions ---


def _result(pit_stops, detail):
    return {
        "pit_stops": pit_stops,
        "lap_exclusions": [
            {"driver": driver, "excluded_laps_detail": [{"lap_number": lap, "reasons": reasons} for lap, reasons in laps.items()]}
            for driver, laps in detail.items()
        ],
    }


def _stop(driver, in_lap):
    return {"driver": driver, "in_lap": in_lap, "compound_before": "SOFT", "compound_after": "HARD", "pit_lane_time_s": 22.0}


def test_stop_under_safety_car_versus_green():
    result = _result(
        [_stop("AAA", 10), _stop("BBB", 20)],
        {
            "AAA": {10: ["pit_in", "inaccurate", "safety_car"], 11: ["pit_out", "safety_car"]},
            "BBB": {20: ["pit_in"], 21: ["pit_out"]},
        },
    )
    aaa, bbb = pit_stops_with_conditions(result)
    assert aaa["neutralisation_on_in_lap"] == "safety_car"
    assert aaa["conditions_on_in_lap"] == ["safety_car"] and aaa["conditions_on_out_lap"] == ["safety_car"]
    assert bbb["neutralisation_on_in_lap"] == "none"
    assert bbb["conditions_on_in_lap"] == [] and bbb["conditions_on_out_lap"] == []


def test_red_flag_outranks_safety_car_and_yellow_alone_is_not_a_neutralisation():
    result = _result(
        [_stop("AAA", 1), _stop("BBB", 5), _stop("CCC", 9)],
        {
            "AAA": {1: ["pit_in", "red_flag", "safety_car", "yellow_flag"]},
            "BBB": {5: ["pit_in", "yellow_flag"]},
            "CCC": {9: ["pit_in", "virtual_safety_car"]},
        },
    )
    aaa, bbb, ccc = pit_stops_with_conditions(result)
    assert aaa["neutralisation_on_in_lap"] == "red_flag"
    assert aaa["conditions_on_in_lap"] == ["red_flag", "safety_car", "yellow_flag"]  # fixed report order
    assert bbb["neutralisation_on_in_lap"] == "none" and bbb["conditions_on_in_lap"] == ["yellow_flag"]
    assert ccc["neutralisation_on_in_lap"] == "virtual_safety_car"


def test_a_missing_lap_entry_is_unknown_never_green():
    result = _result([_stop("AAA", 10)], {"AAA": {}})
    stop = pit_stops_with_conditions(result)[0]
    assert stop["neutralisation_on_in_lap"] == "unknown"
    assert stop["conditions_on_in_lap"] is None and stop["conditions_on_out_lap"] is None


def test_a_stop_with_no_out_lap_has_unknown_out_lap_conditions():
    result = _result([_stop("AAA", 10)], {"AAA": {10: ["pit_in"]}})  # retired in the pits: no lap 11
    stop = pit_stops_with_conditions(result)[0]
    assert stop["conditions_on_in_lap"] == [] and stop["conditions_on_out_lap"] is None


def test_original_fields_are_carried_unchanged_and_the_input_is_not_mutated():
    result = _result([_stop("AAA", 10)], {"AAA": {10: ["pit_in", "safety_car"]}})
    before = json.dumps(result, sort_keys=True)
    stop = pit_stops_with_conditions(result)[0]
    assert {k: stop[k] for k in ("driver", "in_lap", "compound_before", "compound_after", "pit_lane_time_s")} == _stop("AAA", 10)
    assert json.dumps(result, sort_keys=True) == before


def test_every_real_pit_stop_has_an_in_lap_entry_so_none_is_ever_unknown():
    """The invariant the module relies on, checked over all 1018 real stops."""
    from saif1.config import DEFAULT_RESULTS_DIR

    total = 0
    for path in sorted(DEFAULT_RESULTS_DIR.glob("[0-9][0-9][0-9][0-9]_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for stop in pit_stops_with_conditions(data):
            total += 1
            assert stop["neutralisation_on_in_lap"] != "unknown", (path.name, stop)
            assert stop["conditions_on_in_lap"] is not None
    assert total >= 1018  # the original 33 sessions alone had 1018


# --- is_notable_message ---


def _notable(message, **kw):
    record = {"category": "Other", "flag": None, "message": message, "scope": None}
    return is_notable_message({**record, **kw})


def test_notable_rule_keeps_penalties_investigations_deleted_laps_and_safety_car_events():
    assert _notable("FIA STEWARDS: 5 SECOND TIME PENALTY FOR CAR 55 (SAI)")
    assert _notable("INCIDENT INVOLVING CARS 1 (AAA) AND 2 (BBB) UNDER INVESTIGATION")
    assert _notable("TURN 1 INCIDENT NOTED")
    assert _notable("CAR 44 (HAM) TIME 1:16.855 DELETED - TRACK LIMITS AT TURN 10 LAP 58")
    assert _notable("SAFETY CAR DEPLOYED", category="SafetyCar")
    assert _notable("VIRTUAL SAFETY CAR DEPLOYED", category="SafetyCar")
    assert _notable("RED FLAG", category="Flag", flag="RED", scope="Track")
    assert _notable("CHEQUERED FLAG", category="Flag", flag="CHEQUERED")
    assert _notable("RACE WILL RESUME AT 15:44")
    assert _notable("ORDER FOR RESTART: 16, 81")


def test_notable_rule_drops_routine_traffic():
    assert not _notable("WAVED BLUE FLAG FOR CAR 77 (BOT) TIMED AT 16:37:27", category="Flag", flag="BLUE", scope="Driver")
    assert not _notable("YELLOW IN TRACK SECTOR 7", category="Flag", flag="YELLOW", scope="Sector")
    assert not _notable("CLEAR IN TRACK SECTOR 7", category="Flag", flag="CLEAR", scope="Sector")
    assert not _notable("DRS DISABLED", category="Drs")
    assert not _notable("GREEN LIGHT - PIT EXIT OPEN", category="Flag", flag="GREEN", scope="Track")
    assert not _notable("PIT EXIT CLOSED")
    assert not _notable("RISK OF RAIN FOR F1 RACE IS 0%")
