"""Schema 1.4 (Milestone 4 review): gap arrays from public lap data, the
official-style fastest lap, the session-status timeline, tyre age at each stop,
and the driver fields Points / Laps / Time - unit tests on synthetic data, and
tests on the real regenerated files."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from saif1.agent import tools as agent_tools
from saif1.agent.tools import TOOLS
from saif1.analysis.strategy import (
    build_gap_progression,
    build_position_progression,
    extract_pit_stops,
    extract_session_status,
    fastest_lap,
)
from saif1.config import DEFAULT_RESULTS_DIR
from tests.conftest import assert_importable_with_blocked, make_laps


def _t(seconds):
    return pd.to_timedelta(seconds, unit="s")


def _row(driver, lap, time_s, position, **kw):
    return {"Driver": driver, "LapNumber": lap, "Time": _t(time_s) if time_s is not None else pd.NaT, "Position": position, **kw}


# --- build_gap_progression ---


def _three_car_race():
    # lap 1: A(1) 100s, B(2) 102s, C(3) 105s; lap 2: A 200, B 203, C 207
    return make_laps([
        _row("AAA", 1, 100.0, 1), _row("AAA", 2, 200.0, 1),
        _row("BBB", 1, 102.0, 2), _row("BBB", 2, 203.0, 2),
        _row("CCC", 1, 105.0, 3), _row("CCC", 2, 207.0, 3),
    ])


def test_gaps_are_lap_completion_time_differences_to_the_car_ahead_and_the_leader():
    gaps = {g["driver"]: g for g in build_gap_progression(_three_car_race(), ["AAA", "BBB", "CCC"])}
    assert gaps["AAA"]["gap_ahead_s"] == [None, None]           # the leader has no car ahead
    assert gaps["AAA"]["gap_leader_s"] == [0.0, 0.0]            # and is 0.0 behind himself
    assert gaps["BBB"]["gap_ahead_s"] == [2.0, 3.0] and gaps["BBB"]["gap_leader_s"] == [2.0, 3.0]
    assert gaps["CCC"]["gap_ahead_s"] == [3.0, 4.0]             # to BBB, not to the leader
    assert gaps["CCC"]["gap_leader_s"] == [5.0, 7.0]


def test_gaps_are_index_aligned_with_position_progression():
    laps = make_laps([
        _row("AAA", 1, 100.0, 1), _row("AAA", 2, 200.0, 1), _row("AAA", 3, 300.0, 1),
        _row("BBB", 2, 203.0, 2), _row("BBB", 3, 304.0, 2),      # first lap 2
        _row("CCC", 1, 105.0, None), _row("CCC", 2, None, 3),    # missing position / time
    ])
    codes = ["AAA", "BBB", "CCC", "ZZZ"]
    positions = {p["driver"]: p for p in build_position_progression(laps, codes)}
    gaps = {g["driver"]: g for g in build_gap_progression(laps, codes)}
    assert set(gaps) == set(positions) == {"AAA", "BBB", "CCC"}  # ZZZ has no laps: omitted from both
    for driver in positions:
        assert gaps[driver]["first_lap"] == positions[driver]["first_lap"]
        assert len(gaps[driver]["gap_ahead_s"]) == len(gaps[driver]["gap_leader_s"]) == len(positions[driver]["positions"])


def test_a_missing_time_or_position_is_none_and_never_shifts_later_laps():
    laps = make_laps([
        _row("AAA", 1, 100.0, 1), _row("AAA", 2, 200.0, 1), _row("AAA", 3, 300.0, 1),
        _row("BBB", 1, 102.0, 2), _row("BBB", 2, None, 2), _row("BBB", 3, 304.0, 2),
    ])
    bbb = next(g for g in build_gap_progression(laps, ["AAA", "BBB"]) if g["driver"] == "BBB")
    assert bbb["gap_ahead_s"] == [2.0, None, 4.0]


def test_a_lapped_car_has_no_numeric_gap_to_the_car_that_lapped_it():
    """LAP: A finishes lap 2 at 200 and lap 3 at 300; B finishes lap 2 at 310,
    i.e. AFTER A completed lap 3 - a lap down. The stream says "1L"; so do we (None)."""
    laps = make_laps([
        _row("AAA", 1, 100.0, 1), _row("AAA", 2, 200.0, 1), _row("AAA", 3, 300.0, 1),
        _row("BBB", 1, 130.0, 2), _row("BBB", 2, 310.0, 2),
    ])
    bbb = next(g for g in build_gap_progression(laps, ["AAA", "BBB"]) if g["driver"] == "BBB")
    assert bbb["gap_ahead_s"] == [30.0, None] and bbb["gap_leader_s"] == [30.0, None]


def test_the_final_lap_of_the_car_ahead_can_only_report_the_difference():
    laps = make_laps([_row("AAA", 1, 100.0, 1), _row("BBB", 1, 130.0, 2)])
    bbb = next(g for g in build_gap_progression(laps, ["AAA", "BBB"]) if g["driver"] == "BBB")
    assert bbb["gap_ahead_s"] == [30.0]  # no lap 2 for AAA: nothing to test lapping against


def test_a_red_flag_lap_has_no_gap_because_a_stoppage_sits_inside_it():
    laps = make_laps([
        _row("AAA", 1, 100.0, 1, TrackStatus="1"), _row("AAA", 2, 1100.0, 1, TrackStatus="5"),
        _row("BBB", 1, 102.0, 2, TrackStatus="1"), _row("BBB", 2, 2009.0, 2, TrackStatus="5"),
    ])
    bbb = next(g for g in build_gap_progression(laps, ["AAA", "BBB"]) if g["driver"] == "BBB")
    assert bbb["gap_ahead_s"] == [2.0, None]


def test_gaps_are_rounded_to_milliseconds_and_json_safe():
    laps = make_laps([_row("AAA", 1, 100.0, 1), _row("BBB", 1, 100.12345, 2)])
    bbb = next(g for g in build_gap_progression(laps, ["AAA", "BBB"]) if g["driver"] == "BBB")
    assert bbb["gap_ahead_s"] == [0.123]
    json.dumps(build_gap_progression(laps, ["AAA", "BBB"]), allow_nan=False)


# --- fastest_lap / session status / pit tyre fields ---


def test_fastest_lap_ignores_deleted_laps_and_laps_without_a_time():
    laps = make_laps([
        {"Driver": "AAA", "LapNumber": 3, "LapTime": 88.0, "Deleted": True},
        {"Driver": "BBB", "LapNumber": 5, "LapTime": 89.5},
        {"Driver": "CCC", "LapNumber": 2, "LapTime": None},
        {"Driver": "AAA", "LapNumber": 4, "LapTime": 90.1},
    ])
    assert fastest_lap(laps) == {"driver": "BBB", "lap_number": 5, "lap_time_s": 89.5}
    assert fastest_lap(make_laps([{"Driver": "AAA", "LapNumber": 1, "LapTime": None}])) is None


def test_session_status_becomes_seconds_and_text():
    df = pd.DataFrame({"Time": [_t(10.5), _t(3300.0)], "Status": ["Inactive", "Aborted"]})
    assert extract_session_status(df) == [{"time_s": 10.5, "status": "Inactive"}, {"time_s": 3300.0, "status": "Aborted"}]
    assert extract_session_status(None) == [] and extract_session_status(df.iloc[0:0]) == []


def test_pit_stops_carry_tyre_age_and_freshness_at_the_in_lap_and_out_lap():
    laps = make_laps([
        {"Driver": "AAA", "LapNumber": 10, "PitInTime": 900.0, "TyreLife": 18, "FreshTyre": False, "Compound": "SOFT"},
        {"Driver": "AAA", "LapNumber": 11, "PitOutTime": 925.0, "TyreLife": 1, "FreshTyre": True, "Compound": "HARD"},
    ])
    stop = extract_pit_stops(laps)[0]
    assert (stop["tyre_life_in_lap"], stop["fresh_before"]) == (18, False)
    assert (stop["tyre_life_out_lap"], stop["fresh_after"]) == (1, True)
    assert isinstance(stop["tyre_life_in_lap"], int) and isinstance(stop["fresh_after"], bool)


def test_a_stop_with_no_out_lap_has_null_out_lap_tyre_fields():
    laps = make_laps([{"Driver": "AAA", "LapNumber": 10, "PitInTime": 900.0, "TyreLife": 18, "FreshTyre": True}])
    stop = extract_pit_stops(laps)[0]
    assert stop["tyre_life_out_lap"] is None and stop["fresh_after"] is None and stop["tyre_life_in_lap"] == 18


# --- the real regenerated files ---

YEAR = 2024


def test_every_file_is_schema_1_4_methodology_1_7_0_with_the_new_sections():
    from saif1.persistence import METHODOLOGY_VERSION, SCHEMA_VERSION

    assert (SCHEMA_VERSION, METHODOLOGY_VERSION) == ("1.4", "1.7.0")
    for path in sorted(DEFAULT_RESULTS_DIR.glob("[0-9][0-9][0-9][0-9]_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["schema_version"] == "1.4" and data["provenance"]["saif1_methodology_version"] == "1.7.0", path.name
        for key in ("gap_progression", "session_status", "fastest_lap"):
            assert key in data, (path.name, key)
        assert all({"points", "laps_completed", "finish_time_s"} <= set(d) for d in data["drivers"]), path.name
        assert all({"tyre_life_in_lap", "fresh_before", "tyre_life_out_lap", "fresh_after"} <= set(s) for s in data["pit_stops"]), path.name


def test_gap_arrays_are_aligned_with_position_progression_in_every_real_file():
    for path in sorted(DEFAULT_RESULTS_DIR.glob("[0-9][0-9][0-9][0-9]_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        positions = {p["driver"]: p for p in data["position_progression"]}
        gaps = {g["driver"]: g for g in data["gap_progression"]}
        assert set(gaps) == set(positions), path.name
        for driver, g in gaps.items():
            assert g["first_lap"] == positions[driver]["first_lap"], (path.name, driver)
            assert len(g["gap_ahead_s"]) == len(g["gap_leader_s"]) == len(positions[driver]["positions"]), (path.name, driver)


def test_the_leader_is_zero_behind_the_leader_and_has_no_car_ahead_in_real_data():
    data = json.loads((DEFAULT_RESULTS_DIR / "2024_01_bahrain-grand-prix_R.json").read_text(encoding="utf-8"))
    positions = {p["driver"]: p["positions"] for p in data["position_progression"]}
    gaps = {g["driver"]: g for g in data["gap_progression"]}
    for driver, g in gaps.items():
        for i, pos in enumerate(positions[driver]):
            if pos == 1:
                assert g["gap_leader_s"][i] == 0.0 and g["gap_ahead_s"][i] is None
            elif g["gap_leader_s"][i] is not None:
                assert g["gap_leader_s"][i] >= g["gap_ahead_s"][i] >= 0 or g["gap_ahead_s"][i] is None


def test_get_gaps_returns_explicit_lap_rows_and_trims():
    result = agent_tools.get_gaps(YEAR, 8, "R", "PIA")
    assert result.status == "ok" and result.data["driver"] == "PIA"
    first = result.data["laps"][0]
    assert (first["lap"], first["gap_ahead_s"], first["gap_leader_s"]) == (1, None, None)  # lap 1 carries the red flag
    assert "red_flag" in first["conditions"]
    trimmed = agent_tools.get_gaps(YEAR, 8, "R", "PIA", start_lap=10, end_lap=12).data["laps"]
    assert [row["lap"] for row in trimmed] == [10, 11, 12]
    assert len(json.dumps(result.data)) < 8_000  # 6.3 KB with the definition and per-lap conditions


def test_get_gaps_refusals_and_required_driver():
    assert agent_tools.get_gaps(YEAR, 12, "R", "GAS").reason == "driver_did_not_run"
    assert agent_tools.get_gaps(YEAR, 12, "R", "ZZZ").reason == "driver_not_in_session"
    assert agent_tools.get_gaps(2099, 1, "R", "VER").reason == "session_not_persisted"
    assert TOOLS["get_gaps"].input_schema["driver"]["required"] is True
    with pytest.raises(TypeError):
        agent_tools.get_gaps(YEAR, 8, "R")  # driver is required


def test_a_lapped_driver_has_null_gaps_in_real_data():
    laps = agent_tools.get_gaps(YEAR, 8, "R", "SAR").data["laps"]  # lapped at Monaco
    assert any(row["gap_leader_s"] is None for row in laps[10:]) and any(row["gap_leader_s"] is not None for row in laps)


def test_session_summary_carries_stoppages_fastest_lap_and_the_new_driver_fields():
    monaco = agent_tools.get_session_summary(YEAR, 8, "R").data
    assert len(monaco["stoppages"]) == 1 and monaco["stoppages"][0]["status"] == "Aborted"
    assert monaco["fastest_lap"] == {"driver": "HAM", "lap_number": 63, "lap_time_s": 74.165}
    drivers = {d["driver"]: d for d in monaco["drivers"]}
    assert drivers["LEC"]["points"] == 25.0 and drivers["PIA"]["points"] == 18.0
    assert drivers["LEC"]["laps_completed"] == 78 and drivers["TSU"]["laps_completed"] == 77
    assert drivers["LEC"]["finish_time_s"] == 8595.554 and drivers["PIA"]["finish_time_s"] == 7.152
    australia_2023 = agent_tools.get_session_summary(2023, 3, "R").data
    assert len(australia_2023["stoppages"]) == 3  # three red-flag stoppages (the four "RED FLAG" messages are not stoppages)


def test_points_are_present_for_the_race_and_a_race_win_scores_25():
    miami = {d["driver"]: d for d in agent_tools.get_session_summary(YEAR, 6, "R").data["drivers"]}
    assert miami["NOR"]["finish_position"] == 1 and miami["NOR"]["points"] == 25.0


def test_pit_stop_tyre_fields_in_real_data():
    stops = agent_tools.get_pit_stops(YEAR, 8, "R", driver="SAR").data
    assert (stops[1]["tyre_life_in_lap"], stops[1]["fresh_before"], stops[1]["tyre_life_out_lap"], stops[1]["fresh_after"]) == (57, False, 1, True)
    with_conditions = agent_tools.get_pit_stop_conditions(YEAR, 8, "R", driver="SAR").data["stops"]
    assert with_conditions[1]["tyre_life_in_lap"] == 57  # carried through the join unchanged


def test_new_tool_descriptions_name_their_keys():
    summary = agent_tools.get_session_summary(YEAR, 8, "R").data
    for key in ("stoppages", "fastest_lap", "points", "laps_completed", "finish_time_s"):
        assert key in TOOLS["get_session_summary"].description
    for key in summary["fastest_lap"]:
        assert key in TOOLS["get_session_summary"].description
    gaps = agent_tools.get_gaps(YEAR, 8, "R", "PIA").data
    for key in ("driver", "laps", *gaps["laps"][0]):
        assert key in TOOLS["get_gaps"].description
    for key in ("tyre_life_in_lap", "fresh_before", "tyre_life_out_lap", "fresh_after"):
        assert key in TOOLS["get_pit_stops"].description and key in TOOLS["get_pit_stop_conditions"].description


def test_no_persisted_file_or_module_depends_on_the_private_fastf1_api():
    import pathlib

    import re

    pattern = re.compile(r"^\s*(import fastf1\.api|from fastf1 import .*api|from fastf1\.api import)", re.MULTILINE)
    for path in pathlib.Path("src").rglob("*.py"):
        assert not pattern.search(path.read_text(encoding="utf-8")), path


def test_tools_still_import_without_fastf1():
    assert_importable_with_blocked("saif1.agent.tools", ["fastf1"])


# --- Sonnet-review direction, ruling 2: the definition and the lap's condition travel with the gap ---


def test_the_definition_is_in_every_get_gaps_response_and_the_agreement_distribution_is_in_the_description():
    from saif1.agent.measurement_notes import GAP_AGREEMENT, GAP_DEFINITION

    data = agent_tools.get_gaps(YEAR, 8, "R", "PIA", start_lap=10, end_lap=10).data
    assert data["definition"] == GAP_DEFINITION and "not the live-timing interval" in data["definition"]
    description = TOOLS["get_gaps"].description
    for figure in ("58,071", "80.6%", "87.7%", "95.7%", "99.0%", "1,773"):
        assert figure in description, figure
    assert GAP_AGREEMENT in description and "NOT the live-timing interval" in description


def test_each_gap_row_carries_its_own_laps_conditions_from_lap_exclusions():
    rows = {r["lap"]: r for r in agent_tools.get_gaps(YEAR, 8, "R", "PIA").data["laps"]}
    assert rows[1]["conditions"] == ["red_flag", "safety_car", "yellow_flag"]
    assert rows[2]["conditions"] == ["safety_car"]
    assert rows[10]["conditions"] == []            # a green lap: no entry in excluded_laps_detail means none of the four
    for r in rows.values():
        assert isinstance(r["conditions"], list)


def test_a_lap_absent_from_excluded_laps_detail_is_green_for_every_flagged_lap_in_every_real_file():
    """The premise of `conditions == []`: every flagged (policy, lap) entry is listed."""
    import json as _json

    checked = 0
    for path in sorted(DEFAULT_RESULTS_DIR.glob("[0-9][0-9][0-9][0-9]_*.json")):
        data = _json.loads(path.read_text(encoding="utf-8"))
        for e in data["lap_exclusions"]:
            listed = {x["lap_number"]: set(x["reasons"]) for x in e["excluded_laps_detail"]}
            for policy in e["policies"].values():
                for reason in ("red_flag", "safety_car", "virtual_safety_car", "yellow_flag"):
                    for lap in policy["excluded_by_reason"][reason]["lap_numbers"]:
                        checked += 1
                        assert reason in listed.get(lap, ()), (path.name, e["driver"], lap, reason)
    assert checked > 10_000


def test_a_bound_gap_value_carries_its_definition_into_the_answer_text_by_code():
    from saif1.agent import question_mode as qm
    from saif1.agent.measurement_notes import GAP_DEFINITION
    from tests.test_agent_investigator import _FakeClient, _response, _tool_use_block

    args = {"year": YEAR, "round_number": 8, "session_type": "R", "driver": "PIA"}
    finding = {
        "claim_template": "The driver was {gap}s behind the leader on the lap.",
        "supporting_values": {"gap": {"value": 0.684, "of": {"tool": "get_gaps", "arguments": args}, "path": ["laps", 1, "gap_leader_s"]}},
        "derived_values": [], "tool_calls": [{"tool": "get_gaps", "arguments": args}], "caveats": [],
    }
    client = _FakeClient([
        _response("tool_use", [_tool_use_block("c1", "get_gaps", args)]),
        _response("tool_use", [_tool_use_block("s1", "submit_answer", {"finding": finding})]),
    ])
    run = qm.answer_question(YEAR, 8, "R", "How far behind was he?", model="test-model", client=client, cost_per_mtok={"input": 0.0, "output": 0.0})
    assert run.answer["status"] == "answered" and GAP_DEFINITION in run.answer["text"]
    plain = qm.answer_question(YEAR, 12, "R", "x", model="test-model", cost_per_mtok={"input": 0.0, "output": 0.0},
                               client=_FakeClient([_response("tool_use", [_tool_use_block("s1", "submit_declination", {"decline_reason": "off_topic"})])]))
    assert GAP_DEFINITION not in plain.answer["text"]


def test_a_finding_that_binds_a_gap_value_gets_the_definition_as_a_rendered_caveat():
    from saif1.agent.investigator import Finding, _with_measurement_notes
    from saif1.agent.measurement_notes import GAP_DEFINITION

    with_gap = Finding(claim="c", supporting_values={"g": {"value": 1.0, "tool": "get_gaps", "path": "p"}}, derived_values={}, tool_calls=[], caveats=["x"])
    out = _with_measurement_notes(with_gap)
    assert out.caveats == ["x", GAP_DEFINITION] and out.caveat_templates[-1] == GAP_DEFINITION
    assert _with_measurement_notes(out).caveats == out.caveats           # idempotent
    without = Finding(claim="c", supporting_values={"g": {"value": 1.0, "tool": "get_race_pace", "path": "p"}}, derived_values={}, tool_calls=[], caveats=[])
    assert _with_measurement_notes(without) is without


# --- ruling 1: identifier guidance is a GENERAL rule with generic examples ---


def test_the_identifier_guidance_is_general_and_encodes_no_eval_item():
    import json as _json
    from pathlib import Path as _Path

    from saif1.agent import question_mode as qm

    prompt = qm._QUESTION_SYSTEM_PROMPT
    start = prompt.index("A name, code or year that the QUESTION supplies")
    end = prompt.index("For submit_answer and submit_premise_rejection the finding follows")
    guidance = prompt[start:end]
    for needle in ("bind it", "{driver_name}", "{team_name}", "{year}", "{round_number}", "never the driver's name spelled out", "proves the driver is really in this session's roster"):
        assert needle in guidance, needle
    eval_set = _json.loads((_Path(__file__).resolve().parents[1] / "evals" / "eval_set.json").read_text(encoding="utf-8"))
    forbidden = set()
    for q in eval_set["questions"]:
        for fact in q["ground_truth"].get("facts", []):
            for value in ([fact["value"]] if not isinstance(fact["value"], list) else fact["value"]):
                if isinstance(value, str) and len(value) > 3 and value not in {"Finished", "Retired", "Lapped", "HARD", "SOFT"}:
                    forbidden.add(value.lower())
        words = q["question"].replace("?", "").replace(",", "").split()
        forbidden.update(w.lower() for w in words[1:] if w[:1].isupper() and len(w) > 4 and w not in {"Grand", "Prix"})
    lowered = guidance.lower()
    leaked = sorted(w for w in forbidden if w in lowered)
    assert leaked == [], leaked
