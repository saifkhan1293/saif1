"""Milestone 3 tools: race control messages, position progression, and pit
stops against track conditions - exercised against the REAL regenerated
(schema 1.2) files in data/results/, fully offline.

Real, verified facts relied on:
  - Monaco (round 8, R): OCO got "10 SECOND TIME PENALTY ... (OCO) - CAUSING A
    COLLISION" on lap 8; 65 blue-flag messages exist; SAR pitted on lap 1 (red
    flag) and lap 57 (green).
  - British GP (round 12, R): VER was P5 on lap 20; GAS did not start (no laps).
  - Miami Sprint (round 6, S): the Safety Car was out on laps 1-3 and 37 of 38
    stops were made under it.
  - Abu Dhabi (round 24, R): five "SECOND TIME PENALTY" messages.
"""

from __future__ import annotations

import json

import pytest

from saif1.agent import tools as agent_tools
from saif1.agent.tools import TOOLS
from saif1.config import DEFAULT_RESULTS_DIR
from tests.conftest import assert_importable_with_blocked

YEAR = 2024
BAHRAIN_ROUND, MONACO_ROUND, BRITISH_ROUND, CANADIAN_ROUND = 1, 8, 12, 9


# --- get_race_control_messages ---


def test_race_control_driver_filter_finds_a_penalty_that_carries_no_racing_number():
    result = agent_tools.get_race_control_messages(YEAR, MONACO_ROUND, "R", driver="OCO")
    assert result.status == "ok"
    penalties = [m for m in result.data["messages"] if "TIME PENALTY" in m["message"]]
    assert len(penalties) == 1
    assert penalties[0]["lap"] == 8 and penalties[0]["racing_number"] is None
    assert penalties[0]["message"].startswith("FIA STEWARDS: 10 SECOND TIME PENALTY FOR CAR 31 (OCO)")
    assert penalties[0]["drivers"] == ["OCO"]


def test_race_control_session_wide_returns_notable_messages_and_counts_the_rest():
    lean = agent_tools.get_race_control_messages(YEAR, MONACO_ROUND, "R").data
    full = agent_tools.get_race_control_messages(YEAR, MONACO_ROUND, "R", include_routine=True).data
    assert lean["scope"] == "notable_only" and full["scope"] == "everything_in_scope"
    assert full["omitted"] == {"count": 0, "by_category": {}, "by_flag": {}}
    assert len(full["messages"]) == len(lean["messages"]) + lean["omitted"]["count"]
    assert lean["omitted"]["by_flag"]["BLUE"] == 65
    assert sum(lean["omitted"]["by_category"].values()) == lean["omitted"]["count"] == sum(lean["omitted"]["by_flag"].values())
    # nothing is lost: kept + omitted is exactly the persisted list, in order
    assert [m for m in full["messages"] if m in lean["messages"]] == lean["messages"]


def test_race_control_notable_read_keeps_the_stewards_words_and_drops_routine_traffic():
    lean = agent_tools.get_race_control_messages(YEAR, MONACO_ROUND, "R").data["messages"]
    text = " | ".join(m["message"] for m in lean)
    assert "10 SECOND TIME PENALTY FOR CAR 31 (OCO)" in text and "RED FLAG" in text and "CHEQUERED FLAG" in text
    assert "DELETED" in text and "UNDER INVESTIGATION" in text
    assert all(m["flag"] != "BLUE" and m["scope"] != "Sector" for m in lean)
    assert all(m["category"] != "Drs" for m in lean)


def test_race_control_session_wide_payload_is_much_smaller_than_the_firehose():
    import statistics

    lean_sizes, full_sizes = [], []
    for path in sorted(DEFAULT_RESULTS_DIR.glob("[0-9][0-9][0-9][0-9]_*.json")):
        session = json.loads(path.read_text(encoding="utf-8"))["session"]
        args = (session["year"], session["round_number"], session["session_type"])
        lean_sizes.append(len(json.dumps(agent_tools.get_race_control_messages(*args).data)))
        full_sizes.append(len(json.dumps(agent_tools.get_race_control_messages(*args, include_routine=True).data)))
    assert statistics.mean(lean_sizes) < 0.5 * statistics.mean(full_sizes)
    assert statistics.mean(lean_sizes) < 15_000  # measured 8.7 KB over 107 sessions; the peak (39 KB, 96 track-limit deletions) is a real property of one race


def test_race_control_filters_category_and_lap_range():
    only_other = agent_tools.get_race_control_messages(YEAR, MONACO_ROUND, "R", category="Other").data["messages"]
    assert only_other and all(m["category"] == "Other" for m in only_other)
    window = agent_tools.get_race_control_messages(
        YEAR, MONACO_ROUND, "R", start_lap=8, end_lap=10, category="Other"
    ).data["messages"]
    assert window and all(8 <= m["lap"] <= 10 for m in window)


def test_race_control_any_filter_returns_everything_in_scope_unabridged():
    zho = agent_tools.get_race_control_messages(YEAR, MONACO_ROUND, "R", driver="ZHO").data  # 15 blue flags
    assert zho["scope"] == "everything_in_scope" and zho["omitted"]["count"] == 0
    assert sum(1 for m in zho["messages"] if m["flag"] == "BLUE") == 15
    drs = agent_tools.get_race_control_messages(YEAR, MONACO_ROUND, "R", category="Drs").data
    assert drs["messages"] and drs["omitted"]["count"] == 0  # a routine category, returned in full when asked for
    lap1 = agent_tools.get_race_control_messages(YEAR, MONACO_ROUND, "R", start_lap=1, end_lap=1).data
    assert lap1["omitted"]["count"] == 0 and any(m["flag"] == "BLUE" or m["scope"] == "Sector" for m in lap1["messages"])
    silent = agent_tools.get_race_control_messages(YEAR, BRITISH_ROUND, "R", driver="GAS")
    assert silent.status == "ok" and silent.data["messages"] == []
    assert silent.data["omitted"]["count"] == 0


def test_race_control_refusals_and_bad_category():
    assert agent_tools.get_race_control_messages(2099, 1, "R").reason == "session_not_persisted"
    assert agent_tools.get_race_control_messages(YEAR, MONACO_ROUND, "R", driver="ZZZ").reason == "driver_not_in_session"
    with pytest.raises(ValueError):
        agent_tools.get_race_control_messages(YEAR, MONACO_ROUND, "R", category="Blue")


def test_race_control_penalty_text_is_official_and_verbatim():
    data = agent_tools.get_race_control_messages(YEAR, 24, "R", category="Other").data["messages"]
    assert sum(1 for m in data if "SECOND TIME PENALTY" in m["message"]) == 5


def test_race_control_a_lap_bound_excludes_messages_with_no_lap():
    """Miami R has exactly one message with no lap number (pink head padding)."""
    everything = agent_tools.get_race_control_messages(YEAR, 6, "R", include_routine=True).data["messages"]
    assert sum(1 for m in everything if m["lap"] is None) == 1
    bounded = agent_tools.get_race_control_messages(YEAR, 6, "R", start_lap=0).data["messages"]
    assert len(bounded) == len(everything) - 1


# --- get_position_progression ---


def test_position_progression_session_wide_is_compact_and_driver_form_carries_lap_numbers():
    wide = agent_tools.get_position_progression(YEAR, BRITISH_ROUND, "R")
    assert wide.status == "ok"
    ver = next(p for p in wide.data if p["driver"] == "VER")
    assert ver["first_lap"] == 1 and ver["positions"][19] == 5
    assert "GAS" not in {p["driver"] for p in wide.data}  # did not start: no laps
    assert len(json.dumps(wide.data)) < 8_000

    single = agent_tools.get_position_progression(YEAR, BRITISH_ROUND, "R", driver="VER")
    assert single.data["driver"] == "VER"
    assert single.data["laps"][19] == {"lap": 20, "position": 5}
    assert [entry["position"] for entry in single.data["laps"]] == ver["positions"]


def test_position_progression_refusals_split_like_race_pace():
    assert agent_tools.get_position_progression(YEAR, BRITISH_ROUND, "R", driver="GAS").reason == "driver_did_not_run"
    assert agent_tools.get_position_progression(YEAR, BRITISH_ROUND, "R", driver="ZZZ").reason == "driver_not_in_session"
    assert agent_tools.get_position_progression(2099, 1, "R").reason == "session_not_persisted"


def test_position_progression_winner_finishes_first_in_the_lap_by_lap_data():
    """Cross-check with the classification: the array really is per lap."""
    for year, round_number in [(2024, 1), (2024, 12), (2023, 8)]:
        summary = agent_tools.get_session_summary(year, round_number, "R").data
        winner = next(d["driver"] for d in summary["drivers"] if d["finish_position"] == 1)
        entry = next(p for p in agent_tools.get_position_progression(year, round_number, "R").data if p["driver"] == winner)
        assert entry["positions"][-1] == 1


# --- get_pit_stop_conditions ---


def _stops(*args, **kwargs):
    return agent_tools.get_pit_stop_conditions(*args, **kwargs).data["stops"]


def test_pit_stop_conditions_red_flag_stop_versus_green_stop():
    stops = _stops(YEAR, MONACO_ROUND, "R", driver="SAR")
    assert [s["neutralisation_on_in_lap"] for s in stops] == ["red_flag", "none"]
    assert stops[0]["conditions_on_in_lap"] == ["red_flag", "safety_car", "yellow_flag"]
    assert stops[1]["conditions_on_in_lap"] == [] and stops[1]["conditions_on_out_lap"] == []
    assert stops[1]["in_lap"] == 57 and stops[1]["compound_after"] == "MEDIUM"


def test_pit_stop_conditions_miami_sprint_stops_under_the_safety_car():
    stops = _stops(YEAR, 6, "S")
    assert len(stops) == 38
    assert sum(1 for s in stops if s["neutralisation_on_in_lap"] == "safety_car") == 37


def test_pit_stop_conditions_no_neutralisation_in_a_clean_race():
    stops = _stops(YEAR, BAHRAIN_ROUND, "R")
    assert stops and {s["neutralisation_on_in_lap"] for s in stops} == {"none"}


def test_pit_stop_conditions_refusals_match_get_pit_stops():
    assert agent_tools.get_pit_stop_conditions(YEAR, BRITISH_ROUND, "R", driver="GAS").reason == "driver_did_not_run"
    assert agent_tools.get_pit_stop_conditions(YEAR, BRITISH_ROUND, "R", driver="ZZZ").reason == "driver_not_in_session"
    assert agent_tools.get_pit_stop_conditions(YEAR, CANADIAN_ROUND, "R", driver="SAR").data == {"stops": [], "drivers": []}
    assert agent_tools.get_pit_stop_conditions(2099, 1, "R").reason == "session_not_persisted"


def test_pit_stop_conditions_carries_every_get_pit_stops_field_unchanged():
    plain = agent_tools.get_pit_stops(YEAR, MONACO_ROUND, "R").data
    joined = _stops(YEAR, MONACO_ROUND, "R")
    assert [{k: v for k, v in s.items() if k in plain[0]} for s in joined] == plain


def test_condition_filter_returns_exactly_the_stops_asked_about():
    saudi = _stops(YEAR, 2, "R", condition="safety_car")
    assert saudi and all(s["neutralisation_on_in_lap"] == "safety_car" for s in saudi)
    everything = _stops(YEAR, 2, "R")
    assert len(saudi) == sum(1 for s in everything if s["neutralisation_on_in_lap"] == "safety_car")
    vsc = agent_tools.get_pit_stop_conditions(YEAR, 3, "R", condition="virtual_safety_car").data
    assert vsc["drivers"] == ["ALO", "GAS", "HUL", "OCO"]  # the eval set's A10 ground truth
    red = _stops(YEAR, MONACO_ROUND, "R", condition="red_flag")
    assert len(red) == 16 and all(s["in_lap"] == 1 for s in red)


def test_green_condition_means_no_red_sc_vsc_or_yellow_on_the_in_lap():
    green = _stops(YEAR, MONACO_ROUND, "R", condition="green")
    assert len(green) == 6 and all(s["conditions_on_in_lap"] == [] for s in green)
    assert {s["driver"] for s in green} >= {"SAR"}
    yellow_only = [s for s in _stops(YEAR, BAHRAIN_ROUND, "R") if s["conditions_on_in_lap"] == ["yellow_flag"]]
    assert not any(s in _stops(YEAR, BAHRAIN_ROUND, "R", condition="green") for s in yellow_only)


def test_condition_filter_combines_with_driver_and_rejects_unknown_values():
    assert [s["in_lap"] for s in _stops(YEAR, MONACO_ROUND, "R", driver="SAR", condition="green")] == [57]
    assert _stops(YEAR, MONACO_ROUND, "R", driver="SAR", condition="safety_car") == []
    with pytest.raises(ValueError):
        agent_tools.get_pit_stop_conditions(YEAR, MONACO_ROUND, "R", condition="yellow_flag")


def test_distinct_drivers_are_computed_in_the_tool_so_count_and_list_work_directly():
    from saif1.agent.investigator import _compute_derived_value

    data = agent_tools.get_pit_stop_conditions(YEAR, 2, "R", condition="safety_car").data
    assert len(data["drivers"]) == len(set(data["drivers"])) == 14  # the eval set's A09 ground truth (14 distinct)
    sprint = agent_tools.get_pit_stop_conditions(YEAR, 6, "S", condition="safety_car").data
    assert len(sprint["stops"]) == 37 and len(sprint["drivers"]) < 37  # distinct drivers, not stops
    assert _compute_derived_value("count", None, data["drivers"]) == (True, 14, "data")
    ok, listed, _ = _compute_derived_value("list", None, data["drivers"])
    assert ok and listed == data["drivers"]


# --- race control: text_contains ---


def test_text_contains_is_case_insensitive_and_returns_exactly_the_matching_messages():
    data = agent_tools.get_race_control_messages(YEAR, 24, "R", text_contains="second time penalty").data
    assert data["scope"] == "everything_in_scope" and data["omitted"]["count"] == 0
    assert len(data["messages"]) == 5  # the eval set's A08 ground truth: a filterless count IS the answer
    assert all("SECOND TIME PENALTY" in m["message"] for m in data["messages"])


def test_text_contains_combines_with_the_other_filters():
    both = agent_tools.get_race_control_messages(YEAR, MONACO_ROUND, "R", driver="HAM", text_contains="deleted").data["messages"]
    assert len(both) == 1 and "TRACK LIMITS AT TURN 10" in both[0]["message"]
    assert agent_tools.get_race_control_messages(YEAR, MONACO_ROUND, "R", driver="OCO", text_contains="deleted").data["messages"] == []
    window = agent_tools.get_race_control_messages(YEAR, MONACO_ROUND, "R", text_contains="penalty", start_lap=9).data["messages"]
    assert window == []  # the only penalty message is on lap 8


def test_text_contains_returns_routine_messages_too_because_any_filter_is_unabridged():
    blue = agent_tools.get_race_control_messages(YEAR, MONACO_ROUND, "R", text_contains="blue flag").data
    assert len(blue["messages"]) == 65 and blue["omitted"]["count"] == 0


def test_text_contains_must_be_a_real_string():
    for bad in ("", "   "):
        with pytest.raises(ValueError):
            agent_tools.get_race_control_messages(YEAR, MONACO_ROUND, "R", text_contains=bad)


def test_filters_shrink_what_the_model_has_to_read():
    full = len(json.dumps(agent_tools.get_race_control_messages(YEAR, 24, "R", include_routine=True).data))
    by_category = len(json.dumps(agent_tools.get_race_control_messages(YEAR, 24, "R", category="Other").data))
    by_text = len(json.dumps(agent_tools.get_race_control_messages(YEAR, 24, "R", text_contains="time penalty").data))
    assert by_text < 0.1 * by_category < 0.1 * full


# --- descriptions, versions, module boundary ---


def test_new_tool_descriptions_name_their_return_keys_and_match_the_real_data():
    message = agent_tools.get_race_control_messages(YEAR, MONACO_ROUND, "R").data
    for key in ("messages", "scope", "omitted"):
        assert key in message and key in TOOLS["get_race_control_messages"].description
    for key in message["omitted"]:
        assert key in TOOLS["get_race_control_messages"].description
    for key in message["messages"][0]:
        assert key in TOOLS["get_race_control_messages"].description
    for key in agent_tools.get_position_progression(YEAR, MONACO_ROUND, "R").data[0]:
        assert key in TOOLS["get_position_progression"].description
    conditions = agent_tools.get_pit_stop_conditions(YEAR, MONACO_ROUND, "R").data
    for key in ("stops", "drivers"):
        assert key in conditions and key in TOOLS["get_pit_stop_conditions"].description
    for key in conditions["stops"][0]:
        assert key in TOOLS["get_pit_stop_conditions"].description
    assert "condition" in TOOLS["get_pit_stop_conditions"].input_schema
    assert "text_contains" in TOOLS["get_race_control_messages"].input_schema


def test_every_persisted_file_carries_the_new_schema_and_one_methodology_version():
    from saif1.persistence import METHODOLOGY_VERSION, SCHEMA_VERSION

    files = sorted(DEFAULT_RESULTS_DIR.glob("[0-9][0-9][0-9][0-9]_*.json"))
    assert len(files) >= 33  # the 33 originals plus the backfill
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["schema_version"] == SCHEMA_VERSION, path.name
        assert data["provenance"]["saif1_methodology_version"] == METHODOLOGY_VERSION, path.name
        assert data["position_progression"] and data["race_control_messages"], path.name


def test_new_modules_stay_importable_without_fastf1_anthropic_or_openai():
    for module in ("saif1.analysis.pit_context", "saif1.analysis.race_control", "saif1.agent.tools"):
        assert_importable_with_blocked(module, ["fastf1"])
    for blocked in (["anthropic"], ["openai"]):
        assert_importable_with_blocked("saif1.agent.tools", blocked)
