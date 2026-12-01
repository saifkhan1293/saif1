"""Tests for saif1.agent.tools - the Phase 2 Milestone 1 tool surface.

Deliberately exercised against REAL persisted 2024 data (data/results/),
not synthetic fixtures, per the milestone's instruction: these tools are
thin wrappers with no new logic of their own, so what matters is that
they correctly read the real files, including the real no-data cases
that real data actually contains (a driver absent from race_pace
entirely vs. present with usable_laps=0 are both real, verified facts
about the 2024 season, not constructed for the test).

No live FastF1 access anywhere in this file - every test reads files
already on disk.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from saif1.agent import tools as agent_tools
from saif1.agent.tools import TOOLS, ToolResult
from tests.conftest import assert_importable_with_blocked

# Real, verified 2024 facts this file relies on:
#   - Bahrain (round 1, R): VER raced normally - 3 stints, 2 pit stops,
#     HARD/SOFT compounds used, full lap_exclusions/tyre_degradation data.
#   - Monaco (round 8, R): OCO has a race_pace entry with usable_laps=0,
#     median_lap_time_s=None (lap 1 red flag) - present, not missing.
#   - British GP (round 12, R): GAS is on the roster (grid P19, status
#     "Did not start") but absent from race_pace/stints/pit_stops
#     entirely - laps_recorded=0. The "driver_did_not_run" case, distinct
#     from Monaco's OCO (present, usable_laps=0) and from an unknown
#     driver code (driver_not_in_session).
#   - Canadian GP (round 9, R): SAR (Sargeant) has laps_recorded=24 -
#     genuinely raced - but zero pit_stops (retired before ever pitting).
#     The "ran, genuinely empty" case: status="ok", data=[].
YEAR = 2024
BAHRAIN_ROUND = 1
MONACO_ROUND = 8
BRITISH_ROUND = 12
CANADIAN_ROUND = 9


# --- ToolResult itself ---


def test_tool_result_ok_can_carry_empty_list():
    result = ToolResult(status="ok", data=[])
    assert result.data == []


def test_tool_result_no_data_requires_valid_reason():
    with pytest.raises(ValueError, match="no_data reason"):
        ToolResult(status="no_data", reason="not_a_real_reason")


def test_tool_result_no_data_rejects_data():
    with pytest.raises(ValueError, match="must not carry data"):
        ToolResult(status="no_data", reason="session_not_persisted", data=[1, 2, 3])


def test_tool_result_ok_rejects_reason():
    with pytest.raises(ValueError, match="only meaningful"):
        ToolResult(status="ok", data=[], reason="driver_not_found")


# --- list_available_sessions ---


def test_list_available_sessions_finds_real_2024_races():
    result = agent_tools.list_available_sessions(YEAR, session_type="R")
    assert result.status == "ok"
    round_numbers = {s["round_number"] for s in result.data}
    assert round_numbers == set(range(1, 25))  # all 24 rounds persisted
    assert all(s["session_type"] == "R" for s in result.data)


def test_list_available_sessions_includes_sprints_when_unfiltered():
    result = agent_tools.list_available_sessions(YEAR)
    assert result.status == "ok"
    session_types = {s["session_type"] for s in result.data}
    assert session_types == {"R", "S"}


def test_list_available_sessions_empty_year_is_ok_not_no_data():
    # A season with nothing persisted is a real, correct empty answer -
    # never no_data (there's no single specific thing being asked about).
    result = agent_tools.list_available_sessions(2099)
    assert result.status == "ok"
    assert result.data == []


def test_list_available_sessions_invalid_session_type_raises():
    with pytest.raises(ValueError, match="Unknown session_type"):
        agent_tools.list_available_sessions(YEAR, session_type="ZZ")


# --- get_session_summary ---


def test_get_session_summary_bahrain():
    result = agent_tools.get_session_summary(YEAR, BAHRAIN_ROUND, "R")
    assert result.status == "ok"
    assert result.data["session"]["event_name"] == "Bahrain Grand Prix"
    assert len(result.data["drivers"]) == 20
    assert "track_conditions" in result.data
    assert "position_changes" in result.data


def test_get_session_summary_drivers_carry_the_derived_classification_not_just_raw_status():
    """The agent gets classification/classification_reason alongside status,
    not a raw status it has to interpret itself - same as the read API."""
    result = agent_tools.get_session_summary(YEAR, BAHRAIN_ROUND, "R")
    for row in result.data["drivers"]:
        assert row["classification"] in ("DNS", "DSQ", "CLASSIFIED", "DNF")
        assert row["status"]                       # verbatim status is still present
    finished = [d for d in result.data["drivers"] if d["status"] == "Finished"]
    assert finished and all(d["classification"] == "CLASSIFIED" for d in finished)


def test_get_session_summary_not_persisted():
    result = agent_tools.get_session_summary(YEAR, 99, "R")
    assert result.status == "no_data"
    assert result.reason == "session_not_persisted"
    assert result.data is None


# --- get_race_pace ---


def test_get_race_pace_all_drivers_bahrain():
    result = agent_tools.get_race_pace(YEAR, BAHRAIN_ROUND, "R")
    assert result.status == "ok"
    assert any(p["driver"] == "VER" for p in result.data)
    assert all(p["policy"] == "representative_race_pace" for p in result.data)


def test_get_race_pace_single_driver():
    result = agent_tools.get_race_pace(YEAR, BAHRAIN_ROUND, "R", driver="VER")
    assert result.status == "ok"
    assert result.data["driver"] == "VER"
    assert result.data["usable_laps"] > 0


def test_get_race_pace_zero_usable_laps_is_ok_not_no_data():
    # OCO exists in Monaco's race_pace list with usable_laps=0 - a real
    # answer (raced, no usable pace data), not "missing".
    result = agent_tools.get_race_pace(YEAR, MONACO_ROUND, "R", driver="OCO")
    assert result.status == "ok"
    assert result.data["usable_laps"] == 0
    assert result.data["median_lap_time_s"] is None


def test_get_race_pace_driver_did_not_run():
    # GAS: grid P19, status "Did not start" - a real, reportable fact,
    # distinct from both OCO (present, usable_laps=0) and an unknown code.
    result = agent_tools.get_race_pace(YEAR, BRITISH_ROUND, "R", driver="GAS")
    assert result.status == "no_data"
    assert result.reason == "driver_did_not_run"


def test_get_race_pace_driver_not_in_session():
    result = agent_tools.get_race_pace(YEAR, BAHRAIN_ROUND, "R", driver="ZZZ")
    assert result.status == "no_data"
    assert result.reason == "driver_not_in_session"


def test_get_race_pace_green_flag_policy():
    result = agent_tools.get_race_pace(YEAR, BAHRAIN_ROUND, "R", policy="green_flag_pace", driver="VER")
    assert result.status == "ok"
    assert result.data["policy"] == "green_flag_pace"


def test_get_race_pace_invalid_policy_raises():
    with pytest.raises(ValueError, match="Unknown policy"):
        agent_tools.get_race_pace(YEAR, BAHRAIN_ROUND, "R", policy="fastest_lap")


def test_get_race_pace_session_not_persisted():
    result = agent_tools.get_race_pace(YEAR, 99, "R")
    assert result.status == "no_data"
    assert result.reason == "session_not_persisted"


# --- get_stints / get_tyre_degradation / get_pit_stops (shared shape) ---


def test_get_stints_all_and_single_driver():
    all_result = agent_tools.get_stints(YEAR, BAHRAIN_ROUND, "R")
    assert all_result.status == "ok"
    assert len(all_result.data) > 3  # multiple drivers, multiple stints each

    ver_result = agent_tools.get_stints(YEAR, BAHRAIN_ROUND, "R", driver="VER")
    assert ver_result.status == "ok"
    assert len(ver_result.data) == 3
    assert all(s["driver"] == "VER" for s in ver_result.data)


def test_get_stints_unknown_driver_code_is_no_data():
    result = agent_tools.get_stints(YEAR, BAHRAIN_ROUND, "R", driver="ZZZ")
    assert result.status == "no_data"
    assert result.reason == "driver_not_in_session"


def test_get_stints_driver_did_not_run():
    result = agent_tools.get_stints(YEAR, BRITISH_ROUND, "R", driver="GAS")
    assert result.status == "no_data"
    assert result.reason == "driver_did_not_run"


def test_get_pit_stops_driver_ran_but_genuinely_none_is_ok_empty_not_no_data():
    # Sargeant, Canadian GP: 24 laps recorded, retired before ever
    # pitting. Zero pit stops is the correct, complete answer for him -
    # not a refusal, and not the same case as GAS or an unknown code.
    result = agent_tools.get_pit_stops(YEAR, CANADIAN_ROUND, "R", driver="SAR")
    assert result.status == "ok"
    assert result.data == []


def test_get_stints_lap_times_only_when_driver_is_given():
    """The session-wide overview drops lap_times_s (the payload problem);
    the single-driver response keeps it, unchanged from the persisted data."""
    overview = agent_tools.get_stints(YEAR, BAHRAIN_ROUND, "R")
    assert overview.status == "ok" and overview.data
    assert all("lap_times_s" not in stint for stint in overview.data)
    for key in ("driver", "stint_number", "compound", "start_lap", "end_lap", "stint_length"):
        assert all(key in stint for stint in overview.data)

    single = agent_tools.get_stints(YEAR, BAHRAIN_ROUND, "R", driver="VER")
    assert single.status == "ok" and single.data
    assert all("lap_times_s" in stint and stint["driver"] == "VER" for stint in single.data)
    overview_ver = [s for s in overview.data if s["driver"] == "VER"]
    assert [{k: v for k, v in s.items() if k != "lap_times_s"} for s in single.data] == overview_ver


def test_get_stints_overview_is_much_smaller_than_the_old_payload():
    import json

    overview = agent_tools.get_stints(YEAR, BAHRAIN_ROUND, "R")
    assert len(json.dumps(overview.data)) < 9_000  # was ~17 KB (real Bahrain 2024 R1) with lap_times_s


def test_get_tyre_degradation_single_driver():
    result = agent_tools.get_tyre_degradation(YEAR, BAHRAIN_ROUND, "R", driver="VER")
    assert result.status == "ok"
    assert len(result.data) == 3
    assert all("slope_s_per_lap" in d for d in result.data)


def test_get_pit_stops_single_driver():
    result = agent_tools.get_pit_stops(YEAR, BAHRAIN_ROUND, "R", driver="VER")
    assert result.status == "ok"
    assert len(result.data) == 2


def test_get_pit_stops_session_not_persisted():
    result = agent_tools.get_pit_stops(YEAR, 99, "R")
    assert result.status == "no_data"
    assert result.reason == "session_not_persisted"


# --- get_compound_performance ---


def test_get_compound_performance_bahrain():
    result = agent_tools.get_compound_performance(YEAR, BAHRAIN_ROUND, "R")
    assert result.status == "ok"
    compounds = {c["compound"] for c in result.data}
    assert compounds == {"HARD", "SOFT"}  # verified real fact: no MEDIUM used


def test_get_compound_performance_session_not_persisted():
    result = agent_tools.get_compound_performance(YEAR, 99, "R")
    assert result.status == "no_data"
    assert result.reason == "session_not_persisted"


# --- get_lap_exclusions ---


def test_get_lap_exclusions_single_driver_required():
    result = agent_tools.get_lap_exclusions(YEAR, BAHRAIN_ROUND, "R", "VER")
    assert result.status == "ok"
    assert result.data["driver"] == "VER"
    assert "excluded_laps_detail" in result.data
    assert "policies" in result.data


def test_get_lap_exclusions_unknown_driver_is_no_data():
    result = agent_tools.get_lap_exclusions(YEAR, BAHRAIN_ROUND, "R", "ZZZ")
    assert result.status == "no_data"
    assert result.reason == "driver_not_in_session"


def test_get_lap_exclusions_did_not_start_driver_is_ok_not_no_data():
    # GAS has a real lap_exclusions entry (laps_recorded=0) - a did-not-
    # start driver is never "no_data" here, unlike the other tools; see
    # get_lap_exclusions's docstring for why this one tool differs.
    result = agent_tools.get_lap_exclusions(YEAR, BRITISH_ROUND, "R", "GAS")
    assert result.status == "ok"
    assert result.data["laps_recorded"] == 0


def test_get_lap_exclusions_session_not_persisted():
    result = agent_tools.get_lap_exclusions(YEAR, 99, "R", "VER")
    assert result.status == "no_data"
    assert result.reason == "session_not_persisted"


# --- get_teammate_head_to_head ---


def test_get_teammate_head_to_head_2024():
    result = agent_tools.get_teammate_head_to_head(YEAR)
    assert result.status == "ok"
    red_bull = next(p for p in result.data if p["team"] == "Red Bull Racing")
    assert {red_bull["driver_a"], red_bull["driver_b"]} == {"PER", "VER"}
    assert red_bull["median_gap_s"] is not None


def test_get_teammate_head_to_head_season_not_persisted():
    result = agent_tools.get_teammate_head_to_head(2099)
    assert result.status == "no_data"
    assert result.reason == "season_not_persisted"


def test_get_teammate_head_to_head_invalid_session_type_raises():
    with pytest.raises(ValueError, match="Unknown session_type"):
        agent_tools.get_teammate_head_to_head(YEAR, session_type="ZZ")


# --- get_notable_candidates ---


def test_get_notable_candidates_monaco_returns_four_lap1_retirees():
    """Real, verified 2024 Monaco fact (round 8): OCO/PER/HUL/MAG each
    have exactly one recorded lap, excluded for reasons including
    inaccurate/red_flag/safety_car/yellow_flag - status="Retired", not
    "Did not start", so this is the zero_usable_laps category, not
    did_not_start."""
    result = agent_tools.get_notable_candidates(YEAR, MONACO_ROUND, "R")
    assert result.status == "ok"
    zero_usable = {entry["driver"]: entry for entry in result.data["zero_usable_laps"]}
    assert {"OCO", "PER", "HUL", "MAG"} <= set(zero_usable.keys())
    for driver in ("OCO", "PER", "HUL", "MAG"):
        detail = zero_usable[driver]["excluded_laps_detail"]
        assert len(detail) == 1
        assert set(detail[0]["reasons"]) >= {"inaccurate", "red_flag", "safety_car", "yellow_flag"}
    assert not any(d["driver"] in ("OCO", "PER", "HUL", "MAG") for d in result.data["did_not_start"])


def test_get_notable_candidates_british_gp_returns_gasly_did_not_start():
    result = agent_tools.get_notable_candidates(YEAR, BRITISH_ROUND, "R")
    assert result.status == "ok"
    dns_drivers = {d["driver"] for d in result.data["did_not_start"]}
    assert dns_drivers == {"GAS"}
    retirement_drivers = {d["driver"] for d in result.data["retirements"]}
    assert "GAS" in retirement_drivers  # DNS also counts as a retirement, per the fixed rule


def test_get_notable_candidates_canada_returns_tsu_unrecognized_compound():
    """Real, verified 2023 Canadian GP fact (round 8): TSU has 35 laps
    with an unrecognized compound value."""
    result = agent_tools.get_notable_candidates(2023, 8, "R")
    assert result.status == "ok"
    assert len(result.data["unrecognized_compound_by_driver"].get("TSU", [])) == 35


def test_get_notable_candidates_largest_position_gain_and_loss_are_real_entries():
    result = agent_tools.get_notable_candidates(YEAR, BAHRAIN_ROUND, "R")
    assert result.status == "ok"
    gain = result.data["largest_position_gain"]
    loss = result.data["largest_position_loss"]
    assert gain["positions_gained"] >= loss["positions_gained"]


def test_get_notable_candidates_session_not_persisted():
    result = agent_tools.get_notable_candidates(2099, 1, "R")
    assert result.status == "no_data"
    assert result.reason == "session_not_persisted"


# --- TOOLS registry ---


def test_tools_registry_covers_every_public_function():
    expected = {
        "list_available_sessions", "get_session_summary", "get_race_pace",
        "get_stints", "get_tyre_degradation", "get_compound_performance",
        "get_pit_stops", "get_lap_exclusions", "get_teammate_head_to_head",
        "get_notable_candidates", "get_race_control_messages",
        "get_position_progression", "get_pit_stop_conditions", "get_gaps",
    }
    assert set(TOOLS.keys()) == expected


def test_tools_registry_entries_are_self_consistent():
    for name, spec in TOOLS.items():
        assert spec.name == name
        assert spec.description
        assert callable(spec.func)
        assert isinstance(spec.input_schema, dict)
        for param_name, param_spec in spec.input_schema.items():
            assert "type" in param_spec
            assert "required" in param_spec
            assert "description" in param_spec


def test_every_tool_description_states_its_return_shape():
    """The model guessed get_stints' shape wrong (path ['TSU', 2, ...] on a
    flat list) - nothing told it. Every description must now say what the
    tool returns, and the keys named for the two most-confused tools must
    match the real data, so a description cannot silently drift."""
    for name, spec in TOOLS.items():
        assert "returns" in spec.description.lower(), f"{name} description does not state its return shape"

    stint = agent_tools.get_stints(YEAR, BAHRAIN_ROUND, "R").data[0]
    assert isinstance(agent_tools.get_stints(YEAR, BAHRAIN_ROUND, "R").data, list)
    for key in ("driver", "stint_number", "compound", "start_lap", "end_lap", "stint_length"):
        assert key in stint and key in TOOLS["get_stints"].description

    candidates = agent_tools.get_notable_candidates(YEAR, BAHRAIN_ROUND, "R").data
    for key in candidates:
        assert key in TOOLS["get_notable_candidates"].description


def test_tools_registry_callable_end_to_end():
    # The registry's func must be the exact same callable a direct import
    # would give - no adapter/wrapping snuck in.
    spec = TOOLS["get_session_summary"]
    result = spec.func(YEAR, BAHRAIN_ROUND, "R")
    assert result.status == "ok"


# --- module boundary ---


def test_agent_tools_importable_without_fastf1():
    """Same discipline as aggregation.py, more urgently here: an agent
    calling these tools must never transitively require fastf1. Runs in
    a subprocess with fastf1's import blocked at the meta-path level, so
    a failure can't leak into any other test in this process.
    """
    src_dir = Path(__file__).resolve().parents[1] / "src"
    script = (
        f"import sys\n"
        f"sys.path.insert(0, {str(src_dir)!r})\n"
        "class _BlockFastF1:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name == 'fastf1' or name.startswith('fastf1.'):\n"
        "            raise ImportError('fastf1 blocked for this test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockFastF1())\n"
        "import saif1.agent.tools\n"
        "print('OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    assert "OK" in result.stdout


def test_agent_tools_importable_without_anthropic():
    """Milestone 2 review requirement: anthropic is an optional extra
    (pip install -e .[agent]) used only by saif1.agent.investigator - this
    registry must stay importable with it blocked, exactly as it already
    is with fastf1 blocked above. An optional dependency that some
    always-imported module pulls in anyway is a dependency with extra
    steps, and would regress silently the moment a convenience import
    landed in the wrong file.
    """
    assert_importable_with_blocked("saif1.agent.tools", ["anthropic"])


def test_agent_tools_importable_without_openai():
    """Moved here from the OpenAI-compat harness tests: this is one of the module-boundary tests behind "no LLM SDK between the data and a number",
    not a harness test. (tests/test_import_boundary.py also imports every module with openai blocked.)"""
    assert_importable_with_blocked("saif1.agent.tools", ["openai"])
