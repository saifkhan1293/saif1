"""Tests for saif1.agent.investigator - the Milestone 2 agent loop.

All tests here are fully offline: the Anthropic client is a scripted fake
(never a real anthropic.Anthropic instance, never a network call) - see
_FakeClient below. This is deliberate per the Milestone 2 brief: live runs
against the real API are for the ground-truth exercise
(scripts/run_ground_truth_suite.py), run manually and reported, not part
of this suite.

Tool calls made *during* the fake-driven loop still go through the REAL
Milestone 1 registry against real persisted 2024 data (only the LLM
boundary is mocked) - so the traceability validator is exercised against
real tool output shapes, not a synthetic stand-in for them.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from saif1.agent import tools as agent_tools
from saif1.exceptions import SAIF1Error
from saif1.agent.investigator import (
    Finding,
    InvestigationRun,
    MissingCredentialError,
    RejectedFinding,
    ToolCallLogEntry,
    _compute_cost,
    _validate_and_filter_findings,
    investigate_session,
    save_findings,
)

YEAR = 2024
BAHRAIN_ROUND = 1

# Real Bahrain 2024 R1 race pace, read directly from the registry (see
# test_agent_tools.py's fixtures for the same real-data-not-synthetic
# convention) - used below so the traceability validator and the full-loop
# test are exercised against real tool output, not invented numbers.
_VER_PACE = agent_tools.get_race_pace(YEAR, BAHRAIN_ROUND, "R", driver="VER").data
_PER_PACE = agent_tools.get_race_pace(YEAR, BAHRAIN_ROUND, "R", driver="PER").data


def _tool_use_block(call_id: str, name: str, input_: dict) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=input_)


def _text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def _response(stop_reason: str, content: list, input_tokens: int = 100, output_tokens: int = 50) -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=content,
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
    )


class _FakeMessages:
    def __init__(self, responses: list):
        self._responses = list(responses)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError("fake client received more messages.create() calls than scripted")
        return self._responses.pop(0)


class _FakeClient:
    def __init__(self, responses: list):
        self.messages = _FakeMessages(responses)


# --- _validate_and_filter_findings: the structural traceability check ---


def test_validate_and_filter_findings_accepts_traceable_finding():
    call_log = [
        ToolCallLogEntry(
            tool_name="get_race_pace",
            arguments={"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R", "driver": "VER"},
            result={"status": "ok", "data": _VER_PACE, "reason": None},
        )
    ]
    raw_findings = [
        {
            "claim": "VER's median race pace was 95.581s.",
            "supporting_values": {"VER_median_lap_s": _VER_PACE["median_lap_time_s"]},
            "tool_calls": [
                {
                    "tool": "get_race_pace",
                    "arguments": {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R", "driver": "VER"},
                }
            ],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate_and_filter_findings(raw_findings, call_log, YEAR, BAHRAIN_ROUND)
    assert rejected == []
    assert len(accepted) == 1
    assert isinstance(accepted[0], Finding)
    resolved = accepted[0].supporting_values["VER_median_lap_s"]
    assert resolved["value"] == _VER_PACE["median_lap_time_s"]
    assert resolved["tool"] == "get_race_pace"
    assert resolved["path"] == "data.median_lap_time_s"


def test_validate_and_filter_findings_rejects_untraceable_tool_call():
    call_log: list[ToolCallLogEntry] = []  # nothing was actually called
    raw_findings = [
        {
            "claim": "VER's median race pace was 95.581s.",
            "supporting_values": {"VER_median_lap_s": 95.581},
            "tool_calls": [
                {
                    "tool": "get_race_pace",
                    "arguments": {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R", "driver": "VER"},
                }
            ],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate_and_filter_findings(raw_findings, call_log, YEAR, BAHRAIN_ROUND)
    assert accepted == []
    assert len(rejected) == 1
    assert isinstance(rejected[0], RejectedFinding)
    assert "does not match any tool call" in rejected[0].reason


def test_validate_and_filter_findings_rejects_fabricated_number():
    """The cited call really happened, but the claimed number was never in
    its result - the exact fluent-fabrication failure mode this milestone
    is meant to catch."""
    call_log = [
        ToolCallLogEntry(
            tool_name="get_race_pace",
            arguments={"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R", "driver": "VER"},
            result={"status": "ok", "data": _VER_PACE, "reason": None},
        )
    ]
    raw_findings = [
        {
            "claim": "VER's median race pace was an invented 12.345s.",
            "supporting_values": {"VER_median_lap_s": 12.345},
            "tool_calls": [
                {
                    "tool": "get_race_pace",
                    "arguments": {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R", "driver": "VER"},
                }
            ],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate_and_filter_findings(raw_findings, call_log, YEAR, BAHRAIN_ROUND)
    assert accepted == []
    assert len(rejected) == 1
    assert "does not appear in the result" in rejected[0].reason


def test_validate_and_filter_findings_rejects_finding_with_no_tool_calls():
    raw_findings = [
        {"claim": "Something happened.", "supporting_values": {}, "tool_calls": [], "caveats": []}
    ]
    accepted, rejected = _validate_and_filter_findings(raw_findings, [], YEAR, BAHRAIN_ROUND)
    assert accepted == []
    assert rejected[0].reason == "no tool_calls cited - nothing to trace"


def test_validate_and_filter_findings_empty_input_is_graceful():
    accepted, rejected = _validate_and_filter_findings([], [], YEAR, BAHRAIN_ROUND)
    assert accepted == []
    assert rejected == []


def test_validate_and_filter_findings_tolerates_float_precision_noise():
    call_log = [
        ToolCallLogEntry(
            tool_name="get_race_pace",
            arguments={"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R", "driver": "VER"},
            result={"status": "ok", "data": _VER_PACE, "reason": None},
        )
    ]
    raw_findings = [
        {
            "claim": "VER's median race pace, cited with float noise.",
            "supporting_values": {"VER_median_lap_s": _VER_PACE["median_lap_time_s"] + 1e-12},
            "tool_calls": [
                {
                    "tool": "get_race_pace",
                    "arguments": {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R", "driver": "VER"},
                }
            ],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate_and_filter_findings(raw_findings, call_log, YEAR, BAHRAIN_ROUND)
    assert rejected == []
    assert len(accepted) == 1


def test_validate_and_filter_findings_accepts_true_count():
    """The case the review found by running the code: get_pit_stops(2024,
    12, "R", driver="VER") returns two entries whose literal fields are
    26, 38, 28.466, 29.156 - the number 2 never appears verbatim, so "VER
    made two pit stops" was previously rejected even though it's true and
    trivially derivable. The op/of/value form must accept it now, with the
    validator's own recomputed count, not the model's claim, in the
    resolved record."""
    pit_stops_call = {"year": YEAR, "round_number": 12, "session_type": "R", "driver": "VER"}
    pit_stops_data = agent_tools.get_pit_stops(2024, 12, "R", driver="VER").data
    assert len(pit_stops_data) == 2  # real British GP 2024 fact this test relies on

    call_log = [
        ToolCallLogEntry(tool_name="get_pit_stops", arguments=pit_stops_call, result={"status": "ok", "data": pit_stops_data, "reason": None})
    ]
    raw_findings = [
        {
            "claim": "Verstappen made two pit stops.",
            "supporting_values": {},
            "derived_values": [
                {"label": "VER_pit_stop_count", "op": "count", "of": {"tool": "get_pit_stops", "arguments": pit_stops_call}, "value": 2}
            ],
            "tool_calls": [{"tool": "get_pit_stops", "arguments": pit_stops_call}],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate_and_filter_findings(raw_findings, call_log, YEAR, 12)
    assert rejected == []
    assert len(accepted) == 1
    assert accepted[0].supporting_values == {}
    resolved = accepted[0].derived_values["VER_pit_stop_count"]
    assert resolved["value"] == 2
    assert resolved["derived_op"] == "count"
    assert resolved["path"] == "data"


def test_validate_and_filter_findings_rejects_wrong_count():
    """Mirror image of the true-count test: the cited call is real, but
    the claimed count does not match what's actually in its result - the
    validator must compute it itself and catch the mismatch, not trust
    the model's arithmetic."""
    pit_stops_call = {"year": YEAR, "round_number": 12, "session_type": "R", "driver": "VER"}
    pit_stops_data = agent_tools.get_pit_stops(2024, 12, "R", driver="VER").data

    call_log = [
        ToolCallLogEntry(tool_name="get_pit_stops", arguments=pit_stops_call, result={"status": "ok", "data": pit_stops_data, "reason": None})
    ]
    raw_findings = [
        {
            "claim": "Verstappen made three pit stops.",
            "supporting_values": {},
            "derived_values": [
                {"label": "VER_pit_stop_count", "op": "count", "of": {"tool": "get_pit_stops", "arguments": pit_stops_call}, "value": 3}
            ],
            "tool_calls": [{"tool": "get_pit_stops", "arguments": pit_stops_call}],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate_and_filter_findings(raw_findings, call_log, YEAR, 12)
    assert accepted == []
    assert len(rejected) == 1
    assert "independently computing" in rejected[0].reason


def test_validate_and_filter_findings_rejects_derived_value_whose_of_was_not_cited():
    """A derived value's 'of' must point at one of THIS finding's own
    cited tool_calls, not merely something in the call log somewhere -
    otherwise a finding could claim a count over data it never actually
    cited as backing this specific claim."""
    pit_stops_call = {"year": YEAR, "round_number": 12, "session_type": "R", "driver": "VER"}
    other_call = {"year": YEAR, "round_number": 12, "session_type": "R", "driver": "HAM"}
    pit_stops_data = agent_tools.get_pit_stops(2024, 12, "R", driver="VER").data

    call_log = [
        ToolCallLogEntry(tool_name="get_pit_stops", arguments=pit_stops_call, result={"status": "ok", "data": pit_stops_data, "reason": None})
    ]
    raw_findings = [
        {
            "claim": "Verstappen made two pit stops.",
            "supporting_values": {},
            "derived_values": [
                # 'of' references a call that was never cited in tool_calls below
                {"label": "VER_pit_stop_count", "op": "count", "of": {"tool": "get_pit_stops", "arguments": other_call}, "value": 2}
            ],
            "tool_calls": [{"tool": "get_pit_stops", "arguments": pit_stops_call}],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate_and_filter_findings(raw_findings, call_log, YEAR, 12)
    assert accepted == []
    assert "does not match any of this finding's own cited tool_calls" in rejected[0].reason


def test_validate_and_filter_findings_rejects_derived_value_flattened_into_supporting_values():
    """The exact live bug the second review caught: a real (weaker,
    free-tier) model put op/of/value as three separate top-level keys
    directly in supporting_values instead of nesting them as one
    derived_values entry - e.g. {"of": {...}, "value": 4, "op": "count"}.
    Must be rejected with a SPECIFIC reason naming the misplaced-derived-
    value shape, not the generic "does not appear in the result" message,
    and never silently reinterpreted as if it were a proper derived_values
    entry - see review: "guessing what the model meant is exactly what the
    validator exists not to do."
    """
    session_summary_call = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R"}
    call_log = [
        ToolCallLogEntry(
            tool_name="get_session_summary",
            arguments=session_summary_call,
            result={"status": "ok", "data": {"drivers": []}, "reason": None},
        )
    ]
    raw_findings = [
        {
            "claim": "Four drivers retired on lap 1.",
            "supporting_values": {"of": {"tool": "get_session_summary", "arguments": session_summary_call}, "value": 4, "op": "count"},
            "derived_values": [],
            "tool_calls": [{"tool": "get_session_summary", "arguments": session_summary_call}],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate_and_filter_findings(raw_findings, call_log, YEAR, BAHRAIN_ROUND)
    assert accepted == []
    assert len(rejected) == 1
    assert "looks like part of a derived value" in rejected[0].reason
    assert "derived_values" in rejected[0].reason


def test_validate_and_filter_findings_records_specific_path_per_value():
    """Each literal supporting_values entry must resolve to its OWN
    correct field path, not merely "found somewhere" - proving the record
    is auditable against the specific field the label claims, per the
    review's "record where each literal value matched" requirement."""
    call_log = [
        ToolCallLogEntry(
            tool_name="get_stints",
            arguments={"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R", "driver": "VER"},
            result={
                "status": "ok",
                "data": [
                    {"driver": "VER", "stint_number": 1, "compound": "SOFT", "start_lap": 1, "end_lap": 20},
                    {"driver": "VER", "stint_number": 2, "compound": "HARD", "start_lap": 21, "end_lap": 57},
                ],
                "reason": None,
            },
        )
    ]
    raw_findings = [
        {
            "claim": "VER's first stint ended on lap 20 and the second stint was stint_number 2.",
            "supporting_values": {"first_stint_end_lap": 20, "second_stint_number": 2},
            "tool_calls": [
                {
                    "tool": "get_stints",
                    "arguments": {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R", "driver": "VER"},
                }
            ],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate_and_filter_findings(raw_findings, call_log, YEAR, BAHRAIN_ROUND)
    assert rejected == []
    assert accepted[0].supporting_values["first_stint_end_lap"]["path"] == "data[0].end_lap"
    assert accepted[0].supporting_values["second_stint_number"]["path"] == "data[1].stint_number"


# --- claim-text number checking (Required 1) ---


def test_check_claim_text_numbers_rejects_unaccounted_number_in_claim():
    """The exact example from the review: structured fields are real and
    path-verified, but the claim sentence states a number (7.2) that
    appears nowhere - previously accepted, since only supporting_values/
    derived_values were checked, never the prose."""
    call_args = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R"}
    call_log = [
        ToolCallLogEntry(
            tool_name="get_session_summary", arguments=call_args,
            result={"status": "ok", "data": {"drivers": [{"driver": "VER", "finish_position": 1}]}, "reason": None},
        )
    ]
    raw_findings = [
        {
            "claim": "Verstappen won by 7.2 seconds.",
            "supporting_values": {"ver_finish_position": 1},
            "derived_values": [],
            "tool_calls": [{"tool": "get_session_summary", "arguments": call_args}],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate_and_filter_findings(raw_findings, call_log, YEAR, BAHRAIN_ROUND)
    assert accepted == []
    assert len(rejected) == 1
    assert "7.2" in rejected[0].reason


def test_check_claim_text_numbers_accepts_number_word_backed_by_derived_count():
    call_args = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R"}
    call_log = [
        ToolCallLogEntry(
            tool_name="get_notable_candidates", arguments=call_args,
            result={"status": "ok", "data": {"retirements": [{}, {}, {}, {}]}, "reason": None},
        )
    ]
    raw_findings = [
        {
            "claim": "Four drivers retired from the race.",
            "supporting_values": {},
            "derived_values": [
                {"label": "retiree_count", "op": "count", "of": {"tool": "get_notable_candidates", "arguments": call_args}, "path": ["retirements"], "value": 4}
            ],
            "tool_calls": [{"tool": "get_notable_candidates", "arguments": call_args}],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate_and_filter_findings(raw_findings, call_log, YEAR, BAHRAIN_ROUND)
    assert rejected == []
    assert len(accepted) == 1


def test_check_claim_text_numbers_rejects_claim_word_mismatched_from_correct_derived_value():
    """The mirror case: the derived value itself is correctly computed and
    accepted (3, matching the real data), but the claim sentence says
    "four" - a wording/data mismatch the derived-value recompute alone
    can't catch, because it never looks at the prose."""
    call_args = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R"}
    call_log = [
        ToolCallLogEntry(
            tool_name="get_notable_candidates", arguments=call_args,
            result={"status": "ok", "data": {"retirements": [{}, {}, {}]}, "reason": None},
        )
    ]
    raw_findings = [
        {
            "claim": "Four drivers retired from the race.",
            "supporting_values": {},
            "derived_values": [
                {"label": "retiree_count", "op": "count", "of": {"tool": "get_notable_candidates", "arguments": call_args}, "path": ["retirements"], "value": 3}
            ],
            "tool_calls": [{"tool": "get_notable_candidates", "arguments": call_args}],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate_and_filter_findings(raw_findings, call_log, YEAR, BAHRAIN_ROUND)
    assert accepted == []
    assert len(rejected) == 1
    assert "4.0" in rejected[0].reason


def test_check_claim_text_numbers_matches_at_stated_precision():
    call_args = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R", "driver": "VER"}
    call_log = [
        ToolCallLogEntry(
            tool_name="get_race_pace", arguments=call_args,
            result={"status": "ok", "data": {"gap_to_teammate_s": 0.6047}, "reason": None},
        )
    ]

    def _make(claim: str) -> list[dict]:
        return [
            {
                "claim": claim,
                "supporting_values": {"gap": 0.6047},
                "derived_values": [],
                "tool_calls": [{"tool": "get_race_pace", "arguments": call_args}],
                "caveats": [],
            }
        ]

    accepted, rejected = _validate_and_filter_findings(_make("VER was 0.6s faster."), call_log, YEAR, BAHRAIN_ROUND)
    assert rejected == []
    assert len(accepted) == 1

    accepted, rejected = _validate_and_filter_findings(_make("VER was 0.7s faster."), call_log, YEAR, BAHRAIN_ROUND)
    assert accepted == []
    assert "0.7" in rejected[0].reason


def test_check_claim_text_numbers_year_and_round_number_are_exempt():
    call_args = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R"}
    call_log = [
        ToolCallLogEntry(
            tool_name="get_session_summary", arguments=call_args,
            result={"status": "ok", "data": {"drivers": [{"driver": "VER", "finish_position": 1}]}, "reason": None},
        )
    ]
    raw_findings = [
        {
            "claim": f"In {YEAR}, round {BAHRAIN_ROUND}, Verstappen finished 1st.",
            "supporting_values": {"finish": 1},
            "derived_values": [],
            "tool_calls": [{"tool": "get_session_summary", "arguments": call_args}],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate_and_filter_findings(raw_findings, call_log, YEAR, BAHRAIN_ROUND)
    assert rejected == []
    assert len(accepted) == 1


def test_check_claim_text_numbers_lap_numbers_are_not_exempt():
    """Explicit review instruction: unlike year/round_number, a lap number
    must be backed by a real value like anything else."""
    call_args = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R"}
    call_log = [
        ToolCallLogEntry(
            tool_name="get_session_summary", arguments=call_args,
            result={"status": "ok", "data": {"drivers": [{"driver": "VER", "finish_position": 1}]}, "reason": None},
        )
    ]
    raw_findings = [
        {
            "claim": "VER retired on lap 5.",
            "supporting_values": {"finish": 1},
            "derived_values": [],
            "tool_calls": [{"tool": "get_session_summary", "arguments": call_args}],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate_and_filter_findings(raw_findings, call_log, YEAR, BAHRAIN_ROUND)
    assert accepted == []
    assert "5" in rejected[0].reason


def test_check_claim_text_numbers_checks_caveats_too():
    call_args = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R"}
    call_log = [
        ToolCallLogEntry(
            tool_name="get_session_summary", arguments=call_args,
            result={"status": "ok", "data": {"drivers": [{"driver": "VER", "finish_position": 1}]}, "reason": None},
        )
    ]
    raw_findings = [
        {
            "claim": "Verstappen finished first.",
            "supporting_values": {"finish": 1},
            "derived_values": [],
            "tool_calls": [{"tool": "get_session_summary", "arguments": call_args}],
            "caveats": ["He was 12.9 seconds clear of second place."],
        }
    ]
    accepted, rejected = _validate_and_filter_findings(raw_findings, call_log, YEAR, BAHRAIN_ROUND)
    assert accepted == []
    assert "12.9" in rejected[0].reason


# --- derived_values 'path' into a dict-shaped result (Required 2) ---


def test_resolve_derived_value_path_reaches_named_sublist():
    call_args = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R"}
    call_log = [
        ToolCallLogEntry(
            tool_name="get_notable_candidates", arguments=call_args,
            result={"status": "ok", "data": {"zero_usable_laps": [{"driver": "OCO"}, {"driver": "PER"}]}, "reason": None},
        )
    ]
    raw_findings = [
        {
            "claim": "Two drivers had zero usable laps.",
            "supporting_values": {},
            "derived_values": [
                {"label": "zero_lap_count", "op": "count", "of": {"tool": "get_notable_candidates", "arguments": call_args}, "path": ["zero_usable_laps"], "value": 2}
            ],
            "tool_calls": [{"tool": "get_notable_candidates", "arguments": call_args}],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate_and_filter_findings(raw_findings, call_log, YEAR, BAHRAIN_ROUND)
    assert rejected == []
    resolved = accepted[0].derived_values["zero_lap_count"]
    assert resolved["value"] == 2
    assert resolved["path"] == "data.zero_usable_laps"


def test_resolve_derived_value_rejects_unresolvable_path():
    call_args = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R"}
    call_log = [
        ToolCallLogEntry(
            tool_name="get_notable_candidates", arguments=call_args,
            result={"status": "ok", "data": {"zero_usable_laps": []}, "reason": None},
        )
    ]
    raw_findings = [
        {
            "claim": "Two drivers had zero usable laps.",
            "supporting_values": {},
            "derived_values": [
                {"label": "zero_lap_count", "op": "count", "of": {"tool": "get_notable_candidates", "arguments": call_args}, "path": ["does_not_exist"], "value": 2}
            ],
            "tool_calls": [{"tool": "get_notable_candidates", "arguments": call_args}],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate_and_filter_findings(raw_findings, call_log, YEAR, BAHRAIN_ROUND)
    assert accepted == []
    assert "does not resolve" in rejected[0].reason


def test_resolve_derived_value_rejects_path_to_non_list():
    call_args = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R"}
    call_log = [
        ToolCallLogEntry(
            tool_name="get_notable_candidates", arguments=call_args,
            result={"status": "ok", "data": {"largest_position_gain": {"driver": "BOT"}}, "reason": None},
        )
    ]
    raw_findings = [
        {
            "claim": "One position gain recorded.",
            "supporting_values": {},
            "derived_values": [
                {"label": "gain_count", "op": "count", "of": {"tool": "get_notable_candidates", "arguments": call_args}, "path": ["largest_position_gain"], "value": 1}
            ],
            "tool_calls": [{"tool": "get_notable_candidates", "arguments": call_args}],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate_and_filter_findings(raw_findings, call_log, YEAR, BAHRAIN_ROUND)
    assert accepted == []
    assert "could not be computed" in rejected[0].reason


# --- _compute_cost ---


def test_compute_cost_known_model():
    cost = _compute_cost("claude-opus-5", input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost == pytest.approx(5.0 + 25.0)


def test_compute_cost_unknown_model_raises_rather_than_guessing():
    with pytest.raises(ValueError, match="No pricing entry"):
        _compute_cost("some-future-model", input_tokens=100, output_tokens=100)


def test_compute_cost_pricing_override_is_additive_not_a_loosening():
    """pricing_override exists for the Gemini test harness to assert a
    real known price (its free tier is genuinely $0) - it must not turn
    into a silent bypass for every unlisted model. Omitting it keeps the
    original behavior exactly."""
    with pytest.raises(ValueError, match="No pricing entry"):
        _compute_cost("some-future-model", input_tokens=100, output_tokens=100, pricing_override=None)

    cost = _compute_cost(
        "some-future-model", input_tokens=1_000_000, output_tokens=1_000_000,
        pricing_override={"input": 0.0, "output": 0.0},
    )
    assert cost == 0.0


# --- investigate_session: the full manual loop, driven by a fake client ---


def test_investigate_session_full_loop_produces_one_traceable_finding():
    ver_call = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R", "driver": "VER"}
    per_call = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R", "driver": "PER"}
    submit_input = {
        "findings": [
            {
                "claim": "VER was faster than PER on median race pace.",
                "supporting_values": {
                    "VER_median_lap_s": _VER_PACE["median_lap_time_s"],
                    "PER_median_lap_s": _PER_PACE["median_lap_time_s"],
                },
                "tool_calls": [
                    {"tool": "get_race_pace", "arguments": ver_call},
                    {"tool": "get_race_pace", "arguments": per_call},
                ],
                "caveats": ["Single-session comparison; not adjusted for track position or strategy."],
            }
        ]
    }
    client = _FakeClient(
        [
            _response(
                "tool_use",
                [
                    _tool_use_block("call_1", "get_race_pace", ver_call),
                    _tool_use_block("call_2", "get_race_pace", per_call),
                ],
                input_tokens=500,
                output_tokens=80,
            ),
            _response("tool_use", [_tool_use_block("call_3", "submit_findings", submit_input)], input_tokens=700, output_tokens=120),
        ]
    )

    run = investigate_session(YEAR, BAHRAIN_ROUND, "R", client=client)

    assert isinstance(run, InvestigationRun)
    assert run.rejected_findings == []
    assert len(run.findings) == 1
    assert run.findings[0].claim == submit_input["findings"][0]["claim"]
    assert len(run.call_log) == 2
    assert run.input_tokens == 500 + 700
    assert run.output_tokens == 80 + 120
    assert run.cost_usd == pytest.approx(_compute_cost("claude-opus-5", 1200, 200))
    assert run.rounds_used == 2
    assert run.final_stop_reason == "tool_use"
    assert run.event_name == "Bahrain Grand Prix"
    assert run.source_methodology_version  # non-empty, whatever the current value is
    assert run.tokens_per_round == [(500, 80), (700, 120)]
    # Tool results really were sent back through the real registry, not stubbed.
    assert run.call_log[0].result["data"]["driver"] == "VER"
    # A clean first attempt needs no repair - first pass IS the final result.
    assert run.repair_offered is False
    assert run.first_pass_findings == run.findings
    assert run.first_pass_rejected_findings == []


def test_investigate_session_repair_turn_allows_fixing_a_hallucinated_citation():
    """Mirrors the real Canada 2023 R8 live failure: the model cited
    get_pit_stops(driver="VER") in a finding's tool_calls without ever
    actually having called it. The repair turn lets it make the real call
    (logged and validated like any other) and resubmit - the finding then
    legitimately passes, using VER's real Bahrain 2024 pit-stop data (2
    stops, the same fixture fact test_agent_tools.py relies on)."""
    pit_stops_call = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R", "driver": "VER"}
    submit_input = {
        "findings": [
            {
                "claim": "Verstappen made two pit stops.",
                "supporting_values": {},
                "derived_values": [
                    {"label": "count", "op": "count", "of": {"tool": "get_pit_stops", "arguments": pit_stops_call}, "value": 2}
                ],
                "tool_calls": [{"tool": "get_pit_stops", "arguments": pit_stops_call}],
                "caveats": [],
            }
        ]
    }
    client = _FakeClient(
        [
            # Attempt 1: cites a call that was never actually made.
            _response("tool_use", [_tool_use_block("call_1", "submit_findings", submit_input)]),
            # Repair round: the model makes the real call this time.
            _response("tool_use", [_tool_use_block("call_2", "get_pit_stops", pit_stops_call)]),
            # Resubmits the identical finding - now legitimately traceable.
            _response("tool_use", [_tool_use_block("call_3", "submit_findings", submit_input)]),
        ]
    )

    run = investigate_session(YEAR, BAHRAIN_ROUND, "R", client=client)

    assert run.repair_offered is True
    assert len(run.first_pass_rejected_findings) == 1
    assert "does not match any tool call" in run.first_pass_rejected_findings[0].reason
    assert len(run.call_log) == 1
    assert run.call_log[0].tool_name == "get_pit_stops"
    assert run.rejected_findings == []
    assert len(run.findings) == 1
    assert run.findings[0].derived_values["count"]["value"] == 2


def test_investigate_session_repair_turn_is_capped_at_one():
    """Hard cap: a second rejection after the repair is final, not offered
    a third chance."""
    pit_stops_call = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R", "driver": "VER"}
    still_broken_submit = {
        "findings": [
            {
                "claim": "Verstappen made two pit stops.",
                "supporting_values": {},
                "derived_values": [],
                "tool_calls": [{"tool": "get_pit_stops", "arguments": pit_stops_call}],  # never actually called
                "caveats": [],
            }
        ]
    }
    client = _FakeClient(
        [
            _response("tool_use", [_tool_use_block("call_1", "submit_findings", still_broken_submit)]),
            _response("tool_use", [_tool_use_block("call_2", "submit_findings", still_broken_submit)]),
        ]
    )

    run = investigate_session(YEAR, BAHRAIN_ROUND, "R", client=client)

    assert run.repair_offered is True
    assert run.findings == []
    assert len(run.rejected_findings) == 1
    assert run.rounds_used == 2  # exactly two submit attempts, no third round offered
    assert len(client.messages.calls) == 2


def test_investigate_session_graceful_empty_when_model_never_calls_submit_findings():
    client = _FakeClient([_response("end_turn", [_text_block("Nothing further to add.")])])
    run = investigate_session(YEAR, BAHRAIN_ROUND, "R", client=client)
    assert run.findings == []
    assert run.rejected_findings == []
    assert run.final_stop_reason == "end_turn"
    assert run.rounds_used == 1


def test_investigate_session_empty_findings_list_is_a_valid_outcome():
    """The explicit 'no notable findings' outcome the brief requires - the
    model calling submit_findings with an empty list, not omitting it."""
    client = _FakeClient(
        [_response("tool_use", [_tool_use_block("call_1", "submit_findings", {"findings": []})])]
    )
    run = investigate_session(YEAR, BAHRAIN_ROUND, "R", client=client)
    assert run.findings == []
    assert run.rejected_findings == []
    assert run.raw_submit_findings_input == {"findings": []}


def test_investigate_session_unpersisted_session_fails_before_any_api_call():
    client = _FakeClient([])  # any call at all is a test failure
    with pytest.raises(SAIF1Error, match="No persisted result"):
        investigate_session(2099, 1, "R", client=client)
    assert client.messages.calls == []


def test_investigate_session_missing_credential_raises_without_calling_network(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(MissingCredentialError, match="ANTHROPIC_API_KEY"):
        investigate_session(YEAR, BAHRAIN_ROUND, "R", client=None)


# --- save_findings ---


def test_save_findings_writes_marker_and_provenance(tmp_path):
    run = InvestigationRun(
        findings=[
            Finding(
                claim="Example claim.",
                supporting_values={"x": 1.0},
                derived_values={},
                tool_calls=[{"tool": "get_race_pace", "arguments": {}}],
                caveats=[],
            )
        ],
        rejected_findings=[RejectedFinding(claim="dropped one", reason="test reason")],
        call_log=[],
        model="claude-opus-5",
        input_tokens=1000,
        output_tokens=200,
        cost_usd=0.01,
        final_stop_reason="tool_use",
        rounds_used=2,
        event_name="Bahrain Grand Prix",
        source_methodology_version="1.5.1",
        raw_submit_findings_input={"findings": []},
    )
    path = save_findings(
        run,
        year=YEAR,
        round_number=BAHRAIN_ROUND,
        session_type="R",
        output_dir=tmp_path,
    )
    assert path.exists()
    document = json.loads(path.read_text(encoding="utf-8"))

    assert document["llm_generated"] is True
    assert document["provenance"]["model"] == "claude-opus-5"
    assert document["provenance"]["source_methodology_version"] == "1.5.1"
    assert document["provenance"]["session_analyzed"]["event_name"] == "Bahrain Grand Prix"
    assert document["cost"]["usd"] == 0.01
    assert len(document["findings"]) == 1
    assert len(document["rejected_findings"]) == 1
    assert "harness" not in document["provenance"]
    assert "provider_host" not in document["provenance"]


def test_save_findings_harness_flag_is_additive_and_off_by_default(tmp_path):
    """harness=True/provider_host must not appear at all for the real
    (default) path - the harness fields are additive, not a schema change
    to every findings file, real or test."""
    run = InvestigationRun(
        findings=[], rejected_findings=[], call_log=[], model="gemini-2.5-flash",
        input_tokens=10, output_tokens=10, cost_usd=0.0,
        final_stop_reason="tool_use", rounds_used=1,
        event_name="British Grand Prix", source_methodology_version="1.5.1",
    )
    path = save_findings(
        run, year=2024, round_number=12, session_type="R", output_dir=tmp_path,
        harness=True, provider_host="generativelanguage.googleapis.com",
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["provenance"]["harness"] is True
    assert document["provenance"]["provider_host"] == "generativelanguage.googleapis.com"
    assert document["llm_generated"] is True  # unchanged marker, still present


def test_save_findings_never_writes_the_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-never-appear-anywhere")
    run = InvestigationRun(
        findings=[], rejected_findings=[], call_log=[], model="claude-opus-5",
        input_tokens=10, output_tokens=10, cost_usd=0.001,
        final_stop_reason="end_turn", rounds_used=1,
        event_name="Bahrain Grand Prix", source_methodology_version="1.5.1",
    )
    path = save_findings(
        run, year=YEAR, round_number=BAHRAIN_ROUND, session_type="R",
        output_dir=tmp_path,
    )
    assert "sk-ant-should-never-appear-anywhere" not in path.read_text(encoding="utf-8")


# --- module boundary: optional dependency ---


def test_investigator_importable_without_fastf1():
    """investigate_session works entirely off tool results and
    aggregation.py (both already fastf1-free) - it should never need
    fastf1 either."""
    src_dir = Path(__file__).resolve().parents[1] / "src"
    script = (
        f"import sys\n"
        f"sys.path.insert(0, {str(src_dir)!r})\n"
        "class _Block:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name == 'fastf1' or name.startswith('fastf1.'):\n"
        "            raise ImportError('fastf1 blocked for this test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Block())\n"
        "import saif1.agent.investigator\n"
        "print('OK')\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    assert "OK" in result.stdout


def test_investigator_importable_without_anthropic_but_fails_clearly_on_use():
    """Importing without the optional extra installed must not crash the
    module (some other code may want to inspect Finding/InvestigationRun
    without ever running a live investigation) - but actually trying to
    run one must fail with a clear, actionable message, never a bare
    ImportError traceback."""
    src_dir = Path(__file__).resolve().parents[1] / "src"
    script = (
        f"import sys\n"
        f"sys.path.insert(0, {str(src_dir)!r})\n"
        "class _Block:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name == 'anthropic' or name.startswith('anthropic.'):\n"
        "            raise ImportError('anthropic blocked for this test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Block())\n"
        "import saif1.agent.investigator as inv\n"
        "print('IMPORT_OK')\n"
        "try:\n"
        "    inv.investigate_session(2024, 1, 'R')\n"
        "    print('NO_ERROR_RAISED')\n"
        "except inv.AgentDependencyError as exc:\n"
        "    assert 'pip install' in str(exc)\n"
        "    print('CLEAR_ERROR_OK')\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    assert "IMPORT_OK" in result.stdout
    assert "CLEAR_ERROR_OK" in result.stdout
