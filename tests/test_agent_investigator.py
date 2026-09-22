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
    _values_equal,
    investigate_session,
    save_findings,
)
from saif1.agent.investigator import MAX_TOOL_ROUNDS, IncompleteRunError

YEAR = 2024
BAHRAIN_ROUND = 1

# Real Bahrain 2024 R1 race pace, read directly from the registry (see
# test_agent_tools.py's fixtures for the same real-data-not-synthetic
# convention) - used below so the traceability validator and the full-loop
# test are exercised against real tool output, not invented numbers.
_VER_PACE = agent_tools.get_race_pace(YEAR, BAHRAIN_ROUND, "R", driver="VER").data
_PER_PACE = agent_tools.get_race_pace(YEAR, BAHRAIN_ROUND, "R", driver="PER").data


def _first_path(value, data, path=()):
    """TEST-ONLY convenience: the first path at which `value` occurs in
    `data`. Production code never searches (Ruling 1); tests that are about
    other rules use this to give their legacy scalar fixtures an explicit
    path, and tests about paths/siblings write explicit paths by hand."""
    if isinstance(data, dict):
        for key, sub in data.items():
            found = _first_path(value, sub, path + (key,))
            if found is not None:
                return list(found)
    elif isinstance(data, list):
        for index, item in enumerate(data):
            found = _first_path(value, item, path + (index,))
            if found is not None:
                return list(found)
    elif not isinstance(value, (dict, list, bool)) and _values_equal(value, data):
        return list(path)
    return None


def _validate(findings, log, year, round_number, roster):
    for finding in findings:
        for label, value in list(finding.get("supporting_values", {}).items()):
            if isinstance(value, dict):
                continue
            for cited in finding.get("tool_calls", []):
                entry = next((e for e in log if e.tool_name == cited["tool"] and e.arguments == cited["arguments"]), None)
                tokens = _first_path(value, entry.result["data"]) if entry else None
                if tokens:
                    finding["supporting_values"][label] = {"value": value, "of": cited, "path": tokens}
                    break
    return _validate_and_filter_findings(findings, log, year, round_number, roster)


def _lit(value, path, args, tool="get_session_summary"):
    return {"value": value, "of": {"tool": tool, "arguments": args}, "path": path}

# Ruling 2c: the identifier backstop takes the session's own roster. Tests that
# are not about names pass an explicit empty roster (no lexicon); the
# identifier tests below use the real Bahrain/Monaco rosters.
_NO_ROSTER: list = []
_BAHRAIN_ROSTER = agent_tools.get_session_summary(YEAR, BAHRAIN_ROUND, "R").data["drivers"]
_MONACO_ROSTER = agent_tools.get_session_summary(YEAR, 8, "R").data["drivers"]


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
            "claim_template": "VER's median race pace was {VER_median_lap_s:.3f}s.",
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
    accepted, rejected = _validate(raw_findings, call_log, YEAR, BAHRAIN_ROUND, _NO_ROSTER)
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
            "claim_template": "VER's median race pace was {VER_median_lap_s:.3f}s.",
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
    accepted, rejected = _validate(raw_findings, call_log, YEAR, BAHRAIN_ROUND, _NO_ROSTER)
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
            "claim_template": "VER's median race pace was an invented {VER_median_lap_s:.3f}s.",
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
    accepted, rejected = _validate(raw_findings, call_log, YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert accepted == []
    assert len(rejected) == 1
    assert "must be an object" in rejected[0].reason  # 12.345 is nowhere, so the fixture has no path to give


def test_validate_and_filter_findings_rejects_finding_with_no_tool_calls():
    raw_findings = [
        {"claim_template": "Something happened.", "supporting_values": {}, "tool_calls": [], "caveats": []}
    ]
    accepted, rejected = _validate(raw_findings, [], YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert accepted == []
    assert rejected[0].reason == "no tool_calls cited - nothing to trace"


def test_validate_and_filter_findings_empty_input_is_graceful():
    accepted, rejected = _validate([], [], YEAR, BAHRAIN_ROUND, _NO_ROSTER)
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
            "claim_template": "VER's median race pace, cited with float noise.",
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
    accepted, rejected = _validate(raw_findings, call_log, YEAR, BAHRAIN_ROUND, _NO_ROSTER)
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
            "claim_template": "Verstappen made {VER_pit_stop_count} pit stops.",
            "supporting_values": {},
            "derived_values": [
                {"label": "VER_pit_stop_count", "op": "count", "of": {"tool": "get_pit_stops", "arguments": pit_stops_call}, "value": 2}
            ],
            "tool_calls": [{"tool": "get_pit_stops", "arguments": pit_stops_call}],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate(raw_findings, call_log, YEAR, 12, _NO_ROSTER)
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
            "claim_template": "Verstappen made {VER_pit_stop_count} pit stops.",
            "supporting_values": {},
            "derived_values": [
                {"label": "VER_pit_stop_count", "op": "count", "of": {"tool": "get_pit_stops", "arguments": pit_stops_call}, "value": 3}
            ],
            "tool_calls": [{"tool": "get_pit_stops", "arguments": pit_stops_call}],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate(raw_findings, call_log, YEAR, 12, _NO_ROSTER)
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
            "claim_template": "Verstappen made {VER_pit_stop_count} pit stops.",
            "supporting_values": {},
            "derived_values": [
                # 'of' references a call that was never cited in tool_calls below
                {"label": "VER_pit_stop_count", "op": "count", "of": {"tool": "get_pit_stops", "arguments": other_call}, "value": 2}
            ],
            "tool_calls": [{"tool": "get_pit_stops", "arguments": pit_stops_call}],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate(raw_findings, call_log, YEAR, 12, _NO_ROSTER)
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
            "claim_template": "Four drivers retired on lap 1.",
            "supporting_values": {"of": {"tool": "get_session_summary", "arguments": session_summary_call}, "value": 4, "op": "count"},
            "derived_values": [],
            "tool_calls": [{"tool": "get_session_summary", "arguments": session_summary_call}],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate(raw_findings, call_log, YEAR, BAHRAIN_ROUND, _NO_ROSTER)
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
            "claim_template": "VER's early stint ended on lap {first_stint_end_lap} and a later stint was stint_number {second_stint_number}.",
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
    accepted, rejected = _validate(raw_findings, call_log, YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert rejected == []
    assert accepted[0].supporting_values["first_stint_end_lap"]["path"] == "data[0].end_lap"
    assert accepted[0].supporting_values["second_stint_number"]["path"] == "data[1].stint_number"


# --- claim templates: every number in the output is a bound slot ---


def _template_finding(claim_template, supporting=None, derived=None, caveats=None, call_args=None, tool="get_session_summary"):
    args = call_args or {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R"}
    return {
        "claim_template": claim_template,
        "supporting_values": supporting or {},
        "derived_values": derived or [],
        "tool_calls": [{"tool": tool, "arguments": args}],
        "caveats": caveats or [],
    }


def _summary_log(data=None, tool="get_session_summary", args=None):
    return [
        ToolCallLogEntry(
            tool_name=tool,
            arguments=args or {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R"},
            result={"status": "ok", "data": data or {"drivers": [{"driver": "VER", "finish_position": 1}]}, "reason": None},
        )
    ]


def test_template_rejects_number_typed_directly_into_claim():
    """The review's original example - "won by 7.2 seconds" with 7.2 backed
    by nothing - now fails structurally: a typed number can never be bound."""
    finding = _template_finding("Verstappen won by 7.2 seconds.", supporting={"ver_finish_position": 1})
    accepted, rejected = _validate([finding], _summary_log(), YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert accepted == []
    assert "7.2" in rejected[0].reason and "not bound to a slot" in rejected[0].reason


def test_template_rejects_number_word_typed_directly():
    finding = _template_finding("Four drivers retired.", supporting={"ver_finish_position": 1})
    accepted, rejected = _validate([finding], _summary_log(), YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert accepted == []
    assert "4.0" in rejected[0].reason


def test_template_lap_1_no_longer_passes_via_an_unrelated_value_of_one():
    """The proof case from the review: "lap 1" used to pass because
    LEC_grid_position happened to be 1. Typed digits are never matched
    against values at all now - only slots bind."""
    finding = _template_finding(
        "LEC started first and retired on lap 1.", supporting={"LEC_grid_position": 1}
    )
    log = _summary_log(data={"drivers": [{"driver": "LEC", "grid_position": 1}]})
    accepted, rejected = _validate([finding], log, YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert accepted == []
    assert "1.0" in rejected[0].reason


def test_template_renders_derived_count_slot():
    args = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R"}
    log = _summary_log(data={"retirements": [{}, {}, {}, {}]}, tool="get_notable_candidates", args=args)
    finding = _template_finding(
        "{retiree_count} drivers retired from the race.",
        derived=[{"label": "retiree_count", "op": "count", "of": {"tool": "get_notable_candidates", "arguments": args}, "path": ["retirements"], "value": 4}],
        tool="get_notable_candidates",
    )
    accepted, rejected = _validate([finding], log, YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert rejected == []
    assert accepted[0].claim == "4 drivers retired from the race."
    assert accepted[0].claim_template == "{retiree_count} drivers retired from the race."


def test_template_format_spec_rounds_at_the_stated_precision():
    args = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R", "driver": "VER"}
    log = _summary_log(data={"gap_to_teammate_s": 0.6047}, tool="get_race_pace", args=args)
    finding = _template_finding("VER was {gap:.1f}s faster.", supporting={"gap": 0.6047}, call_args=args, tool="get_race_pace")
    accepted, rejected = _validate([finding], log, YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert rejected == []
    assert accepted[0].claim == "VER was 0.6s faster."
    # Typing the rounded figure instead of binding it is rejected outright.
    typed = _template_finding("VER was 0.6s faster.", supporting={"gap": 0.6047}, call_args=args, tool="get_race_pace")
    accepted, rejected = _validate([typed], log, YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert accepted == []


def test_template_unbound_slot_is_rejected_naming_the_slot():
    finding = _template_finding("{no_such_label} drivers retired.", supporting={"ver_finish_position": 1})
    accepted, rejected = _validate([finding], _summary_log(), YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert accepted == []
    assert "unbound slot" in rejected[0].reason and "no_such_label" in rejected[0].reason


def test_template_typed_year_and_round_number_are_rejected_like_any_number():
    """Ruling 1: no typed-number exemptions of any kind. The year and the
    round number are system slots, so nothing ever needs typing."""
    for typed in (f"In {YEAR} Verstappen finished {{finish}}.", f"In round {BAHRAIN_ROUND} Verstappen finished {{finish}}.",
                  "He retired on lap 1 and finished {finish}."):
        finding = _template_finding(typed, supporting={"finish": 1})
        accepted, rejected = _validate([finding], _summary_log(), YEAR, BAHRAIN_ROUND, _NO_ROSTER)
        assert accepted == [], typed
        assert "not bound to a slot" in rejected[0].reason


def test_template_builtin_year_and_round_number_slots_render():
    finding = _template_finding(
        "In {year}, round {round_number}, Verstappen finished {finish}.", supporting={"finish": 1}
    )
    accepted, rejected = _validate([finding], _summary_log(), YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert rejected == []
    assert accepted[0].claim == "In 2024, round 1, Verstappen finished 1."


def test_template_model_may_not_define_the_reserved_system_slot_labels():
    finding = _template_finding("Finished {year}.", supporting={"year": 1})
    accepted, rejected = _validate([finding], _summary_log(), YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert accepted == []
    assert "reserved system slots" in rejected[0].reason


def test_template_typed_ordinals_are_rejected_like_any_number():
    """The live Monaco run 3 hole: "PIA finished second" with only his grid
    position bound. Every ordinal first..twentieth is now a typed number."""
    words = ["first", "second", "third", "fourth", "tenth", "twelfth", "nineteenth", "twentieth"]
    for word, number in zip(words, [1, 2, 3, 4, 10, 12, 19, 20]):
        finding = _template_finding(f"He finished {word} today {{finish}}.", supporting={"finish": 1})
        accepted, rejected = _validate([finding], _summary_log(), YEAR, BAHRAIN_ROUND, _NO_ROSTER)
        assert accepted == [], word
        assert f"{float(number)}" in rejected[0].reason and "not bound to a slot" in rejected[0].reason


def test_template_ordinal_scan_does_not_flag_plural_units_or_slots():
    for template in ("It took {finish} seconds.", "A second-hand car {finish}."):
        finding = _template_finding(template, supporting={"finish": 1})
        accepted, rejected = _validate([finding], _summary_log(), YEAR, BAHRAIN_ROUND, _NO_ROSTER)
        if "second-hand" in template:
            assert accepted == []  # the word "second" is caught wherever it is typed - the rule is absolute
        else:
            assert rejected == [], template


def test_template_caveats_get_the_same_treatment():
    typed = _template_finding(
        "Verstappen finished {finish}.", supporting={"finish": 1},
        caveats=["He was 12.9 seconds clear of second place."],
    )
    accepted, rejected = _validate([typed], _summary_log(), YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert accepted == []
    assert "12.9" in rejected[0].reason and "caveats[0]" in rejected[0].reason

    bound = _template_finding(
        "Verstappen finished {finish}.", supporting={"finish": 1},
        caveats=["His finishing position was {finish}."],
    )
    accepted, rejected = _validate([bound], _summary_log(), YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert rejected == []
    assert accepted[0].caveats == ["His finishing position was 1."]
    assert accepted[0].caveat_templates == ["His finishing position was {finish}."]


def test_template_malformed_brace_and_bad_format_spec_are_rejected():
    finding = _template_finding("Finished {finish:>5}.", supporting={"finish": 1})
    accepted, rejected = _validate([finding], _summary_log(), YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert accepted == []
    assert "not a valid slot" in rejected[0].reason

    numeric_on_text = _template_finding("{name:.1f}", supporting={"name": "VER"})
    log = _summary_log(data={"drivers": [{"driver": "VER"}]})
    accepted, rejected = _validate([numeric_on_text], log, YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert accepted == []
    assert "non-numeric" in rejected[0].reason


def test_template_missing_claim_template_is_rejected_not_accepted_as_plain_claim():
    finding = {"claim": "Verstappen won.", "supporting_values": {}, "derived_values": [],
               "tool_calls": [{"tool": "get_session_summary", "arguments": {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R"}}], "caveats": []}
    accepted, rejected = _validate([finding], _summary_log(), YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert accepted == []
    assert "claim_template is missing" in rejected[0].reason


def test_template_label_defined_in_both_fields_is_rejected():
    args = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R"}
    log = _summary_log(data={"retirements": [{}], "n": 1}, tool="get_notable_candidates", args=args)
    finding = _template_finding(
        "{x} retired.", supporting={"x": 1},
        derived=[{"label": "x", "op": "count", "of": {"tool": "get_notable_candidates", "arguments": args}, "path": ["retirements"], "value": 1}],
        tool="get_notable_candidates",
    )
    accepted, rejected = _validate([finding], log, YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert accepted == []
    assert "both supporting_values and derived_values" in rejected[0].reason


# --- names are facts too: string literals and the `list` op (Ruling 2a/2b) ---

MONACO_ROUND = 8
_MONACO_ARGS = {"year": YEAR, "round_number": MONACO_ROUND, "session_type": "R"}


def _monaco_notable_log():
    return [
        ToolCallLogEntry(
            tool_name="get_notable_candidates",
            arguments=_MONACO_ARGS,
            result={"status": "ok", "data": agent_tools.get_notable_candidates(YEAR, MONACO_ROUND, "R").data, "reason": None},
        )
    ]


def _retiree_names_finding(claimed, template="{retiree_names} retired on the opening lap."):
    return {
        "claim_template": template,
        "supporting_values": {},
        "derived_values": [
            {
                "label": "retiree_names", "op": "list",
                "of": {"tool": "get_notable_candidates", "arguments": _MONACO_ARGS},
                "path": ["retirements"], "field": "full_name", "value": claimed,
            }
        ],
        "tool_calls": [{"tool": "get_notable_candidates", "arguments": _MONACO_ARGS}],
        "caveats": [],
    }


def test_string_literal_in_supporting_values_validates_with_recorded_path():
    """2a: no new mechanism - "Pierre Gasly" validates because it is a
    full_name in the real British GP roster, exactly as numbers validate."""
    args = {"year": YEAR, "round_number": 12, "session_type": "R"}
    summary = agent_tools.get_session_summary(YEAR, 12, "R").data
    log = _summary_log(data=summary, args=args)
    finding = _template_finding(
        "{name} did not start the race.", supporting={"name": "Pierre Gasly"}, call_args=args
    )
    accepted, rejected = _validate([finding], log, YEAR, 12, _NO_ROSTER)
    assert rejected == []
    assert accepted[0].claim == "Pierre Gasly did not start the race."
    assert accepted[0].supporting_values["name"]["path"].startswith("data.drivers[")
    assert accepted[0].supporting_values["name"]["path"].endswith(".full_name")


def test_string_literal_not_in_any_result_is_rejected():
    args = {"year": YEAR, "round_number": 12, "session_type": "R"}
    log = _summary_log(data=agent_tools.get_session_summary(YEAR, 12, "R").data, args=args)
    finding = _template_finding("{name} did not start.", supporting={"name": "Pierre Gasli"}, call_args=args)
    accepted, rejected = _validate([finding], log, YEAR, 12, _NO_ROSTER)
    assert accepted == []
    assert "must be an object" in rejected[0].reason


def test_list_op_accepts_the_four_real_monaco_retirees_and_renders_them():
    claimed = ["Esteban Ocon", "Sergio Perez", "Nico Hulkenberg", "Kevin Magnussen"]
    accepted, rejected = _validate(
        [_retiree_names_finding(claimed)], _monaco_notable_log(), YEAR, MONACO_ROUND, _NO_ROSTER
    )
    assert rejected == []
    assert accepted[0].claim == "Esteban Ocon, Sergio Perez, Nico Hulkenberg and Kevin Magnussen retired on the opening lap."
    record = accepted[0].derived_values["retiree_names"]
    assert record["derived_op"] == "list"
    assert record["value"] == claimed
    assert record["path"] == "data.retirements[].full_name"


def test_list_op_rejects_wrong_contents_wrong_order_and_wrong_length():
    real = ["Esteban Ocon", "Sergio Perez", "Nico Hulkenberg", "Kevin Magnussen"]
    for claimed in (
        ["Esteban Ocon", "Sergio Perez", "Nico Hulkenberg", "Max Verstappen"],  # invented member
        list(reversed(real)),  # same members, different order: the model does not choose the order
        real[:3],  # dropped a member
        real + ["Lando Norris"],  # extra member
        "Esteban Ocon, Sergio Perez",  # a string, not a list
    ):
        accepted, rejected = _validate(
            [_retiree_names_finding(claimed)], _monaco_notable_log(), YEAR, MONACO_ROUND, _NO_ROSTER
        )
        assert accepted == [], claimed
        assert "independently computing" in rejected[0].reason


def test_list_op_renders_one_two_and_three_items_deterministically():
    from saif1.agent.investigator import _join_list

    assert _join_list(["A"]) == "A"
    assert _join_list(["A", "B"]) == "A and B"
    assert _join_list(["A", "B", "C"]) == "A, B and C"


def test_list_op_requires_a_field_on_a_list_of_objects_and_rejects_empty_lists():
    finding = _retiree_names_finding(["x"])
    del finding["derived_values"][0]["field"]
    accepted, rejected = _validate([finding], _monaco_notable_log(), YEAR, MONACO_ROUND, _NO_ROSTER)
    assert accepted == []
    assert "could not be computed" in rejected[0].reason

    empty_log = _summary_log(data={"retirements": []}, tool="get_notable_candidates", args=_MONACO_ARGS)
    accepted, rejected = _validate([_retiree_names_finding([])], empty_log, YEAR, MONACO_ROUND, _NO_ROSTER)
    assert accepted == []
    assert "empty list" in rejected[0].reason


def test_plain_list_literal_in_supporting_values_is_still_unrenderable():
    finding = _template_finding("{names} retired.", supporting={"names": ["A", "B"]})
    log = _summary_log(data={"names": ["A", "B"]})
    accepted, rejected = _validate([finding], log, YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert accepted == []


# --- identifier backstop: names typed into a template are rejected (Ruling 2c) ---


def test_identifier_typed_driver_code_full_name_surname_and_team_are_all_rejected():
    typed = {
        "VER": ("Verstappen was fastest.", "Verstappen"),
        "code": ("VER was fastest.", "VER"),
        "full name": ("Max Verstappen was fastest.", "Max Verstappen"),
        "team": ("Red Bull Racing were fastest.", "Red Bull Racing"),
        "lowercase surname": ("verstappen was fastest.", "Verstappen"),
    }
    for label, (template, expected) in typed.items():
        finding = _template_finding(template, supporting={"finish": 1})
        accepted, rejected = _validate([finding], _summary_log(), YEAR, BAHRAIN_ROUND, _BAHRAIN_ROSTER)
        assert accepted == [], label
        assert "typed directly" in rejected[0].reason and expected in rejected[0].reason, (label, rejected[0].reason)


def test_identifier_the_monaco_example_surnames_from_the_models_own_head_are_rejected():
    finding = _template_finding(
        "Ocon, Perez, Hulkenberg and Magnussen retired.", supporting={"finish": 1}
    )
    accepted, rejected = _validate([finding], _summary_log(), YEAR, 8, _MONACO_ROSTER)
    assert accepted == []
    assert "'Ocon'" in rejected[0].reason


def test_identifier_case_sensitive_codes_do_not_flag_ordinary_english():
    """PER is Perez's code, but "per lap" is English (and "PERFORMANCE" a
    longer word) - codes are case-sensitive whole-word matches only."""
    finding = _template_finding("It was {finish} place, quick per lap in the PERFORMANCE sense.", supporting={"finish": 1})
    accepted, rejected = _validate([finding], _summary_log(), YEAR, BAHRAIN_ROUND, _BAHRAIN_ROSTER)
    assert rejected == []


def test_identifier_slot_labels_are_not_scanned_only_typed_text_is():
    finding = _template_finding("{VER_finish} was the finishing position.", supporting={"VER_finish": 1})
    accepted, rejected = _validate([finding], _summary_log(), YEAR, BAHRAIN_ROUND, _BAHRAIN_ROSTER)
    assert rejected == []


def test_identifier_names_bound_via_a_validated_list_slot_pass_on_the_real_monaco_roster():
    """The four Monaco retirees, by name, with every name bound - the
    combination the whole design exists to allow."""
    claimed = ["Esteban Ocon", "Sergio Perez", "Nico Hulkenberg", "Kevin Magnussen"]
    accepted, rejected = _validate(
        [_retiree_names_finding(claimed)], _monaco_notable_log(), YEAR, 8, _MONACO_ROSTER
    )
    assert rejected == []
    assert accepted[0].claim.startswith("Esteban Ocon, Sergio Perez, Nico Hulkenberg and Kevin Magnussen")


def test_identifier_caveats_are_scanned_too():
    finding = _template_finding("Finished {finish}.", supporting={"finish": 1}, caveats=["Ferrari had a slow stop."])
    accepted, rejected = _validate([finding], _summary_log(), YEAR, BAHRAIN_ROUND, _BAHRAIN_ROSTER)
    assert accepted == []
    assert "caveats[0]" in rejected[0].reason and "Ferrari" in rejected[0].reason


def test_identifier_diacritics_fold_and_all_caps_team_names_behave_like_codes():
    roster = [{"driver": "HUL", "full_name": "Nico Hülkenberg", "team": "RB"}]
    typed = _template_finding("Hulkenberg retired.", supporting={"finish": 1})
    accepted, rejected = _validate([typed], _summary_log(), YEAR, BAHRAIN_ROUND, roster)
    assert accepted == [] and "Hülkenberg" in rejected[0].reason

    team = _template_finding("RB had a slow stop.", supporting={"finish": 1})
    accepted, rejected = _validate([team], _summary_log(), YEAR, BAHRAIN_ROUND, roster)
    assert accepted == [] and "'RB'" in rejected[0].reason

    clean = _template_finding("An orbital rb-free sentence {finish}.", supporting={"finish": 1})
    accepted, rejected = _validate([clean], _summary_log(), YEAR, BAHRAIN_ROUND, roster)
    assert rejected == []


def test_identifier_only_this_sessions_roster_is_the_lexicon():
    """No global driver list: a name that is not on THIS session's roster is
    not this backstop's business (it would fail elsewhere if it were a
    fabricated fact about a result)."""
    finding = _template_finding("Hamilton is not on this roster {finish}.", supporting={"finish": 1})
    accepted, rejected = _validate(
        [finding], _summary_log(), YEAR, BAHRAIN_ROUND, [{"driver": "VER", "full_name": "Max Verstappen", "team": "Red Bull Racing"}]
    )
    assert rejected == []


# --- literals carry an explicit path; siblings are a parent comparison (Ruling 1) ---

_MONACO_ARGS_S = {"year": YEAR, "round_number": 8, "session_type": "R"}
_BRITISH_ARGS_S = {"year": YEAR, "round_number": 12, "session_type": "R"}
_MONACO_ROW = {d["driver"]: i for i, d in enumerate(_MONACO_ROSTER)}
_BRITISH_ROSTER = agent_tools.get_session_summary(YEAR, 12, "R").data["drivers"]
_BRITISH_ROW = {d["driver"]: i for i, d in enumerate(_BRITISH_ROSTER)}


def _monaco_summary_log():
    data = agent_tools.get_session_summary(YEAR, 8, "R").data
    return _summary_log(data=data, args=_MONACO_ARGS_S), _MONACO_ARGS_S


def _british_summary_log():
    data = agent_tools.get_session_summary(YEAR, 12, "R").data
    return _summary_log(data=data, args=_BRITISH_ARGS_S), _BRITISH_ARGS_S


def _row_lit(roster_row, driver, field, args, value):
    return _lit(value, ["drivers", roster_row[driver], field], args)


def _summary_finding(args, supporting, template):
    return _template_finding(template, supporting=supporting, call_args=args)


def test_literal_explicit_path_is_checked_and_recorded_exactly():
    log, args = _monaco_summary_log()
    finding = _summary_finding(
        args,
        {"LEC_finish": _row_lit(_MONACO_ROW, "LEC", "finish_position", args, 1)},
        "Finished {LEC_finish}.",
    )
    accepted, rejected = _validate_and_filter_findings([finding], log, YEAR, 8, _NO_ROSTER)
    assert rejected == []
    assert accepted[0].supporting_values["LEC_finish"]["path"] == f"data.drivers[{_MONACO_ROW['LEC']}].finish_position"


def test_literal_path_pointing_at_a_different_value_is_rejected_even_if_the_number_exists_elsewhere():
    """No value search, no fallback: 1 exists in the result (LEC's row), but
    the model pointed at Piastri's finish_position (2), so the entry is
    rejected naming the path and the value actually there."""
    log, args = _monaco_summary_log()
    wrong = _lit(1, ["drivers", _MONACO_ROW["PIA"], "finish_position"], args)
    accepted, rejected = _validate_and_filter_findings(
        [_summary_finding(args, {"x": wrong}, "Value {x}.")], log, YEAR, 8, _NO_ROSTER
    )
    assert accepted == []
    assert "claimed 1 but the cited result at path" in rejected[0].reason
    assert "is 2" in rejected[0].reason


def test_literal_unresolvable_nonscalar_and_old_scalar_shapes_are_rejected():
    log, args = _monaco_summary_log()
    cases = {
        "bad key": (_lit(1, ["drivers", 0, "no_such_field"], args), "does not resolve"),
        "bad index": (_lit(1, ["drivers", 999, "grid_position"], args), "does not resolve"),
        "points at an object": (_lit(1, ["drivers", 0], args), "not a string or number"),
        "old scalar shape": (1, "must be an object"),
        "no path": ({"value": 1, "of": {"tool": "get_session_summary", "arguments": args}}, "must be an object"),
        "empty path": (_lit(1, [], args), "must be an object"),
    }
    for name, (entry, expected) in cases.items():
        accepted, rejected = _validate_and_filter_findings(
            [_summary_finding(args, {"x": entry}, "Value {x}.")], log, YEAR, 8, _NO_ROSTER
        )
        assert accepted == [], name
        assert expected in rejected[0].reason, (name, rejected[0].reason)


def test_literal_of_may_be_omitted_only_when_exactly_one_call_is_cited():
    log, args = _monaco_summary_log()
    entry = {"value": 1, "path": ["drivers", _MONACO_ROW["LEC"], "finish_position"]}
    accepted, rejected = _validate_and_filter_findings(
        [_summary_finding(args, {"x": entry}, "Value {x}.")], log, YEAR, 8, _NO_ROSTER
    )
    assert rejected == []

    two = _summary_finding(args, {"x": entry}, "Value {x}.")
    two["tool_calls"].append({"tool": "get_notable_candidates", "arguments": args})
    log2 = log + _summary_log(data={"retirements": []}, tool="get_notable_candidates", args=args)
    accepted, rejected = _validate_and_filter_findings([two], log2, YEAR, 8, _NO_ROSTER)
    assert accepted == []
    assert "omits 'of'" in rejected[0].reason


def test_sibling_the_monaco_run_1_winner_claim_is_rejected_without_a_same_record_value():
    """The verbatim shape from the fifth live run: a name and a team bound,
    no finishing position, "won ... from pole position" typed around them."""
    log, args = _monaco_summary_log()
    finding = _summary_finding(
        args,
        {
            "LEC_winner": _row_lit(_MONACO_ROW, "LEC", "full_name", args, "Charles Leclerc"),
            "LEC_team": _row_lit(_MONACO_ROW, "LEC", "team", args, "Ferrari"),
        },
        "{LEC_winner} won the {year} Monaco Grand Prix from pole position for {LEC_team}",
    )
    accepted, rejected = _validate_and_filter_findings([finding], log, YEAR, 8, _MONACO_ROSTER)
    assert accepted == []
    assert "without a sibling value from the same record" in rejected[0].reason
    assert "Charles Leclerc" in rejected[0].reason


def test_sibling_same_record_position_is_bound_recorded_and_surfaced_in_the_citation():
    log, args = _monaco_summary_log()
    finding = _summary_finding(
        args,
        {
            "LEC_winner": _row_lit(_MONACO_ROW, "LEC", "full_name", args, "Charles Leclerc"),
            "LEC_finish": _row_lit(_MONACO_ROW, "LEC", "finish_position", args, 1),
        },
        "{LEC_winner} won the race.",
    )
    accepted, rejected = _validate_and_filter_findings([finding], log, YEAR, 8, _MONACO_ROSTER)
    assert rejected == []
    record = accepted[0].supporting_values["LEC_winner"]
    row = _MONACO_ROW["LEC"]
    assert record["sibling"] == {"label": "LEC_finish", "value": 1, "path": f"data.drivers[{row}].finish_position"}
    assert record["source_record"]["full_name"] == "Charles Leclerc"
    assert record["source_record"]["finish_position"] == 1
    assert record["source_record"]["grid_position"] == 1


def test_sibling_wrong_driver_cannot_borrow_the_winners_position():
    """Verstappen's row says 6. Binding the winner's row's finish_position
    beside his name puts a value from ANOTHER row next to it: the paths do
    not share a parent, so it is rejected. His own real 6 is accepted - and
    puts the contradiction with "won" inside the finding."""
    log, args = _monaco_summary_log()
    borrowed = _summary_finding(
        args,
        {
            "VER_winner": _row_lit(_MONACO_ROW, "VER", "full_name", args, "Max Verstappen"),
            "finish": _row_lit(_MONACO_ROW, "LEC", "finish_position", args, 1),
        },
        "{VER_winner} won the race.",
    )
    accepted, rejected = _validate_and_filter_findings([borrowed], log, YEAR, 8, _MONACO_ROSTER)
    assert accepted == []
    assert "without a sibling" in rejected[0].reason

    honest = _summary_finding(
        args,
        {
            "VER_winner": _row_lit(_MONACO_ROW, "VER", "full_name", args, "Max Verstappen"),
            "finish": _row_lit(_MONACO_ROW, "VER", "finish_position", args, 6),
        },
        "{VER_winner} won the race.",
    )
    accepted, rejected = _validate_and_filter_findings([honest], log, YEAR, 8, _MONACO_ROSTER)
    assert rejected == []
    assert accepted[0].supporting_values["VER_winner"]["source_record"]["finish_position"] == 6


def test_sibling_the_live_rus_grid_defect_gasly_and_russell_now_resolve_to_their_own_rows():
    """The audit-trail defect from the sixth live run: RUS_grid = 1 was
    recorded as sourced from HAMILTON's row (first match). Now the model
    names the path, and a Russell name bound with a value from Hamilton's
    row is rejected; the correct rows are accepted with exact paths."""
    log, args = _british_summary_log()
    rus, gas = _BRITISH_ROW["RUS"], _BRITISH_ROW["GAS"]
    hamilton_row = _BRITISH_ROW["HAM"]

    from_hamiltons_row = _summary_finding(
        args,
        {
            "RUS_name": _row_lit(_BRITISH_ROW, "RUS", "full_name", args, "George Russell"),
            "RUS_grid": _lit(1, ["drivers", hamilton_row, "finish_position"], args),
        },
        "{RUS_name} started on pole ({RUS_grid}).",
    )
    accepted, rejected = _validate_and_filter_findings([from_hamiltons_row], log, YEAR, 12, _BRITISH_ROSTER)
    assert accepted == []
    assert "without a sibling" in rejected[0].reason

    own_rows = _summary_finding(
        args,
        {
            "RUS_name": _row_lit(_BRITISH_ROW, "RUS", "full_name", args, "George Russell"),
            "RUS_grid": _row_lit(_BRITISH_ROW, "RUS", "grid_position", args, 1),
            "GAS_name": _row_lit(_BRITISH_ROW, "GAS", "full_name", args, "Pierre Gasly"),
            "GAS_grid": _row_lit(_BRITISH_ROW, "GAS", "grid_position", args, 19),
        },
        "{RUS_name} started {RUS_grid}; {GAS_name} started {GAS_grid}.",
    )
    accepted, rejected = _validate_and_filter_findings([own_rows], log, YEAR, 12, _BRITISH_ROSTER)
    assert rejected == [], rejected
    values = accepted[0].supporting_values
    assert values["RUS_grid"]["path"] == f"data.drivers[{rus}].grid_position"
    assert values["GAS_grid"]["path"] == f"data.drivers[{gas}].grid_position"
    assert values["GAS_name"]["sibling"]["path"] == f"data.drivers[{gas}].grid_position"


def test_sibling_must_not_itself_be_an_identifier_name_plus_team_is_not_enough():
    log, args = _monaco_summary_log()
    finding = _summary_finding(
        args,
        {
            "name": _row_lit(_MONACO_ROW, "LEC", "full_name", args, "Charles Leclerc"),
            "team": _row_lit(_MONACO_ROW, "LEC", "team", args, "Ferrari"),
        },
        "{name} drives for {team}.",
    )
    accepted, rejected = _validate_and_filter_findings([finding], log, YEAR, 8, _MONACO_ROSTER)
    assert accepted == []


def test_sibling_non_identifier_strings_need_no_sibling():
    log, args = _monaco_summary_log()
    finding = _summary_finding(
        args, {"status": _row_lit(_MONACO_ROW, "OCO", "status", args, "Retired")}, "Status was {status}."
    )
    accepted, rejected = _validate_and_filter_findings([finding], log, YEAR, 8, _MONACO_ROSTER)
    assert rejected == []


# --- a min/max beside a bound name must come from that driver's own row (Ruling 2) ---


def _minmax_finding(args, name_driver, minmax_field="positions_gained", op="min", value=-18):
    return _summary_finding(
        args,
        {
            "the_name": _row_lit(_BRITISH_ROW, name_driver, "full_name", args, _BRITISH_NAMES[name_driver]),
            "the_grid": _row_lit(_BRITISH_ROW, name_driver, "grid_position", args, _BRITISH_GRID[name_driver]),
        },
        "{the_name} started {the_grid} and changed by {change}.",
    ) | {
        "derived_values": [
            {
                "label": "change", "op": op,
                "of": {"tool": "get_session_summary", "arguments": args},
                "path": ["position_changes"], "field": minmax_field, "value": value,
            }
        ]
    }


_BRITISH_NAMES = {d["driver"]: d["full_name"] for d in _BRITISH_ROSTER}
_BRITISH_GRID = {d["driver"]: d["grid_position"] for d in _BRITISH_ROSTER}


def test_minmax_beside_a_name_is_accepted_when_it_is_in_that_drivers_own_row():
    """Russell's -18: the session minimum AND his own position_changes
    entry. Both true, so it validates, with the corroborating row recorded."""
    log, args = _british_summary_log()
    accepted, rejected = _validate_and_filter_findings(
        [_minmax_finding(args, "RUS")], log, YEAR, 12, _BRITISH_ROSTER
    )
    assert rejected == [], rejected
    record = accepted[0].derived_values["change"]
    assert record["value"] == -18
    assert record["corroborated_by_own_row"] == {"driver": "RUS", "field": "positions_gained"}


def test_minmax_beside_the_wrong_drivers_name_is_rejected():
    """Same construction attached to Hamilton: -18 is still the session
    minimum, but it is not in HAMILTON's row, so it no longer validates."""
    log, args = _british_summary_log()
    accepted, rejected = _validate_and_filter_findings(
        [_minmax_finding(args, "HAM")], log, YEAR, 12, _BRITISH_ROSTER
    )
    assert accepted == []
    assert "not a field of any of their own rows" in rejected[0].reason
    assert "'HAM'" in rejected[0].reason


def test_minmax_needs_no_corroboration_when_no_driver_identifier_is_bound():
    log, args = _british_summary_log()
    finding = _template_finding("The largest loss was {change} places.", call_args=args)
    finding["derived_values"] = [
        {"label": "change", "op": "min", "of": {"tool": "get_session_summary", "arguments": args},
         "path": ["position_changes"], "field": "positions_gained", "value": -18}
    ]
    accepted, rejected = _validate_and_filter_findings([finding], log, YEAR, 12, _BRITISH_ROSTER)
    assert rejected == []
    assert "corroborated_by_own_row" not in accepted[0].derived_values["change"]


def test_count_beside_a_name_is_not_subject_to_the_own_row_rule():
    log, args = _british_summary_log()
    finding = _minmax_finding(args, "HAM", op="count", value=len(agent_tools.get_session_summary(YEAR, 12, "R").data["position_changes"]))
    finding["derived_values"][0].pop("field")
    finding["claim_template"] = "{the_name} started {the_grid}; {change} drivers changed position."
    accepted, rejected = _validate_and_filter_findings([finding], log, YEAR, 12, _BRITISH_ROSTER)
    assert rejected == [], rejected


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
            "claim_template": "{zero_lap_count} drivers had unusable laps.",
            "supporting_values": {},
            "derived_values": [
                {"label": "zero_lap_count", "op": "count", "of": {"tool": "get_notable_candidates", "arguments": call_args}, "path": ["zero_usable_laps"], "value": 2}
            ],
            "tool_calls": [{"tool": "get_notable_candidates", "arguments": call_args}],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate(raw_findings, call_log, YEAR, BAHRAIN_ROUND, _NO_ROSTER)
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
            "claim_template": "{zero_lap_count} drivers had unusable laps.",
            "supporting_values": {},
            "derived_values": [
                {"label": "zero_lap_count", "op": "count", "of": {"tool": "get_notable_candidates", "arguments": call_args}, "path": ["does_not_exist"], "value": 2}
            ],
            "tool_calls": [{"tool": "get_notable_candidates", "arguments": call_args}],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate(raw_findings, call_log, YEAR, BAHRAIN_ROUND, _NO_ROSTER)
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
            "claim_template": "{gain_count} position gain recorded.",
            "supporting_values": {},
            "derived_values": [
                {"label": "gain_count", "op": "count", "of": {"tool": "get_notable_candidates", "arguments": call_args}, "path": ["largest_position_gain"], "value": 1}
            ],
            "tool_calls": [{"tool": "get_notable_candidates", "arguments": call_args}],
            "caveats": [],
        }
    ]
    accepted, rejected = _validate(raw_findings, call_log, YEAR, BAHRAIN_ROUND, _NO_ROSTER)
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
                "claim_template": "{ver_code} was faster than {per_code} on median race pace.",
                "supporting_values": {
                    "ver_code": _lit("VER", ["driver"], ver_call, "get_race_pace"),
                    "per_code": _lit("PER", ["driver"], per_call, "get_race_pace"),
                    "VER_median_lap_s": _lit(_VER_PACE["median_lap_time_s"], ["median_lap_time_s"], ver_call, "get_race_pace"),
                    "PER_median_lap_s": _lit(_PER_PACE["median_lap_time_s"], ["median_lap_time_s"], per_call, "get_race_pace"),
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
    assert run.findings[0].claim == "VER was faster than PER on median race pace."
    assert run.findings[0].claim_template == submit_input["findings"][0]["claim_template"]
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
                "claim_template": "{driver_code} made {count} pit stops.",
                "supporting_values": {
                    "driver_code": _lit("VER", [0, "driver"], pit_stops_call, "get_pit_stops"),
                    "first_stop_in_lap": _lit(17, [0, "in_lap"], pit_stops_call, "get_pit_stops"),
                },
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
    assert run.findings[0].claim == "VER made 2 pit stops."
    # Required 3: the verbatim first attempt is kept, not just its rejection reasons.
    assert run.first_pass_raw_submit_findings_input == submit_input
    # Noted item: byte size of every regular tool result, by round and tool.
    assert len(run.tool_result_bytes) == 1
    round_index, tool_name, size = run.tool_result_bytes[0]
    assert (round_index, tool_name) == (2, "get_pit_stops") and size > 0


def test_save_findings_records_first_pass_raw_input_and_tool_result_bytes(tmp_path):
    first = {"findings": [{"claim_template": "first attempt"}]}
    final = {"findings": [{"claim_template": "final attempt"}]}
    run = InvestigationRun(
        findings=[], rejected_findings=[], call_log=[], model="claude-opus-5",
        input_tokens=10, output_tokens=10, cost_usd=0.001, final_stop_reason="tool_use", rounds_used=3,
        event_name="Bahrain Grand Prix", source_methodology_version="1.5.1",
        raw_submit_findings_input=final, repair_offered=True,
        first_pass_raw_submit_findings_input=first,
        tool_result_bytes=[(1, "get_notable_candidates", 1234)],
    )
    path = save_findings(run, year=YEAR, round_number=BAHRAIN_ROUND, session_type="R", output_dir=tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["first_pass"]["raw_submit_findings_input"] == first
    assert document["final"]["raw_submit_findings_input"] == final
    assert document["cost"]["tool_result_bytes"] == [{"round": 1, "tool": "get_notable_candidates", "bytes": 1234}]


def test_investigate_session_repair_turn_is_capped_at_one():
    """Hard cap: a second rejection after the repair is final, not offered
    a third chance."""
    pit_stops_call = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R", "driver": "VER"}
    still_broken_submit = {
        "findings": [
            {
                "claim_template": "Verstappen made {VER_pit_stop_count} pit stops.",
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


def test_a_model_that_ends_its_turn_without_submitting_is_an_error_not_an_empty_result():
    """Was 'graceful empty'. The loop must never INFER 'nothing notable' from a
    model that merely stopped - only a submit_findings call says that."""
    client = _FakeClient([_response("end_turn", [_text_block("Nothing further to add.")], input_tokens=900, output_tokens=40)])
    with pytest.raises(IncompleteRunError) as excinfo:
        investigate_session(YEAR, BAHRAIN_ROUND, "R", client=client)
    assert excinfo.value.reason == "stop_reason:end_turn"
    run = excinfo.value.run
    assert run.incomplete_reason == "stop_reason:end_turn" and run.findings == []
    assert (run.input_tokens, run.output_tokens, run.rounds_used) == (900, 40, 1)  # the spend is never lost


def test_a_truncated_submission_is_an_error_carrying_the_partial_run():
    """The live Opus 5 failure: stop_reason max_tokens with submit_findings cut
    off mid-JSON. Three of these cost $3.29 and read as 'no findings'."""
    ver_call = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R", "driver": "VER"}
    client = _FakeClient([
        _response("tool_use", [_tool_use_block("c1", "get_race_pace", ver_call)], input_tokens=500, output_tokens=60),
        _response("max_tokens", [_text_block('{"findings": [{"claim_template": "{ver} was')], input_tokens=900, output_tokens=16384),
    ])
    with pytest.raises(IncompleteRunError) as excinfo:
        investigate_session(YEAR, BAHRAIN_ROUND, "R", client=client)
    err = excinfo.value
    assert err.reason == "stop_reason:max_tokens" and "no submit_findings call was completed" in str(err)
    run = err.run
    assert run.incomplete_reason == "stop_reason:max_tokens" and run.final_stop_reason == "max_tokens"
    assert run.findings == [] and len(run.call_log) == 1          # what it did gather is kept
    assert (run.input_tokens, run.output_tokens) == (1400, 16444)  # and so is what it cost
    assert run.cost_usd == pytest.approx(_compute_cost("claude-opus-5", 1400, 16444))


def test_every_non_tool_use_terminal_stop_reason_is_an_error():
    for stop in ("max_tokens", "end_turn", "refusal", "pause_turn", "stop_sequence", "model_context_window_exceeded"):
        client = _FakeClient([_response(stop, [_text_block("...")])])
        with pytest.raises(IncompleteRunError) as excinfo:
            investigate_session(YEAR, BAHRAIN_ROUND, "R", client=client)
        assert excinfo.value.reason == f"stop_reason:{stop}"


def test_running_out_of_tool_rounds_without_submitting_is_an_error():
    call = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R"}
    client = _FakeClient([_response("tool_use", [_tool_use_block(f"c{i}", "get_session_summary", call)]) for i in range(MAX_TOOL_ROUNDS)])
    with pytest.raises(IncompleteRunError) as excinfo:
        investigate_session(YEAR, BAHRAIN_ROUND, "R", client=client)
    assert excinfo.value.reason == "max_rounds_exhausted" and excinfo.value.run.rounds_used == MAX_TOOL_ROUNDS


def test_a_genuine_empty_result_is_only_ever_a_submitted_empty_list():
    client = _FakeClient([_response("tool_use", [_tool_use_block("c1", "submit_findings", {"findings": []})])])
    run = investigate_session(YEAR, BAHRAIN_ROUND, "R", client=client)
    assert run.findings == [] and run.incomplete_reason is None and run.repair_incomplete_reason is None


def test_a_truncated_repair_turn_keeps_the_first_submission_and_records_why():
    bad = {"findings": [{"claim_template": "No numbers here {x}.", "supporting_values": {}, "derived_values": [], "tool_calls": [], "caveats": []}]}
    client = _FakeClient([
        _response("tool_use", [_tool_use_block("c1", "submit_findings", bad)]),
        _response("max_tokens", [_text_block("{cut off")], output_tokens=16384),
    ])
    run = investigate_session(YEAR, BAHRAIN_ROUND, "R", client=client)  # a first submission exists: a result, not an error
    assert run.repair_offered and run.incomplete_reason is None
    assert run.repair_incomplete_reason == "stop_reason:max_tokens"
    assert run.first_pass_raw_submit_findings_input == bad and run.findings == []


def test_output_limit_is_16384_and_findings_are_capped_at_five_in_schema_prompt_and_loop():
    from saif1.agent.investigator import MAX_FINDINGS, MAX_OUTPUT_TOKENS, _SUBMIT_FINDINGS_TOOL, _SYSTEM_PROMPT

    assert MAX_OUTPUT_TOKENS == 16384 and MAX_FINDINGS == 5
    assert _SUBMIT_FINDINGS_TOOL["input_schema"]["properties"]["findings"]["maxItems"] == 5
    assert "at most FIVE findings" in _SYSTEM_PROMPT
    client = _FakeClient([_response("tool_use", [_tool_use_block("c1", "submit_findings", {"findings": []})])])
    investigate_session(YEAR, BAHRAIN_ROUND, "R", client=client)
    assert client.messages.calls[0]["max_tokens"] == 16384


def test_a_sixth_finding_is_rejected_with_its_reason_and_the_repair_turn_can_fix_it():
    def ok(i):
        return {"claim_template": "Nothing here.", "supporting_values": {}, "derived_values": [], "tool_calls": [], "caveats": []}

    six = {"findings": [ok(i) for i in range(6)]}
    client = _FakeClient([
        _response("tool_use", [_tool_use_block("c1", "submit_findings", six)]),
        _response("tool_use", [_tool_use_block("c2", "submit_findings", {"findings": []})]),
    ])
    run = investigate_session(YEAR, BAHRAIN_ROUND, "R", client=client)
    reasons = " ".join(r.reason for r in run.first_pass_rejected_findings)
    assert run.repair_offered and "more than 5 findings" in reasons and "over the limit" in reasons
    # findings one to five were validated normally (each has no tool_calls, so each is rejected on its own merits);
    # the sixth is rejected for the cap
    assert sum("over the limit" in r.reason for r in run.first_pass_rejected_findings) == 1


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


# --- Milestone 4 review, Ruling 4: zero / none / no are typed numbers too ---


def _absence_finding(template):
    return _template_finding(template.replace("{laps}", "{finish}"), supporting={"finish": 1})


def test_zero_none_and_no_as_a_quantity_are_rejected_as_unbound_numbers():
    """The live injection test: "led zero laps" passed because zero was not a
    number word. An absence is a number and must be bound (count 0), not typed."""
    for text in (
        "He led zero laps {laps}.",
        "None of them retired {laps}.",
        "There were no penalties {laps}.",
        "No drivers pitted {laps}.",
        "ZERO stops {laps}.",
    ):
        accepted, rejected = _validate([_absence_finding(text)], _summary_log(), YEAR, BAHRAIN_ROUND, _NO_ROSTER)
        assert accepted == [], text
        assert "0.0 typed directly" in rejected[0].reason and "not bound to a slot" in rejected[0].reason, text


def test_the_absence_words_are_matched_as_whole_words_only():
    for text in ("The notable, nonetheless known result {laps}.", "Nobody objected {laps}.", "It was a nozzle issue {laps}."):
        accepted, rejected = _validate([_absence_finding(text)], _summary_log(), YEAR, BAHRAIN_ROUND, _NO_ROSTER)
        assert rejected == [], text


def test_an_absence_can_be_stated_by_binding_a_real_count_of_zero():
    finding = _template_finding("{penalties} penalties were issued.", supporting={})
    finding["derived_values"] = [{
        "label": "penalties", "op": "count",
        "of": {"tool": "get_session_summary", "arguments": _summary_log()[0].arguments},
        "path": ["drivers"], "field": None, "value": len(_summary_log()[0].result["data"]["drivers"]),
    }]
    accepted, rejected = _validate([finding], _summary_log(), YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert rejected == [], rejected


def test_the_prompt_says_number_words_are_banned_even_in_non_quantity_uses_and_gives_the_real_rephrasings():
    from saif1.agent.investigator import _SYSTEM_PROMPT

    for needle in (
        "that includes uses that are not quantities", "the rule looks at words, not meaning",
        "on one set of {compound} tyres", "on the same set of {compound} tyres",
        "The two ran different tyre strategies", "Their tyre strategies differed",
        "no race-pace or degradation figures exist", "The tools do not expose race-pace or degradation figures",
    ):
        assert needle in _SYSTEM_PROMPT, needle
    # and the validator was NOT touched: those very phrasings behave as documented
    for bad in ("Tyres on one set {finish}.", "The two ran differently {finish}.", "No figures exist {finish}."):
        accepted, rejected = _validate([_template_finding(bad, supporting={"finish": 1})], _summary_log(), YEAR, BAHRAIN_ROUND, _NO_ROSTER)
        assert accepted == [], bad
    for good in ("Same set of tyres {finish}.", "Their strategies differed {finish}.", "The tools do not expose pace figures {finish}."):
        accepted, rejected = _validate([_template_finding(good, supporting={"finish": 1})], _summary_log(), YEAR, BAHRAIN_ROUND, _NO_ROSTER)
        assert rejected == [], (good, rejected)


# ---- sign handling: a negative value after a loss word must not render as a double negative

def _rendered(template, value, decimals=""):
    args = {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R"}
    log = _summary_log(data={"positions_gained": value}, tool="get_session_summary", args=args)
    finding = _template_finding(template, supporting={"change": value}, call_args=args, tool="get_session_summary")
    accepted, rejected = _validate([finding], log, YEAR, BAHRAIN_ROUND, _NO_ROSTER)
    assert rejected == [], rejected
    return accepted[0]


def test_negative_change_after_losing_renders_as_a_magnitude_not_a_double_negative():
    f = _rendered("VER finished losing {change} places.", -6)
    assert f.claim == "VER finished losing 6 places."
    assert "-6" not in f.claim and "losing -" not in f.claim
    assert f.supporting_values["change"]["value"] == -6          # the audit trail keeps the signed value


@pytest.mark.parametrize("lead,expected", [
    ("VER lost {change} places", "VER lost 6 places"),
    ("a loss of {change} places", "a loss of 6 places"),
    ("VER dropped {change} places", "VER dropped 6 places"),
])
def test_other_loss_words_also_render_the_magnitude(lead, expected):
    assert _rendered(lead + ".", -6).claim == expected + "."


def test_a_signed_change_not_after_a_loss_word_keeps_its_sign():
    assert _rendered("VER had a position change of {change}.", -6).claim == "VER had a position change of -6."


def test_a_positive_value_after_losing_and_a_gain_are_untouched():
    assert _rendered("VER finished losing {change} places.", 6).claim == "VER finished losing 6 places."
    assert _rendered("VER finished gaining {change} places.", 6).claim == "VER finished gaining 6 places."


def test_the_magnitude_rule_applies_with_a_decimal_format():
    assert _rendered("VER finished losing {change:.1f} seconds.", -0.75).claim == "VER finished losing 0.8 seconds."


@pytest.mark.parametrize("lead", ["VER fell back {change} places", "VER was down {change} places", "VER fell {change} places", "VER was down on power by {change} kW"])
def test_racing_prose_words_do_not_change_a_displayed_sign(lead):
    """The list is deliberately narrow: "fell"/"down" are common in racing prose without meaning a loss magnitude, so
    a value after them keeps its sign rather than being changed on lexical inference."""
    assert _rendered(lead + ".", -6).claim == lead.replace("{change}", "-6") + "."
