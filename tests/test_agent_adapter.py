"""Tests for saif1.agent.adapter - the Milestone 1 registry -> Anthropic
tool-schema converter, and the tool-call dispatcher built on it.

Exercised against the real TOOLS registry and real persisted 2024 data
(same fixtures as test_agent_tools.py), not synthetic doubles - the
adapter has no logic of its own beyond reshaping what the registry already
returns, so what matters is that the reshaping is correct for the real
thing.
"""

from __future__ import annotations

from saif1.agent.adapter import build_anthropic_tools, call_tool
from saif1.agent.tools import TOOLS
from tests.conftest import assert_importable_with_blocked

YEAR = 2024
BAHRAIN_ROUND = 1


# --- build_anthropic_tools ---


def test_build_anthropic_tools_covers_every_registry_tool():
    tools = build_anthropic_tools()
    assert {t["name"] for t in tools} == set(TOOLS.keys())


def test_build_anthropic_tools_shape_is_valid_json_schema():
    for tool in build_anthropic_tools():
        assert set(tool.keys()) == {"name", "description", "input_schema"}
        schema = tool["input_schema"]
        assert schema["type"] == "object"
        assert isinstance(schema["properties"], dict)
        assert isinstance(schema["required"], list)
        for prop in schema["properties"].values():
            assert prop["type"] in {"integer", "string", "number", "boolean"}
            assert "description" in prop


def test_build_anthropic_tools_required_matches_registry_required():
    tools_by_name = {t["name"]: t for t in build_anthropic_tools()}
    spec = TOOLS["get_lap_exclusions"]
    schema = tools_by_name["get_lap_exclusions"]["input_schema"]
    expected_required = {name for name, p in spec.input_schema.items() if p["required"]}
    assert set(schema["required"]) == expected_required
    # driver is required for get_lap_exclusions specifically (unlike the
    # other driver-filtered tools) - a real distinction worth pinning here.
    assert "driver" in schema["required"]


def test_build_anthropic_tools_optional_param_not_in_required():
    tools_by_name = {t["name"]: t for t in build_anthropic_tools()}
    schema = tools_by_name["get_race_pace"]["input_schema"]
    assert "driver" in schema["properties"]
    assert "driver" not in schema["required"]


# --- call_tool ---


def test_call_tool_dispatches_to_real_registry_function():
    content, is_error = call_tool(
        "get_race_pace", {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R", "driver": "VER"}
    )
    assert is_error is False
    assert content["status"] == "ok"
    assert content["data"]["driver"] == "VER"


def test_call_tool_flattens_no_data_result():
    content, is_error = call_tool(
        "get_race_pace", {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "R", "driver": "ZZZ"}
    )
    assert is_error is False  # a well-formed no_data answer is not a tool error
    assert content == {"status": "no_data", "data": None, "reason": "driver_not_in_session"}


def test_call_tool_unknown_tool_name_is_a_recoverable_error_not_an_exception():
    content, is_error = call_tool("delete_all_data", {})
    assert is_error is True
    assert "delete_all_data" in content["error"]


def test_call_tool_invalid_arguments_is_a_recoverable_error_not_an_exception():
    # Unknown session_type raises ValueError inside the registry function
    # (a caller contract violation per agent/tools.py) - call_tool must
    # catch it and report a tool error, not let it propagate and crash
    # the agent loop over a malformed model-generated call.
    content, is_error = call_tool(
        "get_race_pace", {"year": YEAR, "round_number": BAHRAIN_ROUND, "session_type": "NOT_A_SESSION"}
    )
    assert is_error is True
    assert "error" in content


def test_call_tool_missing_required_argument_is_a_recoverable_error():
    content, is_error = call_tool("get_lap_exclusions", {"year": YEAR, "round_number": BAHRAIN_ROUND})
    assert is_error is True
    assert "error" in content


# --- module boundary ---


def test_agent_adapter_importable_without_fastf1():
    assert_importable_with_blocked("saif1.agent.adapter", ["fastf1"])


def test_agent_adapter_importable_without_anthropic():
    assert_importable_with_blocked("saif1.agent.adapter", ["anthropic"])


def test_agent_adapter_importable_without_openai():
    """Moved here from the OpenAI-compat harness tests (see test_agent_tools.py): a module-boundary test, not a harness test."""
    assert_importable_with_blocked("saif1.agent.adapter", ["openai"])
