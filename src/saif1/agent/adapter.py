"""Adapter: Milestone 1 tool registry -> Anthropic Messages API tool format.

Deliberately separate from saif1.agent.tools (the framework-neutral
registry) and, just as deliberately, imports no Anthropic SDK type itself -
this module only builds plain JSON-serializable dicts matching the shape
`client.messages.create(tools=...)` expects, and dispatches a (name,
arguments) pair back into the registry. Keeping this module free of both
`anthropic` and `fastf1` means the blocked-import guarantee that already
protects saif1.agent.tools extends to this module too - see
test_agent_adapter.py's blocked-import tests. Swapping SDKs later only
touches this file and agent/investigator.py, never the registry itself.
"""

from __future__ import annotations

from typing import Any

from saif1.agent.tools import TOOLS, ToolResult

# The registry's input_schema uses plain type names ("int", "str"); this
# maps them to JSON Schema types for Anthropic's tool `input_schema`. Only
# the types TOOLS actually uses today are listed - an unmapped type raises
# rather than silently passing an invalid schema through to the API.
_JSON_SCHEMA_TYPES = {"int": "integer", "str": "string", "float": "number", "bool": "boolean"}


def _convert_param(param_spec: dict[str, Any]) -> dict[str, Any]:
    try:
        json_type = _JSON_SCHEMA_TYPES[param_spec["type"]]
    except KeyError:
        raise ValueError(
            f"Unmapped input_schema type {param_spec['type']!r} - add it to "
            "_JSON_SCHEMA_TYPES in agent/adapter.py rather than silently "
            "passing an unrecognized type through to the API."
        ) from None
    return {"type": json_type, "description": param_spec["description"]}


def build_anthropic_tools() -> list[dict[str, Any]]:
    """The Milestone 1 TOOLS registry, converted to the list-of-dicts shape
    `client.messages.create(tools=...)` expects.

    Rebuilt fresh on every call (the registry is small and static) rather
    than cached at import time, so a change to TOOLS is always reflected
    with no stale copy to remember to invalidate.
    """
    anthropic_tools = []
    for spec in TOOLS.values():
        properties = {name: _convert_param(param) for name, param in spec.input_schema.items()}
        required = [name for name, param in spec.input_schema.items() if param["required"]]
        anthropic_tools.append(
            {
                "name": spec.name,
                "description": spec.description,
                "input_schema": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            }
        )
    return anthropic_tools


def call_tool(name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Dispatch one (name, arguments) pair - as produced by an Anthropic
    tool_use content block's .name/.input - into the Milestone 1 registry,
    flattening the ToolResult into a plain JSON-serializable dict suitable
    for a tool_result content block.

    Returns:
        (content, is_error) - content is always JSON-serializable.
        is_error mirrors the SDK's own tool_result error convention (see
        tool-use.md "Error Handling in Tool Results"), so the caller can
        set it directly on the tool_result block.

    Never raises. An unknown tool name or invalid arguments (e.g. an
    unrecognized session_type, which ToolResult.func raises ValueError for
    - see agent/tools.py's "caller contract violation" distinction) is a
    malformed call from the model, not a harness bug - it is reported back
    to the model as a tool error so it can retry, rather than crashing the
    agent loop.
    """
    if name not in TOOLS:
        return {"error": f"No such tool: {name!r}"}, True

    try:
        result: ToolResult = TOOLS[name].func(**arguments)
    except (TypeError, ValueError) as exc:
        return {"error": str(exc)}, True

    return {"status": result.status, "data": result.data, "reason": result.reason}, False
