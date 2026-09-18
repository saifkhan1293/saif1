"""Phase 2 Milestone 2: the first LLM integration in SAIF1.

Given ONE persisted race, this module drives an agent that investigates it
using only the Milestone 1 tool surface (saif1.agent.tools, via the
adapter) and produces structured, citation-backed Finding objects - not a
report, not prose, not a conversation.

Design choices, and why:

- Manual tool-use loop (client.messages.create in a `while` loop), not the
  beta Tool Runner and no agent framework (LangChain/CrewAI/etc). Full
  control over the tool_use/tool_result call log is required for the
  traceability check below, which is the actual point of this milestone -
  a framework's own loop would hide exactly the state this needs.
- Verified against the ACTUALLY INSTALLED SDK, not recalled from training:
  `anthropic==1.6.0` (a 1.x release; the API crossed 0.x -> 1.x with
  breaking changes - see the project's claude-api skill sdk-upgrade.md).
  Message/content-block/usage field names below were introspected directly
  from the installed package's Pydantic models, not guessed from an older
  API shape.
- The hard rule this module exists to enforce: a finding whose numbers
  cannot be traced to specific tool calls actually made during the
  investigation MUST NOT be emitted. _validate_and_filter_findings is that
  enforcement, in code - a finding failing the check is dropped, not
  merely flagged. Trusting the system prompt alone was explicitly rejected
  as insufficient for this milestone.
- Findings are never allowed to assert a cause the tool surface can't
  support (e.g. "VER was 0.4s faster" is fine; "because Red Bull ran less
  wing" is not - no tool here exposes wing level). The system prompt states
  this; the traceability check is what actually keeps a fabricated *number*
  out, but an unsupported *causal* claim with real numbers attached would
  still trace cleanly - the caveats field and prompt instructions are the
  only defense there, which is a real, acknowledged limit of this design.

This module - not saif1.agent.tools or saif1.agent.adapter - is the only
place in the agent layer that imports `anthropic`. That import is guarded:
importing this module without the optional `agent` extra installed does
not raise a bare ImportError traceback, but AgentDependencyError does not
fire until an investigator function is actually called, so importing this
module for e.g. inspecting its dataclasses stays possible either way.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from saif1.agent.adapter import build_anthropic_tools, call_tool
from saif1.aggregation import load_season_index
from saif1.config import PROJECT_ROOT, slugify
from saif1.exceptions import SAIF1Error

try:
    import anthropic
    _ANTHROPIC_IMPORT_ERROR: Optional[BaseException] = None
except ImportError as exc:  # pragma: no cover - exercised via a blocked-import test
    anthropic = None  # type: ignore[assignment]
    _ANTHROPIC_IMPORT_ERROR = exc


class AgentDependencyError(SAIF1Error):
    """Raised when the agent layer is used without its optional dependency
    (`pip install -e .[agent]`) installed - never a bare ImportError."""


class MissingCredentialError(SAIF1Error):
    """Raised when ANTHROPIC_API_KEY is not set. Never falls back to any
    other credential source, and the key itself never appears in this
    exception's message."""


def _require_anthropic() -> None:
    if anthropic is None:
        raise AgentDependencyError(
            "The Anthropic SDK is not installed. The agent layer is an "
            "optional extra - install it with: pip install -e .[agent]"
        ) from _ANTHROPIC_IMPORT_ERROR


AGENT_VERSION = "1.0.0"
DEFAULT_MODEL = "claude-opus-5"
DEFAULT_FINDINGS_DIR = PROJECT_ROOT / "data" / "agent_findings"

# USD per million tokens. Source: the project's claude-api skill pricing
# table at time of writing (2026-09). Extend this before pointing the
# investigator at an unlisted model - cost is never silently reported as
# zero or guessed, see _compute_cost.
PRICING_PER_MTOK: dict[str, dict[str, float]] = {
    "claude-opus-5": {"input": 5.0, "output": 25.0},
    "claude-sonnet-5": {"input": 2.0, "output": 10.0},
    "claude-haiku-4-5": {"input": 1.0, "output": 5.0},
}

# Safety cap on tool-call rounds per investigation. Every Milestone 1 tool
# is an instant, local JSON lookup - a real investigation finishes in a
# handful of calls - so hitting this is itself a signal something went
# wrong (e.g. the model repeating a call), not a legitimately long task.
# Hitting the cap is treated as a graceful empty outcome (see run()), never
# an exception.
MAX_TOOL_ROUNDS = 20

_SYSTEM_PROMPT = """You are investigating one Formula 1 session for SAIF1, an F1 analytics \
project. You have tools that read that session's already-computed, persisted \
analysis (pace, stints, tyre degradation, pit stops, exclusions, and \
season-long teammate comparisons). You do not have access to raw timing \
data, FastF1, or any other source - only these tools.

Your job is to find what is genuinely notable about this session and report \
it as structured findings by calling submit_findings exactly once, when you \
are done. Hard rules, with no exceptions:

1. Never state a number that did not come from a tool call. Every entry in \
a finding's supporting_values must be a value you actually saw in a tool \
result, and every finding's tool_calls must list the exact tool name and \
arguments that produced it. Findings that cannot be traced this way will be \
silently dropped before anyone sees them, so there is no benefit to citing \
loosely - cite exactly.

supporting_values and derived_values are two DIFFERENT fields - do not mix \
them up or flatten one into the other:
- supporting_values: label -> a LITERAL value copied exactly from a cited \
tool call's result, e.g. {"VER_median_lap_s": 91.234}.
- derived_values: a LIST of objects, one per derived number, each shaped \
EXACTLY as {"label": <str>, "op": "count"|"min"|"max", "of": {"tool": \
<name>, "arguments": {...}}, "value": <your computed value>, "field": \
<only for min/max over a list of objects, e.g. "pit_lane_time_s">}. Use \
this for a COUNT, MINIMUM, or MAXIMUM over a list a tool returned - \
"Verstappen made two pit stops", "five drivers retired", "the longest \
stint was 32 laps" - do not avoid a claim like this just because the \
number isn't a literal field; this is independently recomputed and \
checked, so get it right, but do not omit it and do not put "op"/"of"/ \
"value" directly into supporting_values - they belong in their own \
derived_values entry, never as loose keys.

2. Never assert a cause your tools cannot support. "VER was 0.4s faster than \
PER on the medium compound" is a claim your tools can support. "Red Bull ran \
less wing than Ferrari" is not - no tool here exposes setup/wing data, so \
that sentence must never appear, even as a suggested explanation. Report \
what happened, not why it happened, unless a tool result directly speaks to \
the why.

3. Attach caveats that actually bear on each claim - e.g. a small sample of \
laps, a policy-sensitivity note if green_flag_pace and representative_race_pace \
disagree, or the track-position/strategy confound that get_teammate_head_to_head \
always carries. An empty caveats list is only correct when none genuinely apply.

4. If nothing about this session is notable, call submit_findings with an \
empty findings list. Do not manufacture a finding just to have something to \
report - an empty, honest result is a correct result.

5. A driver with zero usable laps, or who did not start, is a real fact \
worth checking for - do not assume every driver on the roster completed a \
normal race. Use get_session_summary and get_lap_exclusions to understand \
who actually ran before drawing conclusions about pace or strategy.

6. Call get_notable_candidates FIRST, before anything else. It returns \
structured, deterministic candidates worth investigating for this session - \
did-not-start drivers, zero-usable-lap drivers, unrecognized tyre compounds, \
safety car/VSC/red flag periods, retirements, and the largest position \
gain/loss. These are candidates, not conclusions: verify each one against \
the other tools before making a claim about it, and it is entirely correct \
to end up reporting none of them (or nothing at all) if they don't hold up \
under investigation. But do not skip looking at them and go straight to the \
headline result - the point of this tool is that the obvious result is \
rarely the only thing worth reporting.

Investigate using the tools, then call submit_findings once."""


_SUBMIT_FINDINGS_TOOL: dict[str, Any] = {
    "name": "submit_findings",
    "description": (
        "Submit your final structured findings for this session and end the "
        "investigation. Call this exactly once, when you are done gathering "
        "data. An empty findings list is a valid, complete answer when "
        "nothing about the session stood out."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "findings": {
                "type": "array",
                "description": "Zero or more structured findings. Empty is valid and expected when nothing is notable.",
                "items": {
                    "type": "object",
                    "properties": {
                        "claim": {
                            "type": "string",
                            "description": (
                                "The finding, in plain language. State only what the "
                                "numbers support - never assert a cause the data can't "
                                "demonstrate."
                            ),
                        },
                        "supporting_values": {
                            "type": "object",
                            "description": (
                                "Literal values only - label -> a value copied EXACTLY from "
                                "a cited tool call's result, e.g. {\"VER_median_lap_s\": "
                                "91.234}. Never put \"op\"/\"of\"/\"value\" keys in here - a "
                                "derived (count/min/max) number belongs in the separate "
                                "derived_values list below, not flattened into this object. "
                                "Every value here must come from a call listed in tool_calls, "
                                "or this finding is dropped."
                            ),
                        },
                        "derived_values": {
                            "type": "array",
                            "description": (
                                "Zero or more COUNT/MIN/MAX values derived from a list a "
                                "cited tool call returned (e.g. 'two pit stops', 'five "
                                "retirements', 'the longest stint'). Each item is "
                                "independently recomputed from the cited call's actual "
                                "result and the finding is dropped if your value is wrong - "
                                "get it right, but use this rather than omitting a claim "
                                "just because the number isn't a literal field."
                            ),
                            "items": {
                                "type": "object",
                                "properties": {
                                    "label": {"type": "string", "description": "A short name for this derived value, e.g. 'VER_pit_stop_count'."},
                                    "op": {"type": "string", "enum": ["count", "min", "max"]},
                                    "of": {
                                        "type": "object",
                                        "description": "The single tool call (must also appear in tool_calls below) this is computed over.",
                                        "properties": {
                                            "tool": {"type": "string"},
                                            "arguments": {"type": "object"},
                                        },
                                        "required": ["tool", "arguments"],
                                    },
                                    "value": {"type": "number", "description": "Your computed value - checked independently, not taken on trust."},
                                    "field": {"type": "string", "description": "Only for min/max over a list of objects, e.g. 'pit_lane_time_s'."},
                                },
                                "required": ["label", "op", "of", "value"],
                            },
                        },
                        "tool_calls": {
                            "type": "array",
                            "description": "Every tool call (exact name + exact arguments) that produced the supporting_values and derived_values above.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "tool": {"type": "string"},
                                    "arguments": {"type": "object"},
                                },
                                "required": ["tool", "arguments"],
                            },
                        },
                        "caveats": {
                            "type": "array",
                            "description": "Known limitations bearing on this specific claim. May be empty only if genuinely none apply.",
                            "items": {"type": "string"},
                        },
                    },
                    "required": ["claim", "supporting_values", "derived_values", "tool_calls", "caveats"],
                },
            }
        },
        "required": ["findings"],
    },
}
# Not marked strict=True: supporting_values is an intentionally open label->
# value map (the whole point is citing whatever numbers the investigation
# turned up), which does not fit a fixed-property strict JSON schema, even
# though derived_values' item shape IS fully fixed (required/enum/types
# above - a "strict schema" in the sense that matters, just not Anthropic's
# strict:true flag on the whole tool, which would require every property
# including the open one to be closed). The real structural guarantee this
# milestone requires - untraceable claims never surviving - comes from
# _validate_and_filter_findings below either way, not from strict mode; see
# the Milestone 2 report for this trade-off stated explicitly.


@dataclass(frozen=True)
class ToolCallLogEntry:
    """One tool call actually made during an investigation, and what it
    returned - the ground truth _validate_and_filter_findings checks every
    submitted finding against."""

    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any]


@dataclass(frozen=True)
class Finding:
    """supporting_values and derived_values each map label -> a resolved-
    value record, not a bare number - e.g. {"VER_median_lap_s": {"value":
    95.581, "tool": "get_race_pace", "arguments": {...}, "path":
    "data.median_lap_time_s"}}. This is deliberately richer than what the
    model submitted: it upgrades traceability from "this number appears
    somewhere in a cited result" to "this number is this specific field of
    this specific call's result" - checkable by a human, or later the
    Phase 3 critic, against the label the model attached to it.

    The two fields are kept separate (mirroring the two input fields the
    model submits) rather than merged into one dict: supporting_values
    entries are always literal-matched (no "derived_op" key); derived_values
    entries always carry "derived_op". Keeping them apart means nothing
    downstream has to re-infer which kind an entry is.
    """

    claim: str
    supporting_values: dict[str, dict[str, Any]]
    derived_values: dict[str, dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    caveats: list[str]


@dataclass(frozen=True)
class RejectedFinding:
    """A submitted finding that failed the traceability check and was
    dropped - kept here (not discarded outright) so a findings file can
    show what the validator caught, for debugging the agent and the
    validator itself. Never surfaced as a Finding; this is not "emitting"
    the claim, only recording that it was refused."""

    claim: str
    reason: str


@dataclass(frozen=True)
class InvestigationRun:
    findings: list[Finding]
    rejected_findings: list[RejectedFinding]
    call_log: list[ToolCallLogEntry]
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    final_stop_reason: Optional[str]
    rounds_used: int
    # Captured once, here, from the same aggregation.py lookup that
    # confirmed the session exists before any API call was made - callers
    # (the CLI, the ground-truth script) need these for save_findings and
    # should never have to re-look-up the source file themselves.
    event_name: str
    source_methodology_version: str
    raw_submit_findings_input: dict[str, Any] = field(default_factory=dict)
    # One (input_tokens, output_tokens) pair per round - diagnostic only,
    # to measure how fast the conversation history grows (a live Monaco
    # run hit 145k input tokens over 9 rounds; this is what lets that be
    # measured precisely instead of guessed at from the total). Never used
    # for cost - input_tokens/output_tokens above (the totals) already are.
    tokens_per_round: list[tuple[int, int]] = field(default_factory=list)


def _values_equal(a: Any, b: Any) -> bool:
    """Same tolerance rules used throughout this module: float-tolerant
    numeric comparison, no bool<->int coercion (True/False and 1/0 are not
    the same claim about the data)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)
    return a == b


def _find_value_path(value: Any, payload: Any, path: str = "") -> Optional[str]:
    """Recursively search `payload` (a tool result - arbitrarily nested
    dicts/lists from JSON) for `value`, returning the path at which it was
    found (e.g. "data[1].pit_lane_time_s"), or None if it never appears.

    Returning the PATH, not just whether a match exists, is what lets a
    finding be audited against a specific field rather than merely "this
    number is somewhere in the result" - the latter would let an
    incidental, unrelated occurrence of the same number elsewhere in a
    larger payload validate an unconnected claim. First match found via
    depth-first traversal in the payload's own key/index order.
    """
    if isinstance(payload, dict):
        for key, sub in payload.items():
            found = _find_value_path(value, sub, f"{path}.{key}" if path else key)
            if found is not None:
                return found
        return None
    if isinstance(payload, list):
        for index, item in enumerate(payload):
            found = _find_value_path(value, item, f"{path}[{index}]")
            if found is not None:
                return found
        return None
    return path if _values_equal(value, payload) else None


# Deliberately tiny and closed, per review: a natural-language race finding
# is very often a count ("two pit stops", "five retirements") or an extreme
# ("the longest stint") over a list a tool already returned - rejecting
# every such claim as "unsupported" (the pre-review behavior) steers the
# agent away from the most ordinary way to describe a race. Anything
# outside this set stays literal-match; extending it is a design
# discussion, not a one-line addition.
_DERIVED_OPS = {"count", "min", "max"}


def _compute_derived_value(op: str, field: Optional[str], data: Any) -> tuple[bool, Any, str]:
    """Independently compute `op` over `data` (one cited call's own
    result["data"]) - the validator's own arithmetic, never the model's
    claim; see the "value" comparison in _validate_and_filter_findings for
    where a wrong claimed count actually gets caught.

    Returns (ok, computed_value, path_description). ok=False means `op`
    could not be computed from this data at all (not a list, or - for
    min/max - no numeric values present), which the caller treats as a
    rejection, not a silent skip.
    """
    if not isinstance(data, list):
        return False, None, ""
    if op == "count":
        return True, len(data), "data"
    if op in ("min", "max"):
        if field is not None:
            values = [
                item[field] for item in data
                if isinstance(item, dict)
                and isinstance(item.get(field), (int, float))
                and not isinstance(item.get(field), bool)
            ]
            path = f"data[].{field}"
        else:
            values = [v for v in data if isinstance(v, (int, float)) and not isinstance(v, bool)]
            path = "data[]"
        if not values:
            return False, None, path
        return True, (min(values) if op == "min" else max(values)), path
    return False, None, ""


def _find_matching_call(
    cited: dict[str, Any], call_log: list[ToolCallLogEntry]
) -> Optional[ToolCallLogEntry]:
    """A cited tool_calls entry matches only if the tool name AND the exact
    arguments match a call actually made - deliberately strict. A model
    citing "get_race_pace, driver=VER" when it actually called
    get_race_pace with no driver filter and read VER's row out of the full
    list is not traceable under this check and the finding is dropped; this
    is a real, acknowledged strictness trade-off, not an oversight."""
    tool_name = cited.get("tool")
    arguments = cited.get("arguments", {})
    for entry in call_log:
        if entry.tool_name == tool_name and entry.arguments == arguments:
            return entry
    return None


# Keys that only ever belong to a derived_values entry. If any of these
# shows up as a supporting_values LABEL, or a supporting_values value is a
# dict containing them, the model has flattened/misplaced a derived value
# into the literal field - see _looks_like_misplaced_derived_value. This is
# deliberately a fixed set of literal key names, not an inference about
# what the model "probably meant": detecting the shape is not the same as
# guessing the shape's meaning, which the validator must never do (see
# review: "guessing what the model meant is exactly what the validator
# exists not to do").
_DERIVED_VALUE_KEYS = {"op", "of", "value", "field"}


def _looks_like_misplaced_derived_value(label: str, raw_value: Any) -> bool:
    if label in _DERIVED_VALUE_KEYS:
        return True
    return isinstance(raw_value, dict) and "op" in raw_value and "of" in raw_value


def _resolve_literal_value(
    label: str, raw_value: Any, matched_entries: list[ToolCallLogEntry]
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Resolve one supporting_values entry - always a literal match, never
    an inferred derived value (see _looks_like_misplaced_derived_value for
    why a malformed derived value is rejected here rather than reinterpreted).

    Returns (resolved_record, failure_reason) - exactly one is None. A
    resolved_record always carries a "path" so the accepted Finding is
    auditable to a specific field, not merely "traceable somewhere".
    """
    if _looks_like_misplaced_derived_value(label, raw_value):
        return None, (
            f"supporting_values entry {label!r} looks like part of a derived value "
            "(op/of/value) supplied as a literal - a derived (count/min/max) value "
            "must be its own {label, op, of, value} object in the separate "
            "derived_values list, never a key or value inside supporting_values"
        )

    for entry in matched_entries:
        path = _find_value_path(raw_value, entry.result)
        if path is not None:
            return (
                {"value": raw_value, "tool": entry.tool_name, "arguments": entry.arguments, "path": path},
                None,
            )
    return None, (
        f"supporting_values entry {label!r}={raw_value!r} does not appear in the "
        "result of any cited tool call"
    )


def _resolve_derived_value(
    entry: dict[str, Any], matched_entries: list[ToolCallLogEntry]
) -> tuple[Optional[str], Optional[dict[str, Any]], Optional[str]]:
    """Resolve one derived_values list item - always {label, op, of, value,
    field?}, never inferred from a differently-shaped submission (the
    schema/prompt ask for this exact shape; a malformed item is rejected,
    not reinterpreted - same principle as _resolve_literal_value).

    Returns (label, resolved_record, failure_reason) - resolved_record is
    None iff failure_reason is set.
    """
    label = entry.get("label")
    op = entry.get("op")
    of = entry.get("of")
    field = entry.get("field")
    claimed_value = entry.get("value")

    if not isinstance(label, str) or op not in _DERIVED_OPS or not isinstance(of, dict):
        return label, None, (
            f"derived_values entry {entry!r} is not a well-formed "
            "{label, op, of, value} object - label must be a string, op must be "
            "one of count/min/max, and of must be a {tool, arguments} object"
        )

    source_entry = _find_matching_call(of, matched_entries)
    if source_entry is None:
        return label, None, (
            f"derived_values entry {label!r} has op={op!r} but its 'of' {of!r} "
            "does not match any of this finding's own cited tool_calls"
        )

    ok, computed, path = _compute_derived_value(op, field, source_entry.result.get("data"))
    if not ok:
        return label, None, (
            f"derived_values entry {label!r}: op={op!r} could not be computed from "
            f"{of!r}'s result (not a list, or no numeric values present)"
        )
    if not _values_equal(claimed_value, computed):
        return label, None, (
            f"derived_values entry {label!r}: claimed {claimed_value!r} but "
            f"independently computing {op}(...) over the cited call's result gives "
            f"{computed!r} - the validator does not take the model's word for a "
            "derived value"
        )
    return label, {
        "value": computed,
        "tool": source_entry.tool_name,
        "arguments": source_entry.arguments,
        "derived_op": op,
        "path": path,
    }, None


def _validate_and_filter_findings(
    raw_findings: list[dict[str, Any]], call_log: list[ToolCallLogEntry]
) -> tuple[list[Finding], list[RejectedFinding]]:
    """The structural (code-level) enforcement this milestone exists to
    build: a finding survives only if every tool call it cites really
    happened, and every value it cites either literally appears in a cited
    call's result (recorded by exact path - see _find_value_path) or is a
    count/min/max the validator independently recomputes and confirms
    matches the model's claim (see _compute_derived_value). This is the
    only gate - it runs regardless of how the system prompt is worded, and
    a prompt change can never bypass it.
    """
    accepted: list[Finding] = []
    rejected: list[RejectedFinding] = []

    for raw in raw_findings:
        claim = raw.get("claim", "")
        cited_calls = raw.get("tool_calls", [])
        supporting_values = raw.get("supporting_values", {})
        derived_values = raw.get("derived_values", [])
        caveats = raw.get("caveats", [])

        if not cited_calls:
            rejected.append(RejectedFinding(claim=claim, reason="no tool_calls cited - nothing to trace"))
            continue

        matched_entries: list[ToolCallLogEntry] = []
        untraceable = None
        for cited in cited_calls:
            match = _find_matching_call(cited, call_log)
            if match is None:
                untraceable = cited
                break
            matched_entries.append(match)

        if untraceable is not None:
            rejected.append(
                RejectedFinding(
                    claim=claim,
                    reason=(
                        f"cited tool_calls entry {untraceable!r} does not match any "
                        "tool call actually made during this investigation"
                    ),
                )
            )
            continue

        resolved_supporting: dict[str, dict[str, Any]] = {}
        resolved_derived: dict[str, dict[str, Any]] = {}
        failure_reason: Optional[str] = None

        for label, raw_value in supporting_values.items():
            resolved, failure_reason = _resolve_literal_value(label, raw_value, matched_entries)
            if failure_reason is not None:
                break
            resolved_supporting[label] = resolved

        if failure_reason is None:
            for derived_entry in derived_values:
                label, resolved, failure_reason = _resolve_derived_value(derived_entry, matched_entries)
                if failure_reason is not None:
                    break
                resolved_derived[label] = resolved

        if failure_reason is not None:
            rejected.append(RejectedFinding(claim=claim, reason=failure_reason))
            continue

        accepted.append(
            Finding(
                claim=claim,
                supporting_values=resolved_supporting,
                derived_values=resolved_derived,
                tool_calls=cited_calls,
                caveats=caveats,
            )
        )

    return accepted, rejected


def _compute_cost(
    model: str, input_tokens: int, output_tokens: int, pricing_override: Optional[dict[str, float]] = None
) -> float:
    """`pricing_override` lets a caller assert a real, known price for a
    model that isn't in PRICING_PER_MTOK (that table is Anthropic
    production pricing only) - e.g. the TEMPORARY Gemini test harness
    passing {"input": 0.0, "output": 0.0} because the free tier genuinely
    costs $0, not because the price is unknown. Omitting it preserves the
    original behavior exactly: an unlisted model still raises rather than
    silently reporting a guessed or zero cost.
    """
    pricing = pricing_override if pricing_override is not None else PRICING_PER_MTOK.get(model)
    if pricing is None:
        raise ValueError(
            f"No pricing entry for model {model!r} in PRICING_PER_MTOK - add one "
            "before reporting cost for this model; cost is never silently "
            "reported as zero or guessed."
        )
    return (input_tokens / 1_000_000) * pricing["input"] + (output_tokens / 1_000_000) * pricing["output"]


def investigate_session(
    year: int,
    round_number: int,
    session_type: str = "R",
    model: str = DEFAULT_MODEL,
    client: Optional["anthropic.Anthropic"] = None,
    api_key: Optional[str] = None,
    cost_per_mtok: Optional[dict[str, float]] = None,
) -> InvestigationRun:
    """Run one investigation of one persisted session end-to-end: resolve
    which file will be investigated (failing fast, before spending any
    tokens, if nothing is persisted for it), run the manual tool-use loop,
    and structurally validate whatever submit_findings call ends it.

    Args:
        year, round_number, session_type: identify the persisted session,
            same identification scheme as every Milestone 1 tool.
        model: defaults to claude-opus-5 - see docs/agent_tools.md /
            Milestone 2 report for why.
        client: inject a pre-built client (real or a test double) to avoid
            constructing one from environment credentials - this is how
            offline tests run the loop without touching the network.
        api_key: only consulted when `client` is None. If omitted, read
            from ANTHROPIC_API_KEY - see MissingCredentialError below for
            why nothing else is ever consulted.
        cost_per_mtok: override PRICING_PER_MTOK for this call - see
            _compute_cost. Only meant for a non-Anthropic model plugged in
            via `client` (e.g. the TEMPORARY Gemini test harness); leave
            unset for a real Anthropic model.

    Raises:
        AgentDependencyError: `anthropic` is not installed.
        MissingCredentialError: no client was given and ANTHROPIC_API_KEY
            is not set.
        SAIF1Error: no persisted result exists for the requested session -
            checked before any API call is made.
    """
    _require_anthropic()

    index = load_season_index(year, session_type)
    source_result = next(
        (r for r in index.results if r["session"]["round_number"] == round_number), None
    )
    if source_result is None:
        raise SAIF1Error(
            f"No persisted result for {year} round {round_number} ({session_type}) - "
            "nothing to investigate. Checked before any API call was made."
        )

    if client is None:
        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not resolved_key:
            raise MissingCredentialError(
                "ANTHROPIC_API_KEY is not set. This function reads that "
                "environment variable only - it never accepts a key as an "
                "argument from a CLI, never logs one, and never falls back "
                "to any other source. Set ANTHROPIC_API_KEY and retry."
            )
        client = anthropic.Anthropic(api_key=resolved_key)

    event_name = source_result["session"]["event_name"]
    tools = build_anthropic_tools() + [_SUBMIT_FINDINGS_TOOL]
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": (
                f"Investigate the {year} {event_name} ({session_type}), round "
                f"{round_number}."
            ),
        }
    ]

    call_log: list[ToolCallLogEntry] = []
    total_input_tokens = 0
    total_output_tokens = 0
    tokens_per_round: list[tuple[int, int]] = []
    submitted_input: Optional[dict[str, Any]] = None
    final_stop_reason: Optional[str] = None
    rounds_used = 0

    for round_index in range(1, MAX_TOOL_ROUNDS + 1):
        rounds_used = round_index
        response = client.messages.create(
            model=model,
            max_tokens=4096,
            system=_SYSTEM_PROMPT,
            tools=tools,
            messages=messages,
        )
        total_input_tokens += response.usage.input_tokens
        total_output_tokens += response.usage.output_tokens
        tokens_per_round.append((response.usage.input_tokens, response.usage.output_tokens))
        final_stop_reason = response.stop_reason

        if response.stop_reason != "tool_use":
            # end_turn / max_tokens / stop_sequence / refusal / pause_turn /
            # model_context_window_exceeded without ever calling
            # submit_findings: a graceful empty outcome (see module
            # docstring point 4), not a crash. final_stop_reason is
            # recorded on the run for diagnostics.
            break

        messages.append({"role": "assistant", "content": response.content})
        tool_use_blocks = [b for b in response.content if b.type == "tool_use"]

        submit_block = next((b for b in tool_use_blocks if b.name == "submit_findings"), None)
        if submit_block is not None:
            submitted_input = submit_block.input
            break

        tool_results = []
        for block in tool_use_blocks:
            content, is_error = call_tool(block.name, block.input)
            call_log.append(
                ToolCallLogEntry(tool_name=block.name, arguments=dict(block.input), result=content)
            )
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(content),
                    "is_error": is_error,
                }
            )
        messages.append({"role": "user", "content": tool_results})

    if submitted_input is None:
        findings, rejected = [], []
        raw_input: dict[str, Any] = {"findings": []}
    else:
        raw_input = submitted_input
        findings, rejected = _validate_and_filter_findings(
            submitted_input.get("findings", []), call_log
        )

    cost = _compute_cost(model, total_input_tokens, total_output_tokens, pricing_override=cost_per_mtok)

    return InvestigationRun(
        findings=findings,
        rejected_findings=rejected,
        call_log=call_log,
        model=model,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        cost_usd=cost,
        final_stop_reason=final_stop_reason,
        rounds_used=rounds_used,
        event_name=event_name,
        source_methodology_version=index.methodology_version,
        raw_submit_findings_input=raw_input,
        tokens_per_round=tokens_per_round,
    )


def save_findings(
    run: InvestigationRun,
    *,
    year: int,
    round_number: int,
    session_type: str,
    output_dir: Path = DEFAULT_FINDINGS_DIR,
    harness: bool = False,
    provider_host: Optional[str] = None,
) -> Path:
    """Persist one InvestigationRun to its own file, separate from
    data/results/ (the deterministic layer) as required: this content is
    LLM-generated and must never be mistaken for it. `llm_generated: true`
    is the first real key in the document specifically so it is visible
    within one line of opening the file.

    `harness`/`provider_host` are additive, off by default: the real
    (Anthropic) path never passes them, so its output is byte-identical to
    before this parameter existed. Set `harness=True` (with `provider_host`
    naming the API host, never the key) only when saving output from the
    temporary Gemini test harness - see harness_openai_compat.py - so that
    output can never be mistaken for a real Claude investigation even if it
    ends up in the same directory tree by mistake.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    provenance = {
        "content_type": "saif1_agent_findings",
        "model": run.model,
        "anthropic_sdk_version": anthropic.__version__ if anthropic is not None else None,
        "agent_version": AGENT_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "session_analyzed": {
            "year": year,
            "round_number": round_number,
            "session_type": session_type,
            "event_name": run.event_name,
        },
        "source_methodology_version": run.source_methodology_version,
        "final_stop_reason": run.final_stop_reason,
        "rounds_used": run.rounds_used,
    }
    if harness:
        provenance["harness"] = True
        provenance["provider_host"] = provider_host

    document = {
        "llm_generated": True,
        "provenance": provenance,
        "cost": {
            "input_tokens": run.input_tokens,
            "output_tokens": run.output_tokens,
            "usd": round(run.cost_usd, 6),
            "tokens_per_round": [{"input_tokens": i, "output_tokens": o} for i, o in run.tokens_per_round],
        },
        "findings": [asdict(f) for f in run.findings],
        "rejected_findings": [asdict(r) for r in run.rejected_findings],
    }

    filename = f"{year}_{round_number:02d}_{slugify(run.event_name)}_{session_type}.json"
    path = output_dir / filename
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return path
