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
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from saif1.agent.adapter import build_anthropic_tools, call_tool
from saif1.agent.measurement_notes import measurement_notes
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

# Output budget per response. It was 4096 until the first real Claude run: three
# Opus 5 investigations of Monaco each ended on stop_reason "max_tokens" with the
# submit_findings call cut off mid-JSON, and the loop reported all three as "no
# findings". Output is 7-10k tokens against ~170k input, so the cap was costing
# far more than it saved.
MAX_OUTPUT_TOKENS = 16384

# An analyst picks what matters. An open brief invites a model to report
# everything it noticed; five strong findings beat fifteen weak ones. Enforced
# three ways: the tool schema (maxItems), the prompt, and - because a model can
# ignore a schema - the loop, which rejects any finding beyond the fifth with a
# reason and lets the repair turn fix it.
MAX_FINDINGS = 5


class IncompleteRunError(SAIF1Error):
    """The loop ended WITHOUT the model submitting: the response was cut off
    (stop_reason "max_tokens"), the model stopped or refused without calling
    submit_findings, or the tool rounds ran out.

    This is an error, never an empty result. A truncated submission and a
    genuine "nothing notable" are completely different outcomes - the first
    once cost $3.29 and three files saying "no findings" when the model had
    produced findings and the harness had thrown them away. A genuine empty
    result comes only from the model SUBMITTING an empty list.

    `run` is the partial InvestigationRun (tokens, cost, call log, the reason in
    `run.incomplete_reason`), so the spend is never lost and the caller can
    record the run as incomplete.
    """

    def __init__(self, reason: str, run: "InvestigationRun") -> None:
        super().__init__(f"investigation incomplete: {reason} (no submit_findings call was completed)")
        self.reason = reason
        self.run = run

_SYSTEM_PROMPT = """You are investigating one Formula 1 session for SAIF1, an F1 analytics \
project. You have tools that read that session's already-computed, persisted \
analysis (pace, stints, tyre degradation, pit stops, exclusions, and \
season-long teammate comparisons). You do not have access to raw timing \
data, FastF1, or any other source - only these tools.

Your job is to find what is genuinely notable about this session and report \
it as structured findings by calling submit_findings exactly once, when you \
are done. Hard rules, with no exceptions:

1. Never state a number that did not come from a tool call, and never type a number into prose at all. Your claim is a claim_template: a sentence with NAMED SLOTS in curly braces, e.g. "{retirement_count} drivers retired on lap {first_lap}" or "VER was {gap:.1f}s faster". Every slot must be the label of one of THIS finding's supporting_values or derived_values entries; the sentence is then rendered from those validated values, so a number can only appear in the output by being a slot. An optional format spec is allowed only as {label:.Nf} (N = decimal places, numbers only) - use it to round, e.g. {gap:.1f} for 0.6047 gives 0.6. Any digit, number-word (zero, one, two, ... twenty), "none", "no" used as a quantity ("no penalties") or ordinal (first, second, ... twentieth) you type directly into the template text - "4 drivers", "four drivers", "lap 1", even the year - is rejected as an unbound number: make it a slot. There are NO typed-number exceptions, and that includes uses that are not quantities: the rule looks at words, not meaning, so "one set of tyres", "the two of them", "no figures exist" and "none of the laps" are all rejected exactly like "4 drivers". The fix is always to rephrase or to bind, never to argue the word is harmless. Real rejections from a live run and how they were rephrased: (a) "on one set of {compound} tyres" -> "on the same set of {compound} tyres"; (b) "The two ran different tyre strategies" -> "Their tyre strategies differed"; (c) "no race-pace or degradation figures exist for these drivers" -> "The tools do not expose race-pace or degradation figures for these drivers" (\"no figures exist\" asserts a count of zero, which must be bound like any count; a statement about what the tools expose asserts no count). The session's year and round number are built-in slots you never define: {year} and {round_number}. Caveats work exactly the same way: each caveats entry is a template using the same finding's labels. A slot naming a label that does not exist is rejected too. Findings with any unbound number or slot are dropped before anyone sees them, so there is no benefit to shortcuts.

supporting_values and derived_values are two DIFFERENT fields - do not mix \
them up or flatten one into the other:
- supporting_values: label -> an object saying EXACTLY where a literal sits: \
{"value": <the number or string>, "of": {"tool": <name>, "arguments": \
{...}}, "path": [<dict keys and integer list indices into that call's \
data>]}, e.g. {"VER_median_lap_s": {"value": 91.234, "of": {"tool": \
"get_race_pace", "arguments": {...}}, "path": ["median_lap_time_s"]}} or, \
for a row of get_session_summary, {"LEC_finish": {"value": 1, "of": \
{"tool": "get_session_summary", "arguments": {...}}, "path": ["drivers", 0, \
"finish_position"]}}. The validator checks the cited result at exactly that \
path equals your value - it does NOT search for the value, so a wrong path is \
rejected even if the number exists elsewhere. Read the index/key off the tool \
result you were given. "of" may be omitted only if the finding cites exactly \
one tool call.
- derived_values: a LIST of objects, one per derived number, each shaped \
EXACTLY as {"label": <str>, "op": "count"|"min"|"max"|"list", "of": {"tool": \
<name>, "arguments": {...}}, "value": <your computed value>, "field": \
<for min/max over a list of objects, e.g. "pit_lane_time_s", and REQUIRED for "list" over a list of objects, e.g. "full_name">, "path": \
<only if the cited call's result is a dict of named lists rather than a \
bare list - e.g. ["zero_usable_laps"] to count get_notable_candidates' own \
zero_usable_laps list, or ["retirements"] for its retirements list>}. Use \
this for a COUNT, MINIMUM, or MAXIMUM over a list a tool returned - \
"Verstappen made two pit stops", "five drivers retired", "the longest \
stint was 32 laps" - do not avoid a claim like this just because the \
number isn't a literal field; this is independently recomputed and \
checked, so get it right, but do not omit it and do not put "op"/"of"/ \
"value" directly into supporting_values - they belong in their own \
derived_values entry, never as loose keys. get_notable_candidates and \
get_session_summary return a DICT of several named lists, not one bare \
list - use "path" to say which named list you mean; without a path there \
is nothing to count.

NAMES ARE FACTS TOO. Never type a driver's name, driver code, or a team \
name into a template - the validator rejects any driver code, full name, \
name part or team name of THIS session that appears as typed text. Bind them \
instead: a supporting_values string at an exact path ({"GAS_name": \
"Pierre Gasly"} - a full_name, team or driver code that really appears in a \
cited result) used as {GAS_name}, or - for several at once - a derived value \
with op "list": {"label": "retiree_names", "op": "list", "of": <the \
get_notable_candidates call>, "path": ["retirements"], "field": "full_name", \
"value": ["Esteban Ocon", ...]} where value is exactly the names in the \
list's own order, then written as {retiree_names} (rendered "A, B and C").

A bound name must carry its own row's facts. When you bind a driver or \
team string in supporting_values, ALSO bind at least one non-name value \
from that same driver's row of the same result - typically that driver's \
finish_position, grid_position or status (it need not appear in the \
sentence). Binding "Charles Leclerc" alone proves only that he is on the \
roster; a claim that someone won, started on pole, or retired must be \
backed by THAT driver's own position/status, not another driver's. A name \
bound without a same-row value is rejected. (Names inside a derived "list" \
value are exempt - the list you pluck them from already says what they are.)

A min or max derived value bound beside a driver's name must ALSO appear as \
a field of that same driver's own row in a cited result (for a position \
change, that driver's own position_changes entry) - not merely be the \
session's extreme, which may belong to someone else. If it is not in the \
named driver's own row, bind that driver's own value as a supporting_values \
literal instead.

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
report - an empty, honest result is a correct result. Submit at most FIVE \
findings: an analyst chooses what matters most, and a sixth finding is rejected. \
Investigating widely is fine; reporting everything you noticed is not.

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

7. If a submitted finding is rejected, you will be told which one and why, \
and given exactly one chance to fix it - by making more tool calls and/or \
resubmitting. Use that chance if it's offered; if you resubmit again after \
that, whatever passes or fails at that point is final.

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
                "maxItems": MAX_FINDINGS,
                "description": "Zero to five structured findings - the ones that matter most. Empty is valid and expected when nothing is notable.",
                "items": {
                    "type": "object",
                    "properties": {
                        "claim_template": {
                            "type": "string",
                            "description": (
                                "The finding as a sentence with NAMED SLOTS in curly braces, "
                                "e.g. \"{retirement_count} drivers retired on lap {first_lap}\" "
                                "or \"VER was {gap:.1f}s faster\". Every slot must be the "
                                "label of one of this finding's supporting_values or "
                                "derived_values entries; the sentence is rendered from those "
                                "validated values. Optional format spec only as {label:.Nf}. "
                                "Never type a digit or number-word directly into the text "
                                "(only the session's own year/round number may appear as "
                                "typed text) - make it a slot. State only what the numbers "
                                "support - never assert a cause the data can't demonstrate."
                            ),
                        },
                        "supporting_values": {
                            "type": "object",
                            "description": (
                                "Literals only - label -> {\"value\": <number or string>, \"of\": "
                                "<a cited tool call>, \"path\": [<dict keys / integer indices into "
                                "that call's data>]}, e.g. {\"LEC_finish\": {\"value\": 1, \"of\": "
                                "{...}, \"path\": [\"drivers\", 0, \"finish_position\"]}}. The "
                                "validator checks the result at exactly that path equals the "
                                "value; it never searches for the value. \"of\" may be omitted "
                                "only when the finding cites exactly one tool call. Names must "
                                "be bound this way (with a same-row sibling) or with a list "
                                "derived value - never typed into the template. Never put \"op\"/\"of\"/\"value\" keys in here - a "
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
                                    "op": {"type": "string", "enum": ["count", "min", "max", "list"]},
                                    "of": {
                                        "type": "object",
                                        "description": "The single tool call (must also appear in tool_calls below) this is computed over.",
                                        "properties": {
                                            "tool": {"type": "string"},
                                            "arguments": {"type": "object"},
                                        },
                                        "required": ["tool", "arguments"],
                                    },
                                    "value": {"type": ["number", "array"], "description": "Your computed value - a number for count/min/max, or for op=list the array of values plucked from `field` in the list's own order. Checked independently, not taken on trust."},
                                    "field": {"type": "string", "description": "For min/max over a list of objects (e.g. 'pit_lane_time_s'), and REQUIRED for op=list over a list of objects (e.g. 'full_name')."},
                                    "path": {
                                        "type": "array",
                                        "description": (
                                            "Optional. Dict keys / list indices to navigate into the "
                                            "cited call's result before applying op - e.g. "
                                            "[\"zero_usable_laps\"] to count get_notable_candidates' own "
                                            "zero_usable_laps list, or [\"retirements\"] for its "
                                            "retirements list. Omit entirely when the result is already "
                                            "a bare list (get_pit_stops, get_stints)."
                                        ),
                                        "items": {"type": ["string", "integer"]},
                                    },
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
                            "description": (
                                "Known limitations bearing on this specific claim, each a "
                                "template with the same slot rules as claim_template (slots "
                                "are labels of this finding's supporting_values/"
                                "derived_values; no typed numbers). May be empty only if "
                                "genuinely none apply."
                            ),
                            "items": {"type": "string"},
                        },
                    },
                    "required": ["claim_template", "supporting_values", "derived_values", "tool_calls", "caveats"],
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
    # `claim`/`caveats` above are the RENDERED sentences (what a reader
    # sees); these are the templates they were rendered from. Keeping both
    # is what lets every number in the output be shown as a citation: each
    # slot names a label, each label resolves to a value + tool call + path.
    claim_template: str = ""
    caveat_templates: list[str] = field(default_factory=list)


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
    # The one-repair-turn mechanism (Milestone 2 review): when the first
    # submit_findings attempt has any rejections, the model gets the
    # reasons back and exactly one chance to fix them. findings/
    # rejected_findings above are always the FINAL result; these two
    # fields preserve what the FIRST attempt looked like, so a findings
    # file can show both passes rather than only the outcome. Equal to
    # the final result whenever no repair was needed or offered.
    repair_offered: bool = False
    first_pass_findings: list[Finding] = field(default_factory=list)
    first_pass_rejected_findings: list[RejectedFinding] = field(default_factory=list)
    # The verbatim first submit_findings input - rejection reasons without
    # the JSON that caused them make diagnosis guesswork. Equal to
    # raw_submit_findings_input whenever no repair was needed.
    first_pass_raw_submit_findings_input: dict[str, Any] = field(default_factory=dict)
    # (round, tool_name, bytes of the JSON tool result sent back to the
    # model) for every regular tool call - settles which tool causes each
    # step in tokens_per_round instead of inferring it. Diagnostic only.
    tool_result_bytes: list[tuple[int, str, int]] = field(default_factory=list)
    # Why the run is INCOMPLETE (None for a run that ended by a submit_findings
    # call): "stop_reason:max_tokens", "stop_reason:end_turn", ... or
    # "max_rounds_exhausted". A run with this set is never returned - it is
    # attached to an IncompleteRunError. See that class.
    incomplete_reason: Optional[str] = None
    # A first submission exists but the REPAIR turn did not complete (truncated,
    # stopped, or out of rounds): the first-pass result is kept, this says why
    # the second chance never landed.
    repair_incomplete_reason: Optional[str] = None


def _values_equal(a: Any, b: Any) -> bool:
    """Same tolerance rules used throughout this module: float-tolerant
    numeric comparison, no bool<->int coercion (True/False and 1/0 are not
    the same claim about the data)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)
    return a == b


# Deliberately tiny and closed, per review: a natural-language race finding
# is very often a count ("two pit stops", "five retirements") or an extreme
# ("the longest stint") over a list a tool already returned - rejecting
# every such claim as "unsupported" (the pre-review behavior) steers the
# agent away from the most ordinary way to describe a race. Anything
# outside this set stays literal-match; extending it is a design
# discussion, not a one-line addition.
# "list" was added by review to close the string-shaped version of the number
# hole (a model naming drivers from its own head): the validator plucks
# `field` from the list itself and compares to the claimed list. Nothing
# else is approved with it.
_DERIVED_OPS = {"count", "min", "max", "list"}


def _resolve_data_path(data: Any, path: Optional[list]) -> tuple[bool, Any, str]:
    """Walk `path` (a list of dict keys and/or list indices) into `data`
    (one cited call's own result["data"]) before a derived op is applied -
    e.g. path=["zero_usable_laps"] to reach get_notable_candidates' own
    zero_usable_laps sub-list, so a tool that correctly returns a dict of
    named sub-lists never has to be flattened to suit this validator (see
    the Milestone 2 review).

    Deliberately dumb: no wildcards, no filters, no query language - each
    step is either a literal dict key or an integer list index, resolved
    exactly or not at all. If a real question needs anything smarter than
    that, it needs a new tool, not a smarter path.

    `path` of None or [] means "use data as-is" - the original, unchanged
    behavior for every derived value that doesn't need to drill into
    anything (get_pit_stops, get_stints, ... - already bare lists).

    Returns (ok, resolved_value, path_description). ok=False means some
    step didn't resolve (wrong key, out-of-range index, or the current
    value at that point isn't the right shape for the step) - a rejection,
    not a silent skip.
    """
    current = data
    path_repr = "data"
    if not path:
        return True, current, path_repr
    for step in path:
        if isinstance(step, str) and isinstance(current, dict) and step in current:
            current = current[step]
            path_repr += f".{step}"
        elif (
            isinstance(step, int)
            and not isinstance(step, bool)
            and isinstance(current, list)
            and 0 <= step < len(current)
        ):
            current = current[step]
            path_repr += f"[{step}]"
        else:
            return False, None, path_repr
    return True, current, path_repr


def _compute_derived_value(op: str, field: Optional[str], data: Any) -> tuple[bool, Any, str]:
    """Independently compute `op` over `data` (already resolved to the
    right point via _resolve_data_path, above) - the validator's own
    arithmetic, never the model's claim; see the "value" comparison in
    _validate_and_filter_findings for where a wrong claimed count actually
    gets caught.

    Returns (ok, computed_value, path_description) - path_description
    always starts with the literal string "data" here (the caller
    combines it with _resolve_data_path's own prefix - see
    _resolve_derived_value). ok=False means `op` could not be computed
    from this data at all (not a list, or - for min/max - no numeric
    values present), which the caller treats as a rejection, not a silent
    skip.
    """
    if not isinstance(data, list):
        return False, None, ""
    if op == "list":
        # Strict, unlike min/max: every item must yield a scalar, because a
        # silently skipped item would make "the list of X" quietly wrong.
        plucked = []
        for item in data:
            value = item.get(field) if (field is not None and isinstance(item, dict)) else (item if field is None else None)
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                return False, None, ""
            plucked.append(value)
        return True, plucked, (f"data[].{field}" if field is not None else "data[]")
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
    """Resolve one supporting_values entry. The model must say WHERE the
    value came from: {"value": ..., "of": <cited call>, "path": [...]} and
    the validator checks that the cited result at that exact path equals
    that value. There is no searching for the value and no fallback to it
    (a search reintroduces the ambiguity this removes: a first match can be
    another driver's row, so "RUS_grid = 1" was once recorded as sourced
    from Hamilton's row - a confident, inspectable, wrong trail).

    `of` may be omitted only when the finding cites exactly one tool call,
    where it is unambiguous rather than guessed. `path` is resolved exactly
    like a derived value's path (_resolve_data_path: dict keys and integer
    indices relative to the result's data, no wildcards, no filters).

    Returns (resolved_record, failure_reason) - exactly one is None. The
    record carries the exact path, so the accepted Finding's citation is
    correct by construction.
    """
    if _looks_like_misplaced_derived_value(label, raw_value):
        return None, (
            f"supporting_values entry {label!r} looks like part of a derived value "
            "(op/of/value) supplied as a literal - a derived (count/min/max/list) value "
            "must be its own {label, op, of, value} object in the separate "
            "derived_values list, never a key or value inside supporting_values"
        )

    shape = (
        f"supporting_values entry {label!r} must be an object "
        '{"value": ..., "of": <cited tool call>, "path": [...]} saying exactly where in a '
        f"cited result the value sits, got {raw_value!r}"
    )
    if not isinstance(raw_value, dict) or "value" not in raw_value:
        return None, shape
    path = raw_value.get("path")
    if not isinstance(path, list) or not path:
        return None, shape

    of = raw_value.get("of")
    if of is None:
        if len(matched_entries) != 1:
            return None, (
                f"supporting_values entry {label!r} omits 'of', which is only allowed when the "
                "finding cites exactly one tool call - name the call this value comes from"
            )
        source = matched_entries[0]
    else:
        source = _find_matching_call(of, matched_entries) if isinstance(of, dict) else None
        if source is None:
            return None, (
                f"supporting_values entry {label!r} has an 'of' {of!r} that does not match any "
                "of this finding's own cited tool_calls"
            )

    ok, actual, path_repr = _resolve_data_path(source.result.get("data"), path)
    if not ok:
        return None, (
            f"supporting_values entry {label!r}: path {path!r} does not resolve within the "
            "cited result - check the exact key names/indices"
        )
    if actual is None or isinstance(actual, (dict, list, bool)):
        return None, (
            f"supporting_values entry {label!r}: path {path!r} resolves to {actual!r}, which is "
            "not a string or number - point at the scalar field itself"
        )
    if not _values_equal(raw_value["value"], actual):
        return None, (
            f"supporting_values entry {label!r}: claimed {raw_value['value']!r} but the cited "
            f"result at path {path_repr} is {actual!r}"
        )
    return {"value": actual, "tool": source.tool_name, "arguments": source.arguments, "path": path_repr}, None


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
    path = entry.get("path")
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

    path_ok, path_data, path_prefix = _resolve_data_path(source_entry.result.get("data"), path)
    if not path_ok:
        return label, None, (
            f"derived_values entry {label!r}: path {path!r} does not resolve within "
            f"{of!r}'s result - check the exact key names/indices"
        )

    ok, computed, sub_path = _compute_derived_value(op, field, path_data)
    if not ok:
        return label, None, (
            f"derived_values entry {label!r}: op={op!r} could not be computed from "
            f"{of!r}'s result at path {path_prefix!r} (not a list, no numeric values "
            "present, or - for op=list - an item without a string/number at `field`)"
        )
    if op == "list":
        matches = (
            isinstance(claimed_value, list)
            and len(claimed_value) == len(computed)
            and all(_values_equal(c, m) for c, m in zip(claimed_value, computed))
        )
    else:
        matches = _values_equal(claimed_value, computed)
    if not matches:
        return label, None, (
            f"derived_values entry {label!r}: claimed {claimed_value!r} but "
            f"independently computing {op}(...) over the cited call's result gives "
            f"{computed!r} - the validator does not take the model's word for a "
            "derived value"
        )
    # sub_path always starts with the literal "data" (see
    # _compute_derived_value); combine it onto _resolve_data_path's own
    # prefix so the recorded path reads as one continuous path into the
    # cited call's result, e.g. "data.zero_usable_laps" (path=
    # ["zero_usable_laps"], op=count) or "data[].pit_lane_time_s"
    # (path=None, op=max, field="pit_lane_time_s" - unchanged from before
    # this feature existed).
    full_path = path_prefix + sub_path[len("data"):]
    return label, {
        "value": computed,
        "tool": source_entry.tool_name,
        "arguments": source_entry.arguments,
        "derived_op": op,
        "path": full_path,
    }, None


# One through twenty, per review - models write counts as words
# constantly ("four drivers"), and an unchecked word is the same hole as
# an unchecked digit. Deliberately not a general word-to-number parser -
# twenty-one and above simply never match, which is a known, accepted gap
# for this milestone, not a silent extension of the set.
_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20,
    # Zero and its spoken forms (Milestone 4 review): "led zero laps" is an
    # unbound quantity exactly like "led four laps", and slipped through on a
    # live injection test because "zero" was not on the list. "none" and "no"
    # are the same claim in other words ("no penalties", "none retired"); the
    # rule is absolute like every other word here - an absence is a number and
    # must be bound (count 0), not typed.
    "zero": 0, "none": 0, "no": 0,
    # Ordinals (review): "PIA finished second" with no bound finish position
    # is the same hole as a typed digit - the number is in the sentence, the
    # binding is not. Same rule, same scan.
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
    "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11,
    "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
    "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19,
    "twentieth": 20,
}
_NUMBER_WORD_PATTERN = re.compile(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b", re.IGNORECASE)
# Negative lookbehind stops a hyphenated range like "laps 36-70" from being
# misread as "36" and "-70" - "-" only counts as a sign when it isn't
# glued to a preceding digit (i.e. there's a space, punctuation, or
# start-of-string right before it).
_DIGIT_NUMBER_PATTERN = re.compile(r"(?<!\d)-?\d+\.\d+|(?<!\d)-?\d+")


def _extract_numbers_with_precision(text: str) -> list[tuple[float, int]]:
    """Every digit number and cardinal number-word (one..twenty) written in
    `text`, as (value, decimal_places). Used only as the BACKSTOP over
    template text (slots removed) - see _bind_template.
    """
    found: list[tuple[float, int]] = []
    for match in _DIGIT_NUMBER_PATTERN.finditer(text):
        raw = match.group()
        decimals = len(raw.split(".", 1)[1]) if "." in raw else 0
        found.append((float(raw), decimals))
    for match in _NUMBER_WORD_PATTERN.finditer(text):
        found.append((float(_NUMBER_WORDS[match.group(1).lower()]), 0))
    return found


# {label} or {label:.Nf} - the ONLY slot syntax. Deliberately not Python's
# full str.format mini-language: no attribute access, indexing, conversions
# or arbitrary specs, so rendering stays a fixed, auditable operation.
# Slots the harness binds itself from the session it already knows - the
# model never defines these and never types the numbers they stand for.
_SYSTEM_SLOT_LABELS = ("year", "round_number")
_SLOT_PATTERN = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)(?::\.(\d)f)?\}")


class _JoinedList(list):
    """A validated `list`-op result, marked so the renderer joins it. Only a
    derived list-op value is ever wrapped in this; a plain list literal in
    supporting_values is still unrenderable."""


def _join_list(items: list) -> str:
    """The one fixed rendering of a list slot: "A", "A and B", "A, B and C".
    Order is the source list's own order, never the model's."""
    texts = [str(item) for item in items]
    if len(texts) == 1:
        return texts[0]
    return ", ".join(texts[:-1]) + " and " + texts[-1]


def _render_slot_value(label: str, value: Any, decimals: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Returns (rendered_text, failure_reason)."""
    if isinstance(value, _JoinedList):
        if decimals is not None:
            return None, f"slot {{{label}:.{decimals}f}} applies a numeric format to a list value"
        if not value:
            return None, f"slot {{{label}}} is an empty list - nothing to render (use a count of 0 instead)"
        return _join_list(value), None
    if isinstance(value, bool) or value is None or isinstance(value, (list, dict)):
        return None, f"slot {{{label}}} is bound to a value that cannot be rendered into a sentence ({value!r})"
    if decimals is not None:
        if not isinstance(value, (int, float)):
            return None, f"slot {{{label}:.{decimals}f}} applies a numeric format to a non-numeric value ({value!r})"
        return f"{value:.{int(decimals)}f}", None
    if isinstance(value, int):
        return str(value), None
    if isinstance(value, float):
        return f"{value:.6g}", None
    return str(value), None


# A negative number that directly follows a word already meaning "loss" would
# render a double negative ("losing -6 places" reads as gaining six). The renderer,
# not the prompt, owns this: the bound value stays signed; only its rendering
# after such a word is the magnitude. Adjacent words only - no reading of meaning.
_LOSS_LEAD = re.compile(r"\b(?:los(?:e|es|ing|t)|loss(?:es)? of|drop(?:s|ped|ping)?|fell|fall(?:s|ing)?|down)(?:\s+by)?\s*$", re.IGNORECASE)


def _magnitude_after_loss_word(template_before: str, value: Any) -> Any:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value < 0 and _LOSS_LEAD.search(template_before):
        return -value
    return value


def _fold(text: str) -> str:
    """ASCII-fold and casefold, so "Hülkenberg" and "hulkenberg" compare equal."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").casefold()


def _build_identifier_lexicon(roster: list[dict[str, Any]]) -> list[tuple[str, str, "re.Pattern[str]", bool]]:
    """The exact set of driver/team identifiers of THIS session, taken from
    its own drivers[] roster in the source result file - no heuristics, no
    NLP, no external list. Entries are (identifier, kind, pattern, fold).

    - driver codes ("PER") are matched case-sensitively, whole word only:
      "PER" is Perez, but "per lap" is English, and folding would reject
      the latter;
    - full names and team names are matched whole-word after folding;
      a team name that is all capitals ("RB") is treated like a code;
    - EXTENSION beyond the ruling's literal list (abbreviation, full name,
      team): each name part of length >= 4 ("Ocon", "Hulkenberg") is also a
      lexicon entry, because the model's own habit (seen live) is to write
      surnames - a backstop that only knew full names would miss the very
      example it exists for. Flagged in the report; trivially removable.
    """
    entries: list[tuple[str, str, "re.Pattern[str]", bool]] = []
    seen: set[tuple[str, bool]] = set()

    def add(identifier: Any, kind: str, case_sensitive: bool) -> None:
        if not isinstance(identifier, str) or not identifier.strip():
            return
        text = identifier.strip() if case_sensitive else _fold(identifier.strip())
        if (text, case_sensitive) in seen:
            return
        seen.add((text, case_sensitive))
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(text)}(?![A-Za-z0-9])")
        entries.append((identifier.strip(), kind, pattern, not case_sensitive))

    for entry in roster:
        add(entry.get("driver"), "driver code", True)
        full_name = entry.get("full_name")
        add(full_name, "driver full name", False)
        if isinstance(full_name, str):
            for part in full_name.split():
                if len(part) >= 4:
                    add(part, "driver name part", False)
        team = entry.get("team")
        add(team, "team name", isinstance(team, str) and team.isupper())
    return entries


def _find_typed_identifier(text: str, lexicon: list[tuple[str, str, "re.Pattern[str]", bool]]) -> Optional[tuple[str, str]]:
    folded = _fold(text)
    for identifier, kind, pattern, fold in lexicon:
        if pattern.search(folded if fold else text):
            return identifier, kind
    return None


_PATH_STEP = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


def _parent_path(path: str) -> str:
    if path.endswith("]"):
        return path[: path.rindex("[")]
    return path.rsplit(".", 1)[0] if "." in path else ""


def _navigate(payload: Any, path: str) -> tuple[bool, Any]:
    current = payload
    for match in _PATH_STEP.finditer(path):
        key, index = match.group(1), match.group(2)
        if key is not None:
            if not isinstance(current, dict) or key not in current:
                return False, None
            current = current[key]
        else:
            if not isinstance(current, list) or int(index) >= len(current):
                return False, None
            current = current[int(index)]
    return True, current


def _identifier_strings(roster: list[dict[str, Any]]) -> set[str]:
    """Exact strings that name a driver or team in this session - the
    values a name/role gap can hide behind."""
    found: set[str] = set()
    for entry in roster:
        for key in ("driver", "full_name", "team"):
            if isinstance(entry.get(key), str):
                found.add(entry[key])
    return found


def _scalar_fields(record: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in record.items() if v is None or isinstance(v, (str, int, float, bool))}


def _bind_identifier_siblings(
    resolved_supporting: dict[str, dict[str, Any]],
    matched_entries: list[ToolCallLogEntry],
    identifier_strings: set[str],
) -> Optional[str]:
    """Sibling binding, added after review found that "{LEC_winner} won the
    2024 Monaco Grand Prix from pole position" validated while proving only
    that Charles Leclerc exists in the roster - any other driver's name would
    have validated identically (a wrong-winner claim with a clean audit
    trail).

    Every string identifier (a driver code, full name or team) bound in
    supporting_values must be accompanied by at least one OTHER, non-
    identifier literal bound from the SAME record: the two explicit paths
    must share a parent object in the same cited call's result ("Charles
    Leclerc" from data.drivers[k].full_name forces a second binding from
    data.drivers[k].<something>, e.g. finish_position, grid_position or
    status). Paths are explicit (see _resolve_literal_value), so this is a
    plain parent comparison - no searching, no "first place a value occurs".

    This does NOT prove the sentence uses that fact correctly (verb-level
    checking is a judgment about meaning, assigned to the Phase 3 critic).
    It puts the role-bearing fact INSIDE the finding, from the same row as
    the name, so a wrong-winner claim must carry the wrong driver's real
    finishing position where a reader, the frontend and the critic can all
    see the contradiction. The sibling need not appear in the sentence.

    Derived `list` values are not subject to this: the role is carried by
    the list they are plucked from (e.g. path ["retirements"]).

    On success the identifier's record gains "sibling" (label, value, path)
    and "source_record" (the scalar fields of the whole row it came from) -
    the citation a frontend can show when a name is clicked.
    """
    def is_identifier(rec: dict[str, Any]) -> bool:
        return isinstance(rec["value"], str) and rec["value"] in identifier_strings

    for label, rec in resolved_supporting.items():
        if not is_identifier(rec):
            continue
        parent = _parent_path(rec["path"])
        call = {"tool": rec["tool"], "arguments": rec["arguments"]}
        source = _find_matching_call(call, matched_entries)
        found, record = _navigate(source.result, parent) if source is not None else (False, None)
        sibling_label = next(
            (
                other_label
                for other_label, other in resolved_supporting.items()
                if other_label != label
                and not is_identifier(other)
                and other["tool"] == rec["tool"]
                and other["arguments"] == rec["arguments"]
                and _parent_path(other["path"]) == parent
            ),
            None,
        )
        if not (found and isinstance(record, dict)) or sibling_label is None:
            return (
                f"supporting_values entry {label!r}={rec['value']!r} is a driver/team identifier bound "
                "without a sibling value from the same record - also bind, with its own path, a "
                "non-identifier value from the same row of the cited result (e.g. that driver's "
                "finish_position, grid_position or status), so the role behind the name is inside "
                "the finding"
            )
        sibling = resolved_supporting[sibling_label]
        rec["sibling"] = {"label": sibling_label, "value": sibling["value"], "path": sibling["path"]}
        rec["source_record"] = _scalar_fields(record)
    return None


def _iter_records(payload: Any) -> Iterator[dict[str, Any]]:
    if isinstance(payload, dict):
        yield payload
        for sub in payload.values():
            yield from _iter_records(sub)
    elif isinstance(payload, list):
        for item in payload:
            yield from _iter_records(item)


def _check_minmax_beside_names(
    resolved_supporting: dict[str, dict[str, Any]],
    resolved_derived: dict[str, dict[str, Any]],
    matched_entries: list[ToolCallLogEntry],
    roster: list[dict[str, Any]],
) -> Optional[str]:
    """If a finding binds a driver identifier AND a min/max derived value,
    that derived value must also appear as a field of that driver's OWN row
    in a cited result. Added after review found "RUS_pos_change = -18" was
    the minimum of positions_gained over ALL drivers, labelled as Russell's
    - true only because Russell happened to hold the session minimum; the
    same construction attached to any other named driver would have
    validated identically. Now it has to come from Russell's row (his
    position_changes entry, where positions_gained is -18), or it is
    rejected.

    Deterministic and checkable: no filters, no query language. A "driver's
    own row" is any dict in a cited result whose `driver` field is that
    driver's code (roster maps a full name to its code); some scalar field of
    it must equal the derived value. With several drivers bound, the value
    must appear in at least one of their rows - a documented limit: which of
    them the sentence attributes it to is not something structure can see.
    count and list are not subject to this (a count is not a per-driver
    fact); only min/max, which pick one extreme member.
    """
    code_by_string: dict[str, str] = {}
    for entry in roster:
        if isinstance(entry.get("driver"), str):
            code_by_string[entry["driver"]] = entry["driver"]
            if isinstance(entry.get("full_name"), str):
                code_by_string[entry["full_name"]] = entry["driver"]
    bound_codes = sorted(
        {
            code_by_string[rec["value"]]
            for rec in resolved_supporting.values()
            if isinstance(rec["value"], str) and rec["value"] in code_by_string
        }
    )
    if not bound_codes:
        return None
    for label, rec in resolved_derived.items():
        if rec["derived_op"] not in ("min", "max"):
            continue
        corroboration = None
        for entry in matched_entries:
            for row in _iter_records(entry.result):
                if row.get("driver") not in bound_codes:
                    continue
                for key, field_value in _scalar_fields(row).items():
                    if field_value is not None and not isinstance(field_value, bool) and _values_equal(rec["value"], field_value):
                        corroboration = {"driver": row["driver"], "field": key}
                        break
                if corroboration:
                    break
            if corroboration:
                break
        if corroboration is None:
            return (
                f"derived_values entry {label!r} ({rec['derived_op']}={rec['value']!r}) is bound "
                f"beside driver identifier(s) {bound_codes} but that value is not a field of any "
                "of their own rows in the cited results - a min/max attached to a named driver "
                "must appear in that driver's own row (e.g. bind their own positions_gained "
                "entry); otherwise it is the session's extreme, not necessarily theirs"
            )
        rec["corroborated_by_own_row"] = corroboration
    return None


def _bind_template(
    source: str,
    template: Any,
    values: dict[str, Any],
    lexicon: list[tuple[str, str, "re.Pattern[str]", bool]],
) -> tuple[Optional[str], Optional[str]]:
    """Render one claim_template/caveat template against this finding's own
    validated labels. Returns (rendered_sentence, failure_reason).

    This replaces the earlier value-matching check ("does this number exist
    somewhere in this finding?"), which let "lap 1" pass because an
    unrelated LEC_grid_position happened to be 1. A number can now only
    reach the output by being a slot, and a slot can only name one specific
    validated label - no matching heuristic, no ambiguity about which value
    backs which number.

    Three rejections, each naming what failed:
      - the template is not a string, or has a brace that is not a valid slot;
      - a slot names a label this finding does not define (unbound slot);
      - a digit or number-word (one..twenty) is typed directly into the
        template text - the backstop for any number the model writes
        instead of binding. There are NO exemptions: not the year, not the
        round number, not lap numbers - the session's year and round number
        are supplied to every template as the system slots {year} and
        {round_number} (see _SYSTEM_SLOT_LABELS), so nothing needs typing.
    """
    if not isinstance(template, str) or not template.strip():
        return None, f"{source} must be a non-empty template string, got {template!r}"

    without_slots = _SLOT_PATTERN.sub("", template)
    if "{" in without_slots or "}" in without_slots:
        return None, (
            f"{source} {template!r} contains a brace that is not a valid slot - slots are "
            "{label} or {label:.Nf} only"
        )

    for value, decimals in _extract_numbers_with_precision(without_slots):
        return None, (
            f"number {value!r} typed directly into {source} {template!r} is not bound to a "
            "slot - put it in supporting_values/derived_values and write it as {label}"
        )

    # The same rule as numbers, applied to the other kind of fact a claim can
    # assert: an identifier of this session (driver code, name, team) typed
    # into the text instead of bound to a validated slot is the model
    # naming things from its own head.
    typed_identifier = _find_typed_identifier(without_slots, lexicon)
    if typed_identifier is not None:
        identifier, kind = typed_identifier
        return None, (
            f"{kind} {identifier!r} typed directly into {source} {template!r} is not bound to a "
            "slot - bind it via a supporting_values string copied from a result, or a list "
            "derived value, and write it as {label}"
        )

    unbound: list[str] = []

    def _substitute(match: "re.Match[str]") -> str:
        label, decimals = match.group(1), match.group(2)
        if label not in values:
            unbound.append(label)
            return ""
        rendered, reason = _render_slot_value(label, _magnitude_after_loss_word(template[:match.start()], values[label]), decimals)
        if reason is not None:
            unbound.append(reason)
            return ""
        return rendered  # type: ignore[return-value]

    rendered_text = _SLOT_PATTERN.sub(_substitute, template)
    if unbound:
        first = unbound[0]
        if first.startswith("slot "):
            return None, f"{source} {template!r}: {first}"
        return None, (
            f"{source} {template!r} has an unbound slot {{{first}}} - it is not the label of "
            "any supporting_values/derived_values entry of this finding"
        )
    return rendered_text, None


def _validate_and_filter_findings(
    raw_findings: list[dict[str, Any]],
    call_log: list[ToolCallLogEntry],
    year: int,
    round_number: int,
    roster: list[dict[str, Any]],
) -> tuple[list[Finding], list[RejectedFinding]]:
    """The structural (code-level) enforcement this milestone exists to
    build: a finding survives only if every tool call it cites really
    happened, every value it cites either literally appears in a cited
    call's result at the exact path the model named (see _resolve_literal_value) or is a
    count/min/max the validator independently recomputes and confirms
    matches the model's claim (see _compute_derived_value), AND the claim
    and every caveat are templates whose slots bind to those validated
    labels, with no number typed directly into the text (see
    _bind_template - the prose was once the one place a number could
    appear unchecked, then checked only by value-matching, which could
    not tell WHICH fact a number was). The rendered sentences, not the
    submitted templates, are what an accepted Finding carries as
    claim/caveats. This is the only gate - it runs regardless of how the
    system prompt is worded, and a prompt change can never bypass it.
    """
    accepted: list[Finding] = []
    rejected: list[RejectedFinding] = []
    lexicon = _build_identifier_lexicon(roster)
    identifier_strings = _identifier_strings(roster)

    for raw in raw_findings:
        claim_template = raw.get("claim_template")
        claim = claim_template if isinstance(claim_template, str) else str(raw.get("claim", ""))
        cited_calls = raw.get("tool_calls", [])
        supporting_values = raw.get("supporting_values", {})
        derived_values = raw.get("derived_values", [])
        caveat_templates = raw.get("caveats", [])

        if not isinstance(claim_template, str):
            rejected.append(
                RejectedFinding(
                    claim=claim,
                    reason=(
                        "claim_template is missing - the schema requires claim_template (a "
                        "sentence with {slot} placeholders); a plain claim field is not accepted"
                    ),
                )
            )
            continue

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

        if failure_reason is None:
            failure_reason = _bind_identifier_siblings(resolved_supporting, matched_entries, identifier_strings)
        if failure_reason is None:
            failure_reason = _check_minmax_beside_names(resolved_supporting, resolved_derived, matched_entries, roster)

        rendered_claim: str = ""
        rendered_caveats: list[str] = []
        if failure_reason is None:
            reserved = (set(resolved_supporting) | set(resolved_derived)) & set(_SYSTEM_SLOT_LABELS)
            if reserved:
                failure_reason = (
                    f"label(s) {sorted(reserved)} are reserved system slots supplied by the "
                    "harness - use {year} / {round_number} in the template and do not define "
                    "them in supporting_values or derived_values"
                )
        if failure_reason is None:
            clashing = set(resolved_supporting) & set(resolved_derived)
            if clashing:
                failure_reason = (
                    f"label(s) {sorted(clashing)} are defined in both supporting_values and "
                    "derived_values - a slot must name exactly one value"
                )
        if failure_reason is None:
            slot_values = {label: rec["value"] for label, rec in resolved_supporting.items()}
            slot_values.update(
                {
                    label: (_JoinedList(rec["value"]) if rec["derived_op"] == "list" else rec["value"])
                    for label, rec in resolved_derived.items()
                }
            )
            slot_values.update({"year": year, "round_number": round_number})
            rendered, failure_reason = _bind_template("claim_template", claim_template, slot_values, lexicon)
            if failure_reason is None:
                rendered_claim = rendered
                if not isinstance(caveat_templates, list):
                    failure_reason = f"caveats must be a list of templates, got {caveat_templates!r}"
                else:
                    for index, caveat_template in enumerate(caveat_templates):
                        rendered, failure_reason = _bind_template(
                            f"caveats[{index}]", caveat_template, slot_values, lexicon
                        )
                        if failure_reason is not None:
                            break
                        rendered_caveats.append(rendered)

        if failure_reason is not None:
            rejected.append(RejectedFinding(claim=claim, reason=failure_reason))
            continue

        accepted.append(
            Finding(
                claim=rendered_claim,
                supporting_values=resolved_supporting,
                derived_values=resolved_derived,
                tool_calls=cited_calls,
                caveats=rendered_caveats,
                claim_template=claim_template,
                caveat_templates=list(caveat_templates),
            )
        )

    return accepted, rejected


def _with_measurement_notes(finding: "Finding") -> "Finding":
    """Attach, AFTER validation, the fixed definition owed to any tool whose
    value the finding binds (see measurement_notes.py): code-rendered, never
    model prose, so a misreadable number cannot reach a reader without it."""
    tools = {r["tool"] for r in (*finding.supporting_values.values(), *finding.derived_values.values())}
    notes = [n for n in measurement_notes(tools) if n not in finding.caveats]
    if not notes:
        return finding
    from dataclasses import replace

    return replace(finding, caveats=[*finding.caveats, *notes], caveat_templates=[*finding.caveat_templates, *notes])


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


def _execute_and_log_tool_call(
    block: Any,
    call_log: list[ToolCallLogEntry],
    round_index: int = 0,
    sizes: Optional[list[tuple[int, str, int]]] = None,
) -> dict[str, Any]:
    """Dispatch one regular (non-submit_findings) tool_use block, append
    it to `call_log` (mutated in place), and build its tool_result. Shared
    between the normal per-round tool handling and the repair-turn branch
    below, which both need to do this identically for any tool_use block
    that isn't submit_findings itself."""
    content, is_error = call_tool(block.name, block.input)
    call_log.append(ToolCallLogEntry(tool_name=block.name, arguments=dict(block.input), result=content))
    serialized = json.dumps(content)
    if sizes is not None:
        sizes.append((round_index, block.name, len(serialized.encode("utf-8"))))
    return {"type": "tool_result", "tool_use_id": block.id, "content": serialized, "is_error": is_error}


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
    tool_result_bytes: list[tuple[int, str, int]] = []
    final_stop_reason: Optional[str] = None
    rounds_used = 0

    # The one-repair-turn mechanism (Milestone 2 review): a rejected first
    # attempt is not a dead end - the model is told why and given exactly
    # one chance to fix it (more tool calls and/or a resubmission). Both
    # the first attempt and the final outcome are preserved; see
    # InvestigationRun's repair_offered/first_pass_* fields.
    first_pass_findings: Optional[list[Finding]] = None
    first_pass_rejected: list[RejectedFinding] = []
    first_pass_raw_input: dict[str, Any] = {"findings": []}
    repair_offered = False

    final_findings: list[Finding] = []
    final_rejected: list[RejectedFinding] = []
    final_raw_input: dict[str, Any] = {"findings": []}
    resolved = False
    unfinished_reason: Optional[str] = None  # why the loop ended without a completed submission

    for round_index in range(1, MAX_TOOL_ROUNDS + 1):
        rounds_used = round_index
        response = client.messages.create(
            model=model,
            max_tokens=MAX_OUTPUT_TOKENS,
            system=_SYSTEM_PROMPT,
            tools=tools,
            messages=messages,
        )
        total_input_tokens += response.usage.input_tokens
        total_output_tokens += response.usage.output_tokens
        tokens_per_round.append((response.usage.input_tokens, response.usage.output_tokens))
        final_stop_reason = response.stop_reason

        if response.stop_reason != "tool_use":
            # max_tokens (a submission cut off mid-JSON), end_turn, refusal,
            # pause_turn, model_context_window_exceeded...: the model did not
            # finish by submitting. That is an ERROR, never an empty result -
            # see IncompleteRunError. (With a first submission already in hand
            # the fallback below keeps it and records why the repair failed.)
            unfinished_reason = f"stop_reason:{response.stop_reason}"
            break

        messages.append({"role": "assistant", "content": response.content})
        tool_use_blocks = [b for b in response.content if b.type == "tool_use"]
        submit_block = next((b for b in tool_use_blocks if b.name == "submit_findings"), None)

        if submit_block is None:
            tool_results = [
                _execute_and_log_tool_call(block, call_log, round_index, tool_result_bytes)
                for block in tool_use_blocks
            ]
            messages.append({"role": "user", "content": tool_results})
            continue

        this_input = submit_block.input
        raw_findings = this_input.get("findings", [])
        findings, rejected = _validate_and_filter_findings(
            raw_findings[:MAX_FINDINGS], call_log, year, round_number, source_result["drivers"]
        )
        findings = [_with_measurement_notes(f) for f in findings]
        rejected = rejected + [
            RejectedFinding(
                claim=str(extra.get("claim_template", extra.get("claim", "")))[:200],
                reason=f"more than {MAX_FINDINGS} findings were submitted and this one is over the limit - "
                f"submit only the {MAX_FINDINGS} that matter most",
            )
            for extra in raw_findings[MAX_FINDINGS:]
            if isinstance(extra, dict)
        ]
        if first_pass_findings is None:
            first_pass_findings, first_pass_rejected, first_pass_raw_input = findings, rejected, this_input

        give_repair = bool(rejected) and not repair_offered
        if give_repair:
            repair_offered = True

        tool_results = []
        for block in tool_use_blocks:
            if block is submit_block:
                if give_repair:
                    reasons = "\n".join(f"- {r.claim!r}: {r.reason}" for r in rejected)
                    repair_message = (
                        "Some findings were rejected by the traceability/claim-number "
                        f"check:\n{reasons}\n\nYou may make additional tool calls and/or "
                        "resubmit findings ONCE more to fix them. This is your only "
                        "opportunity - whatever you submit next (or don't) is final."
                    )
                    tool_results.append(
                        {"type": "tool_result", "tool_use_id": block.id, "content": repair_message, "is_error": True}
                    )
                else:
                    tool_results.append(
                        {"type": "tool_result", "tool_use_id": block.id, "content": "Findings recorded.", "is_error": False}
                    )
                continue
            tool_results.append(_execute_and_log_tool_call(block, call_log, round_index, tool_result_bytes))
        messages.append({"role": "user", "content": tool_results})

        if not give_repair:
            final_findings, final_rejected, final_raw_input = findings, rejected, this_input
            resolved = True
            break
    else:
        unfinished_reason = "max_rounds_exhausted"

    if not resolved and first_pass_findings is not None:
        # Repair was offered but never resolved cleanly (the model didn't
        # resubmit, ran out of rounds, or stopped without calling
        # submit_findings again) - fall back to what the first attempt
        # actually produced rather than an empty result.
        final_findings, final_rejected, final_raw_input = first_pass_findings, first_pass_rejected, first_pass_raw_input

    cost = _compute_cost(model, total_input_tokens, total_output_tokens, pricing_override=cost_per_mtok)

    # No submission at all -> incomplete (an error). A first submission with a
    # repair that never landed is a result, with the reason recorded.
    incomplete = (unfinished_reason or "no_submission") if (not resolved and first_pass_findings is None) else None
    repair_incomplete = unfinished_reason if (not resolved and first_pass_findings is not None) else None

    run = InvestigationRun(
        findings=final_findings,
        rejected_findings=final_rejected,
        call_log=call_log,
        model=model,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        cost_usd=cost,
        final_stop_reason=final_stop_reason,
        rounds_used=rounds_used,
        event_name=event_name,
        source_methodology_version=index.methodology_version,
        raw_submit_findings_input=final_raw_input,
        repair_offered=repair_offered,
        first_pass_findings=first_pass_findings or [],
        first_pass_rejected_findings=first_pass_rejected,
        first_pass_raw_submit_findings_input=first_pass_raw_input,
        tool_result_bytes=tool_result_bytes,
        tokens_per_round=tokens_per_round,
        incomplete_reason=incomplete,
        repair_incomplete_reason=repair_incomplete,
    )
    if incomplete is not None:
        raise IncompleteRunError(incomplete, run)
    return run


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
        "repair_offered": run.repair_offered,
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
            "tool_result_bytes": [{"round": r, "tool": t, "bytes": n} for r, t, n in run.tool_result_bytes],
        },
        # "final" is always what findings/rejected_findings already were -
        # duplicated under an explicit label here so a reader doesn't have
        # to guess which pass this file's top-level shape represents.
        # "first_pass" records what the very first submit_findings attempt
        # produced, before any repair - identical to "final" whenever no
        # repair was offered (run.repair_offered is False).
        "first_pass": {
            "raw_submit_findings_input": run.first_pass_raw_submit_findings_input,
            "findings": [asdict(f) for f in run.first_pass_findings],
            "rejected_findings": [asdict(r) for r in run.first_pass_rejected_findings],
        },
        "final": {
            "raw_submit_findings_input": run.raw_submit_findings_input,
            "findings": [asdict(f) for f in run.findings],
            "rejected_findings": [asdict(r) for r in run.rejected_findings],
        },
        "findings": [asdict(f) for f in run.findings],
        "rejected_findings": [asdict(r) for r in run.rejected_findings],
    }

    filename = f"{year}_{round_number:02d}_{slugify(run.event_name)}_{session_type}.json"
    path = output_dir / filename
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return path
