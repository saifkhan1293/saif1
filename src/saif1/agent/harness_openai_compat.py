"""TEMPORARY TEST HARNESS - not a supported second provider.

This module exists for exactly one reason: no Anthropic API key is
available yet, and the Milestone 2 go/no-go (does the agent loop and the
traceability validator actually work against a real model's real output)
needs to run against *something* live. It plugs a Google Gemini client -
via Gemini's OpenAI-compatible endpoint - in at the same `client=` injection
point saif1.agent.investigator's tests already use for their scripted fake
client. investigate_session(), _validate_and_filter_findings(), the
derived-value ops, and path recording are completely unaware this module
exists and are NOT modified by it - running them against a second model's
output is the point, and it tests that they really are provider-agnostic.

DELETE THIS MODULE (and its pyproject.toml `harness` extra, and
scripts/run_ground_truth_suite_harness.py) once a real Anthropic key
exists. Anthropic remains the only production target - see
docs/agent_tools.md and the Milestone 2 brief.

Verified before writing, not from memory:
  - Base URL: https://generativelanguage.googleapis.com/v1beta/openai/
    (Google's own OpenAI-compatibility docs, ai.google.dev/gemini-api/docs/openai).
  - Response shapes (ChatCompletion/Choice/ChatCompletionMessage/Function/
    CompletionUsage field names) introspected directly from the installed
    `openai==3.15.0` package's own Pydantic models, the same discipline
    used for `anthropic` in investigator.py.
  - Free-tier rate limits are NOT published as a fixed numeric table
    anymore - ai.google.dev/gemini-api/docs/rate-limits itself says limits
    "depend on a variety of factors" and directs users to a per-account AI
    Studio dashboard. The one concrete number found (via Google's own
    developer forum, not a blog aggregator) is that the newest flagship
    model's free tier was reported at 20 requests/day - too tight for a
    multi-round tool-calling loop across 5 investigations, since a single
    investigation can itself be several requests. This is why pacing and
    backoff below are conservative and empirical (react to real 429s)
    rather than built around one hard-coded number nobody can currently
    verify from official docs.

Gemini 3's "thinking" models (e.g. gemini-3.6-flash) require every
function-call part to carry a thought_signature, replayed unchanged on
the next turn, or the request is rejected with 400 INVALID_ARGUMENT. This
is undocumented on the OpenAI-compatibility page itself - found by making
one real diagnostic call and reading the raw response, then confirmed
against public reports of the same issue (e.g. github.com/mlflow/mlflow
issue #25745). The wire shape is tool_calls[].extra_content.google.
thought_signature, a Gemini vendor extension outside the OpenAI schema -
handled in _openai_response_to_shim (capture) and
_anthropic_messages_to_openai (replay). Thinking cannot be disabled for
Gemini 3 models, so this isn't optional - it must round-trip correctly.

Schema conversion needed: only the envelope. The Milestone 1 registry's
input_schema dicts (see agent/adapter.py's build_anthropic_tools) use
nothing beyond plain JSON Schema type/description/required - no $ref, no
oneOf/anyOf, no format strings - so no field-level conversion was needed,
only re-wrapping {"name","description","input_schema"} into OpenAI's
{"type":"function","function":{"name","description","parameters"}} shape.
saif1.agent.adapter.py is only ever CALLED here (for its already-built
Anthropic-shaped tool list), never modified.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Optional
from urllib.parse import urlparse

from saif1.exceptions import SAIF1Error

try:
    import openai
    _OPENAI_IMPORT_ERROR: Optional[BaseException] = None
except ImportError as exc:  # pragma: no cover - exercised via a blocked-import test
    openai = None  # type: ignore[assignment]
    _OPENAI_IMPORT_ERROR = exc


class HarnessDependencyError(SAIF1Error):
    """Raised when this TEMPORARY harness is used without its own optional
    extra (`pip install -e .[harness]`) installed - never a bare ImportError."""


class HarnessCredentialError(SAIF1Error):
    """Raised when SAIF1_TEST_LLM_API_KEY / _BASE_URL / _MODEL are not all
    set. Never falls back to ANTHROPIC_API_KEY or any other source, and no
    exception message here ever contains the key's value."""


class ProviderRetriesExhaustedError(SAIF1Error):
    """Raised when the provider is still failing after every retry, for a
    genuinely transient reason - rate limiting (429) or a server-side
    outage (5xx, e.g. the real "This model is currently experiencing high
    demand" 503 seen on a live run). This is a real, temporary provider
    condition, not a bug - the caller (the ground-truth harness script)
    must treat the in-progress case as INCOMPLETE, never as the model's
    answer, and never count it toward the non-determinism check.

    Deliberately NOT raised for a 4xx that retrying can't fix (bad model
    name, malformed request, auth) - those propagate immediately as
    whatever `openai` exception they are, so a real misconfiguration is
    never disguised as "the provider was temporarily busy" or silently
    retried five times for nothing.
    """


def _require_openai() -> None:
    if openai is None:
        raise HarnessDependencyError(
            "The `openai` package is not installed. This is the TEMPORARY "
            "Gemini test harness's own optional extra, separate from the "
            "real agent's - install it with: pip install -e .[harness]"
        ) from _OPENAI_IMPORT_ERROR


def _extract_host(base_url: str) -> str:
    """Hostname only, for provenance - never the full URL (which can carry
    query params) and never the key."""
    return urlparse(base_url).netloc


@dataclass(frozen=True)
class HarnessConfig:
    api_key: str
    base_url: str
    model: str

    @property
    def provider_host(self) -> str:
        return _extract_host(self.base_url)


def load_config_from_env() -> HarnessConfig:
    """Configuration comes ONLY from these three environment variables -
    never a CLI argument, never a fallback to any other source. Fails
    immediately, naming exactly which variable(s) are missing, rather than
    proceeding with a partial or guessed configuration."""
    values = {
        "SAIF1_TEST_LLM_API_KEY": os.environ.get("SAIF1_TEST_LLM_API_KEY"),
        "SAIF1_TEST_LLM_BASE_URL": os.environ.get("SAIF1_TEST_LLM_BASE_URL"),
        "SAIF1_TEST_LLM_MODEL": os.environ.get("SAIF1_TEST_LLM_MODEL"),
    }
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise HarnessCredentialError(
            "Missing required environment variable(s): " + ", ".join(missing) + ". "
            "This harness reads SAIF1_TEST_LLM_API_KEY, SAIF1_TEST_LLM_BASE_URL, "
            "and SAIF1_TEST_LLM_MODEL only. Set all three and retry."
        )
    return HarnessConfig(
        api_key=values["SAIF1_TEST_LLM_API_KEY"],
        base_url=values["SAIF1_TEST_LLM_BASE_URL"],
        model=values["SAIF1_TEST_LLM_MODEL"],
    )


# Conservative defaults, not derived from a published number (see module
# docstring - Google no longer publishes one). React to real 429s via
# backoff regardless of what this pacing assumes.
_MIN_SECONDS_BETWEEN_REQUESTS = 4.0
_MAX_RETRIES = 5
_BACKOFF_BASE_SECONDS = 5.0
_BACKOFF_CAP_SECONDS = 60.0

_FINISH_REASON_MAP = {
    "tool_calls": "tool_use",
    "stop": "end_turn",
    "length": "max_tokens",
    # Anything else (content_filter, etc.) falls back to "end_turn" via
    # dict.get below - investigate_session treats any non-"tool_use" stop
    # as a graceful empty outcome, the safe default for an unmapped reason.
}


def _anthropic_tools_to_openai(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Re-wrap the Anthropic-shaped tool list investigate_session already
    built (via adapter.build_anthropic_tools() plus its own submit_findings
    tool) into OpenAI's function-tool envelope. No field-level schema
    conversion - see module docstring."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        }
        for tool in tools
    ]


def _anthropic_messages_to_openai(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate investigate_session's growing Anthropic-shaped message
    history into OpenAI's flat message list, called fresh on every round
    (the history is small; re-translating it each time is simpler and
    cheaper than maintaining two parallel histories).

    Only two shapes ever appear in `messages` here, because only two
    things ever produce them: investigate_session's own initial plain-text
    user turn, and the two turn types this module itself round-trips
    through _create/_openai_response_to_shim below (an assistant turn
    whose content is exactly what THIS module returned in a previous
    round, and a user turn holding plain tool_result dicts that
    investigate_session builds directly, unaware of which provider is
    behind the client).
    """
    openai_messages: list[dict[str, Any]] = [{"role": "system", "content": system}]

    for entry in messages:
        role = entry["role"]
        content = entry["content"]

        if isinstance(content, str):
            openai_messages.append({"role": role, "content": content})
            continue

        if role == "assistant":
            text_parts = [block.text for block in content if block.type == "text" and block.text]
            tool_calls = []
            for block in content:
                if block.type != "tool_use":
                    continue
                call: dict[str, Any] = {
                    "id": block.id,
                    "type": "function",
                    "function": {"name": block.name, "arguments": json.dumps(block.input)},
                }
                # Gemini 3's "thinking" models require each functionCall to
                # carry its thought_signature back on the next turn or the
                # request is rejected with 400 INVALID_ARGUMENT ("Function
                # call is missing a thought_signature") - confirmed against
                # a real response, not assumed. The signature lives at
                # tool_calls[].extra_content.google.thought_signature on
                # the wire; captured in _openai_response_to_shim below and
                # replayed here only if this particular call actually had
                # one (not every call necessarily carries one).
                thought_signature = getattr(block, "thought_signature", None)
                if thought_signature:
                    call["extra_content"] = {"google": {"thought_signature": thought_signature}}
                tool_calls.append(call)
            openai_message: dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts) or None}
            if tool_calls:
                openai_message["tool_calls"] = tool_calls
            openai_messages.append(openai_message)
            continue

        # role == "user" holding tool_result dicts: OpenAI wants one
        # message per result, not a list under one user turn.
        for block in content:
            openai_messages.append(
                {"role": "tool", "tool_call_id": block["tool_use_id"], "content": block["content"]}
            )

    return openai_messages


def _openai_response_to_shim(response: Any) -> SimpleNamespace:
    """Convert one OpenAI-shaped ChatCompletion into the same minimal
    shape saif1.agent.investigator's tests already drive it with
    (.stop_reason, .content list of .type/.name/.input/.id/.text blocks,
    .usage.input_tokens/.output_tokens) - so investigate_session's own
    loop code needs no knowledge that a different provider answered."""
    choice = response.choices[0]
    message = choice.message

    content_blocks: list[SimpleNamespace] = []
    if message.content:
        content_blocks.append(SimpleNamespace(type="text", text=message.content))

    for tool_call in message.tool_calls or []:
        try:
            parsed_input = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError:
            # The model produced invalid JSON for its own tool arguments -
            # a real, if rarer on a stronger model, failure mode of a
            # smaller free-tier model. Passed through as-is rather than
            # silently dropped: adapter.call_tool will attempt the real
            # call with this malformed input, fail with TypeError/ValueError
            # (unexpected/invalid arguments), and report a normal tool
            # error back to the model - the same recoverable-error path
            # already used for any other malformed model-generated call,
            # not a new special case.
            parsed_input = {"__unparseable_arguments__": tool_call.function.arguments}

        # See the matching comment in _anthropic_messages_to_openai - this
        # is Gemini's vendor extension, not part of the OpenAI schema, so
        # it's captured defensively (absent on any non-Gemini-3 model, and
        # not guaranteed on every individual call even on one that does).
        thought_signature = None
        extra_content = getattr(tool_call, "extra_content", None)
        if extra_content:
            thought_signature = extra_content.get("google", {}).get("thought_signature")

        content_blocks.append(
            SimpleNamespace(
                type="tool_use",
                id=tool_call.id,
                name=tool_call.function.name,
                input=parsed_input,
                thought_signature=thought_signature,
            )
        )

    usage = response.usage
    return SimpleNamespace(
        stop_reason=_FINISH_REASON_MAP.get(choice.finish_reason, "end_turn"),
        content=content_blocks,
        usage=SimpleNamespace(
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        ),
    )


def _parse_retry_after_seconds(exc: BaseException) -> Optional[float]:
    """Only openai.APIStatusError subclasses (RateLimitError,
    InternalServerError) carry a `.response` to read Retry-After from;
    APIConnectionError/APITimeoutError never received one at all, so
    getattr's default safely falls through to the exponential backoff in
    the caller for those."""
    response = getattr(exc, "response", None)
    header = response.headers.get("retry-after") if response is not None else None
    if header is None:
        return None
    try:
        return float(header)
    except ValueError:
        return None


class _MessagesNamespace:
    """Mimics anthropic.Anthropic's `client.messages` attribute access
    (investigate_session calls `client.messages.create(...)`) so this
    class can be dropped in at exactly the same `client=` parameter the
    tests' `_FakeClient` already uses."""

    def __init__(self, outer: "OpenAICompatClient") -> None:
        self._outer = outer

    def create(self, **kwargs: Any) -> SimpleNamespace:
        return self._outer._create(**kwargs)


class OpenAICompatClient:
    """A client for investigate_session's `client=` parameter that talks
    to an OpenAI-compatible endpoint (Gemini, by default) instead of the
    real Anthropic API. Handles request/response translation, rate-limit
    backoff, and defensive pacing internally - investigate_session and
    everything it calls remain completely unaware."""

    def __init__(self, config: HarnessConfig) -> None:
        _require_openai()
        self._client = openai.OpenAI(api_key=config.api_key, base_url=config.base_url)
        self._last_call_monotonic: Optional[float] = None
        self.messages = _MessagesNamespace(self)

    def _pace(self) -> None:
        if self._last_call_monotonic is not None:
            remaining = _MIN_SECONDS_BETWEEN_REQUESTS - (time.monotonic() - self._last_call_monotonic)
            if remaining > 0:
                time.sleep(remaining)
        self._last_call_monotonic = time.monotonic()

    def _create(
        self, *, model: str, max_tokens: int, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]
    ) -> SimpleNamespace:
        openai_messages = _anthropic_messages_to_openai(system, messages)
        openai_tools = _anthropic_tools_to_openai(tools)

        for attempt in range(_MAX_RETRIES + 1):
            self._pace()
            try:
                response = self._client.chat.completions.create(
                    model=model, max_tokens=max_tokens, messages=openai_messages, tools=openai_tools,
                )
                return _openai_response_to_shim(response)
            except (openai.RateLimitError, openai.InternalServerError, openai.APIConnectionError) as exc:
                # All three are genuinely transient - 429 rate limit, 5xx
                # server-side outage (the real "high demand" 503 seen on a
                # live run), and a raw connection failure/timeout before any
                # HTTP status was even received (APIConnectionError - also
                # the real "Server disconnected without sending a response"
                # seen on a live run; APITimeoutError is a subclass of it,
                # so it's covered too). Any other openai exception
                # (400/401/404/etc - a real request/config problem, not a
                # transient one) propagates immediately uncaught - see
                # ProviderRetriesExhaustedError's docstring.
                if attempt == _MAX_RETRIES:
                    raise ProviderRetriesExhaustedError(
                        f"Provider still failing after {_MAX_RETRIES} retries "
                        f"({type(exc).__name__}: {exc}). This is a real, temporary "
                        "provider condition, not the model's answer - the caller must "
                        "mark this run incomplete."
                    ) from exc
                delay = _parse_retry_after_seconds(exc)
                if delay is None:
                    delay = min(_BACKOFF_BASE_SECONDS * (2**attempt), _BACKOFF_CAP_SECONDS)
                time.sleep(delay)

        raise AssertionError("unreachable")  # loop always returns or raises above
