"""Tests for saif1.agent.harness_openai_compat - the TEMPORARY Gemini test
harness (see that module's docstring for why it exists and when to delete
it).

Fully offline: `openai.OpenAI` is constructed for real (harmless - no
network call at construction, confirmed directly) but its `.chat.completions
.create` is always replaced with a fake before any test would otherwise
make a request. Errors are raised with a duck-typed fake httpx response
(only `.headers.get(...)` is ever read from it), never a real HTTP round
trip.

The most important test here (test_investigate_session_runs_unmodified_
against_harness_client) drives the REAL, unmodified saif1.agent.investigator
.investigate_session() through this harness's client shim end to end -
proving the finding schema, the traceability validator, and the derived-
value ops genuinely don't know or care which provider answered, per the
review's explicit requirement.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import openai
import pytest

from saif1.agent import tools as agent_tools
from saif1.agent.harness_openai_compat import (
    HarnessConfig,
    HarnessCredentialError,
    OpenAICompatClient,
    ProviderRetriesExhaustedError,
    _anthropic_messages_to_openai,
    _anthropic_tools_to_openai,
    _openai_response_to_shim,
    load_config_from_env,
)
from saif1.agent.investigator import investigate_session
from tests.conftest import assert_importable_with_blocked

YEAR = 2024
BAHRAIN_ROUND = 1


def _fake_rate_limit_error(retry_after: str | None = None) -> openai.RateLimitError:
    headers = {"retry-after": retry_after} if retry_after else {}
    response = SimpleNamespace(headers=headers, status_code=429, request=SimpleNamespace())
    return openai.RateLimitError("rate limited", response=response, body=None)


def _fake_server_error() -> openai.InternalServerError:
    """The real error seen on a live run: 503 'This model is currently
    experiencing high demand' - distinct from a 429, but equally worth
    retrying with backoff."""
    response = SimpleNamespace(headers={}, status_code=503, request=SimpleNamespace())
    return openai.InternalServerError("high demand", response=response, body=None)


def _fake_connection_error() -> openai.APIConnectionError:
    """The other real error seen on a live run: 'Server disconnected
    without sending a response' - a raw connection failure with no HTTP
    status at all, so (unlike the two above) this exception never carries
    a `.response`."""
    return openai.APIConnectionError(request=SimpleNamespace())


def _openai_completion(*, content: str | None = None, tool_calls: list | None = None, finish_reason: str = "stop"):
    message = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    choice = SimpleNamespace(finish_reason=finish_reason, message=message)
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20)
    return SimpleNamespace(choices=[choice], usage=usage)


def _openai_tool_call(call_id: str, name: str, arguments_json: str, extra_content: dict | None = None):
    return SimpleNamespace(
        id=call_id, function=SimpleNamespace(name=name, arguments=arguments_json), extra_content=extra_content
    )


class _FakeChatCompletions:
    def __init__(self, responses_or_exceptions: list):
        self._queue = list(responses_or_exceptions)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        item = self._queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class _FakeOpenAIClient:
    def __init__(self, responses_or_exceptions: list):
        self.chat = SimpleNamespace(completions=_FakeChatCompletions(responses_or_exceptions))


# --- load_config_from_env ---


def test_load_config_from_env_all_present(monkeypatch):
    monkeypatch.setenv("SAIF1_TEST_LLM_API_KEY", "fake-key")
    monkeypatch.setenv("SAIF1_TEST_LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    monkeypatch.setenv("SAIF1_TEST_LLM_MODEL", "gemini-2.5-flash")
    config = load_config_from_env()
    assert config.model == "gemini-2.5-flash"
    assert config.provider_host == "generativelanguage.googleapis.com"


def test_load_config_from_env_reports_every_missing_variable(monkeypatch):
    monkeypatch.delenv("SAIF1_TEST_LLM_API_KEY", raising=False)
    monkeypatch.delenv("SAIF1_TEST_LLM_BASE_URL", raising=False)
    monkeypatch.setenv("SAIF1_TEST_LLM_MODEL", "gemini-2.5-flash")
    with pytest.raises(HarnessCredentialError) as exc_info:
        load_config_from_env()
    missing_list = str(exc_info.value).split("Missing required environment variable(s): ")[1].split(".")[0]
    assert missing_list == "SAIF1_TEST_LLM_API_KEY, SAIF1_TEST_LLM_BASE_URL"


def test_load_config_from_env_never_falls_back_to_anthropic_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-real-key")
    monkeypatch.delenv("SAIF1_TEST_LLM_API_KEY", raising=False)
    monkeypatch.delenv("SAIF1_TEST_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("SAIF1_TEST_LLM_MODEL", raising=False)
    with pytest.raises(HarnessCredentialError):
        load_config_from_env()


# --- tool / message translation ---


def test_anthropic_tools_to_openai_shape():
    anthropic_tools = agent_tools.TOOLS  # not used directly; via adapter below
    from saif1.agent.adapter import build_anthropic_tools

    converted = _anthropic_tools_to_openai(build_anthropic_tools())
    assert len(converted) == len(anthropic_tools)
    sample = next(t for t in converted if t["function"]["name"] == "get_race_pace")
    assert sample["type"] == "function"
    assert sample["function"]["parameters"]["type"] == "object"
    assert "year" in sample["function"]["parameters"]["properties"]


def test_anthropic_messages_to_openai_initial_user_turn_is_passthrough():
    result = _anthropic_messages_to_openai("system text", [{"role": "user", "content": "Investigate this."}])
    assert result[0] == {"role": "system", "content": "system text"}
    assert result[1] == {"role": "user", "content": "Investigate this."}


def test_anthropic_messages_to_openai_translates_assistant_tool_use_and_tool_results():
    assistant_content = [
        SimpleNamespace(type="text", text="Looking into it."),
        SimpleNamespace(type="tool_use", id="call_1", name="get_race_pace", input={"year": YEAR}),
    ]
    tool_result_content = [
        {"type": "tool_result", "tool_use_id": "call_1", "content": '{"status": "ok"}', "is_error": False}
    ]
    messages = [
        {"role": "user", "content": "Investigate this."},
        {"role": "assistant", "content": assistant_content},
        {"role": "user", "content": tool_result_content},
    ]
    result = _anthropic_messages_to_openai("sys", messages)

    assistant_msg = next(m for m in result if m.get("role") == "assistant")
    assert assistant_msg["content"] == "Looking into it."
    assert assistant_msg["tool_calls"][0]["id"] == "call_1"
    assert assistant_msg["tool_calls"][0]["function"]["name"] == "get_race_pace"
    assert assistant_msg["tool_calls"][0]["function"]["arguments"] == '{"year": 2024}'

    tool_msg = next(m for m in result if m.get("role") == "tool")
    assert tool_msg["tool_call_id"] == "call_1"
    assert "extra_content" not in assistant_msg["tool_calls"][0]  # no signature captured - none replayed


def test_anthropic_messages_to_openai_replays_thought_signature_when_present():
    """Gemini 3's thinking models reject a re-sent tool_calls turn that's
    missing thought_signature - see the harness module docstring. This is
    the replay half of that round-trip."""
    assistant_content = [
        SimpleNamespace(
            type="tool_use", id="call_1", name="get_race_pace", input={"year": YEAR}, thought_signature="sig-abc"
        ),
    ]
    messages = [
        {"role": "user", "content": "Investigate this."},
        {"role": "assistant", "content": assistant_content},
    ]
    result = _anthropic_messages_to_openai("sys", messages)
    assistant_msg = next(m for m in result if m.get("role") == "assistant")
    assert assistant_msg["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "sig-abc"}}


# --- response translation ---


def test_openai_response_to_shim_text_only():
    response = _openai_completion(content="Nothing notable.", finish_reason="stop")
    shim = _openai_response_to_shim(response)
    assert shim.stop_reason == "end_turn"
    assert shim.content[0].type == "text"
    assert shim.content[0].text == "Nothing notable."
    assert shim.usage.input_tokens == 100
    assert shim.usage.output_tokens == 20


def test_openai_response_to_shim_tool_calls():
    response = _openai_completion(
        tool_calls=[_openai_tool_call("call_1", "get_race_pace", '{"year": 2024, "round_number": 1, "session_type": "R"}')],
        finish_reason="tool_calls",
    )
    shim = _openai_response_to_shim(response)
    assert shim.stop_reason == "tool_use"
    assert shim.content[0].type == "tool_use"
    assert shim.content[0].name == "get_race_pace"
    assert shim.content[0].input == {"year": 2024, "round_number": 1, "session_type": "R"}
    assert shim.content[0].thought_signature is None  # no extra_content on this call


def test_openai_response_to_shim_captures_thought_signature():
    """Confirmed against a real diagnostic call against gemini-3.6-flash,
    not assumed: the wire field is tool_calls[].extra_content.google.
    thought_signature."""
    response = _openai_completion(
        tool_calls=[
            _openai_tool_call(
                "call_1", "get_session_summary", "{}",
                extra_content={"google": {"thought_signature": "EocDCoQD..."}},
            )
        ],
        finish_reason="tool_calls",
    )
    shim = _openai_response_to_shim(response)
    assert shim.content[0].thought_signature == "EocDCoQD..."


def test_openai_response_to_shim_malformed_tool_arguments_do_not_crash():
    response = _openai_completion(
        tool_calls=[_openai_tool_call("call_1", "get_race_pace", "{not valid json")],
        finish_reason="tool_calls",
    )
    shim = _openai_response_to_shim(response)
    assert shim.content[0].type == "tool_use"
    assert "__unparseable_arguments__" in shim.content[0].input


def test_openai_response_to_shim_unmapped_finish_reason_defaults_to_end_turn():
    response = _openai_completion(content="filtered", finish_reason="content_filter")
    shim = _openai_response_to_shim(response)
    assert shim.stop_reason == "end_turn"


# --- OpenAICompatClient: retries, pacing, exhaustion ---


def _build_client() -> OpenAICompatClient:
    config = HarnessConfig(api_key="fake", base_url="https://example.invalid/v1beta/openai/", model="gemini-2.5-flash")
    return OpenAICompatClient(config)


def test_openai_compat_client_retries_on_rate_limit_then_succeeds(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda seconds: None)  # no real waiting in tests
    client = _build_client()
    success = _openai_completion(content="done", finish_reason="stop")
    client._client = _FakeOpenAIClient([_fake_rate_limit_error(retry_after="0.01"), success])

    shim = client.messages.create(model="gemini-2.5-flash", max_tokens=100, system="sys", tools=[], messages=[])
    assert shim.stop_reason == "end_turn"
    assert len(client._client.chat.completions.calls) == 2


def test_openai_compat_client_raises_after_exhausting_retries(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    client = _build_client()
    from saif1.agent import harness_openai_compat as harness_mod

    always_fails = [_fake_rate_limit_error() for _ in range(harness_mod._MAX_RETRIES + 1)]
    client._client = _FakeOpenAIClient(always_fails)

    with pytest.raises(ProviderRetriesExhaustedError):
        client.messages.create(model="gemini-2.5-flash", max_tokens=100, system="sys", tools=[], messages=[])


def test_openai_compat_client_retries_on_server_error_then_succeeds(monkeypatch):
    """Confirmed against a real live failure (503 'high demand') that the
    original implementation did NOT retry - only RateLimitError was
    caught. Server errors are just as transient and must be retried too."""
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    client = _build_client()
    success = _openai_completion(content="done", finish_reason="stop")
    client._client = _FakeOpenAIClient([_fake_server_error(), success])

    shim = client.messages.create(model="gemini-3.6-flash", max_tokens=100, system="sys", tools=[], messages=[])
    assert shim.stop_reason == "end_turn"
    assert len(client._client.chat.completions.calls) == 2


def test_openai_compat_client_raises_after_exhausting_server_error_retries(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    client = _build_client()
    from saif1.agent import harness_openai_compat as harness_mod

    always_fails = [_fake_server_error() for _ in range(harness_mod._MAX_RETRIES + 1)]
    client._client = _FakeOpenAIClient(always_fails)

    with pytest.raises(ProviderRetriesExhaustedError):
        client.messages.create(model="gemini-3.6-flash", max_tokens=100, system="sys", tools=[], messages=[])


def test_openai_compat_client_retries_on_connection_error_then_succeeds(monkeypatch):
    """Confirmed against a real live failure ('Server disconnected without
    sending a response') - a raw connection error with no HTTP response at
    all, distinct from both the 429 and 5xx cases but equally transient."""
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    client = _build_client()
    success = _openai_completion(content="done", finish_reason="stop")
    client._client = _FakeOpenAIClient([_fake_connection_error(), success])

    shim = client.messages.create(model="gemini-3.6-flash", max_tokens=100, system="sys", tools=[], messages=[])
    assert shim.stop_reason == "end_turn"
    assert len(client._client.chat.completions.calls) == 2


def test_openai_compat_client_paces_requests(monkeypatch):
    """Confirms _pace() actually sleeps for the configured minimum gap -
    without this, monkeypatching sleep to a no-op elsewhere could hide a
    pacing bug that would burn through the free tier for real."""
    from saif1.agent import harness_openai_compat as harness_mod

    sleep_calls: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda seconds: sleep_calls.append(seconds))
    monkeypatch.setattr(harness_mod, "_MIN_SECONDS_BETWEEN_REQUESTS", 5.0)

    client = _build_client()
    client._last_call_monotonic = time.monotonic()  # simulate a call that "just happened"
    client._pace()
    assert sleep_calls and sleep_calls[0] > 4.0


# --- module boundary ---


def test_agent_tools_importable_without_openai():
    assert_importable_with_blocked("saif1.agent.tools", ["openai"])


def test_agent_adapter_importable_without_openai():
    assert_importable_with_blocked("saif1.agent.adapter", ["openai"])


def test_harness_importable_without_fastf1():
    assert_importable_with_blocked("saif1.agent.harness_openai_compat", ["fastf1"])


# --- the actual point: the real, unmodified investigator loop against this shim ---


def test_investigate_session_runs_unmodified_against_harness_client(monkeypatch):
    """Drives the real saif1.agent.investigator.investigate_session() -
    same function the real Anthropic path uses, completely unmodified -
    through this harness's OpenAICompatClient. Proves the finding schema,
    _validate_and_filter_findings, and the derived-value ops don't assume
    Anthropic's response shape: this is a genuinely different provider
    shape (OpenAI-style tool_calls, JSON-string arguments, finish_reason)
    translated at the harness boundary only."""
    monkeypatch.setattr(time, "sleep", lambda seconds: None)

    pit_stops_call_args = {"year": YEAR, "round_number": 12, "session_type": "R", "driver": "VER"}
    pit_stops_data = agent_tools.get_pit_stops(2024, 12, "R", driver="VER").data

    round_1 = _openai_completion(
        tool_calls=[_openai_tool_call("call_1", "get_pit_stops", '{"year": 2024, "round_number": 12, "session_type": "R", "driver": "VER"}')],
        finish_reason="tool_calls",
    )
    import json as _json

    submit_input = {
        "findings": [
            {
                "claim_template": "{driver_code} made {VER_pit_stop_count} pit stops at the British GP.",
                "supporting_values": {
                    "driver_code": {"value": "VER", "of": {"tool": "get_pit_stops", "arguments": pit_stops_call_args}, "path": [0, "driver"]},
                    "first_stop_in_lap": {"value": 26, "of": {"tool": "get_pit_stops", "arguments": pit_stops_call_args}, "path": [0, "in_lap"]},
                },
                "derived_values": [
                    {
                        "label": "VER_pit_stop_count",
                        "op": "count",
                        "of": {"tool": "get_pit_stops", "arguments": pit_stops_call_args},
                        "value": 2,
                    }
                ],
                "tool_calls": [{"tool": "get_pit_stops", "arguments": pit_stops_call_args}],
                "caveats": [],
            }
        ]
    }
    round_2 = _openai_completion(
        tool_calls=[_openai_tool_call("call_2", "submit_findings", _json.dumps(submit_input))],
        finish_reason="tool_calls",
    )

    client = _build_client()
    client._client = _FakeOpenAIClient([round_1, round_2])

    run = investigate_session(
        2024, 12, "R", model="gemini-2.5-flash", client=client, cost_per_mtok={"input": 0.0, "output": 0.0}
    )

    assert run.rejected_findings == []
    assert len(run.findings) == 1
    resolved = run.findings[0].derived_values["VER_pit_stop_count"]
    assert resolved["value"] == 2
    assert resolved["derived_op"] == "count"
    assert run.call_log[0].result["data"] == pit_stops_data
