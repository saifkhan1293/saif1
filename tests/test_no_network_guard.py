"""The test suite's outbound-network guard (tests/conftest.py): an unexpected request fails LOUDLY and NAMES the host, however it is made and even if the
code under test swallows the exception. These tests provoke refused attempts on purpose, so they carry allow_network_attempts."""

from __future__ import annotations

import socket

import pytest

from tests import conftest as cf

pytestmark = pytest.mark.allow_network_attempts


def test_a_dns_lookup_of_an_outside_host_raises_and_names_it():
    with pytest.raises(cf.UnexpectedNetworkAccess, match=r"DNS lookup of 'example\.invalid'"):
        socket.getaddrinfo("example.invalid", 80)


def test_a_connection_to_an_outside_address_raises_and_names_it():
    with pytest.raises(cf.UnexpectedNetworkAccess, match=r"203\.0\.113\.7"):
        socket.create_connection(("203.0.113.7", 443), timeout=1)                       # stopped at the address lookup
    s = socket.socket()
    try:
        with pytest.raises(cf.UnexpectedNetworkAccess, match=r"connection to '203\.0\.113\.7:443'"):
            s.connect(("203.0.113.7", 443))                                             # a raw connect, no lookup
        with pytest.raises(cf.UnexpectedNetworkAccess):
            s.connect_ex(("203.0.113.7", 443))
    finally:
        s.close()


def test_requests_and_urllib_are_stopped_too_whichever_library_makes_the_call():
    import urllib.request
    import requests
    with pytest.raises(Exception) as e1:
        requests.get("http://example.invalid/x", timeout=2)
    assert "example.invalid" in str(e1.value) and "UNEXPECTED NETWORK ACCESS" in str(e1.value)
    with pytest.raises(Exception) as e2:
        urllib.request.urlopen("http://example.invalid/x", timeout=2)
    assert "example.invalid" in str(e2.value)


def test_an_attempt_is_recorded_even_when_the_code_under_test_swallows_the_error():
    before = len(cf._network_attempts)
    try:
        socket.getaddrinfo("swallowed.invalid", 80)
    except Exception:
        pass                                                                    # what a lenient loader would do
    assert any("swallowed.invalid" in m for m in cf._network_attempts[before:])  # the autouse fixture fails any other test on exactly this record


def test_loopback_is_allowed_and_a_unix_style_or_bind_call_is_not_judged():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    try:
        c = socket.create_connection(srv.getsockname(), timeout=2)
        c.close()
    finally:
        srv.close()
    assert socket.getaddrinfo("localhost", 80) and cf._is_local("::1") and cf._is_local("127.0.0.5") and cf._is_local("") and not cf._is_local("8.8.8.8")


def test_the_timeout_backstop_is_configured():
    import tomllib
    from pathlib import Path
    cfg = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pytest"]["ini_options"]
    assert cfg["timeout"] == 300 and cfg["timeout_method"] == "thread"
