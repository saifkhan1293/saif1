"""The refusing adapter, proven in BOTH directions against FastF1 3.8.3's own request path:
  1. a request to the live-timing archive is refused (and recorded, and never reaches a socket);
  2. a request to anything else - a local server, and a Jolpica-shaped host - still goes through.
A guard that only proved the first would pass while the pipeline was quietly broken (the lap-1 fill needs Jolpica)."""

from __future__ import annotations

import io
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import fastf1
import pytest
import requests
from requests.adapters import BaseAdapter, HTTPAdapter
from urllib3.response import HTTPResponse

from saif1.data import livetiming_guard as lg

ARCHIVE = "https://livetiming.formula1.com/static/2026/2026-10-25_United_States_Grand_Prix/2026-10-25_Race/SessionInfo.jsonStream"
MIRROR = "https://livetiming-mirror.fastf1.dev/static/2026/x/SessionInfo.jsonStream"


class _Ok(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"{}"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Ok)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/ok"
    srv.shutdown()


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    """FastF1's real Cache wired to a temp directory, with the guard on."""
    monkeypatch.setattr(fastf1.Cache, "_requests_session_cached", None)
    fastf1.Cache.enable_cache(str(tmp_path))
    lg.block_livetiming()
    lg.reset()
    yield
    lg.reset()


class _FakeJolpica(BaseAdapter):
    """Answers 200 for the Jolpica host without a network, standing in for api.jolpi.ca."""

    def send(self, request, **kwargs):
        raw = HTTPResponse(body=io.BytesIO(b'{"ok": true}'), status=200, headers={"Content-Type": "application/json"},
                           preload_content=False, request_url=request.url)
        return HTTPAdapter().build_response(request, raw)

    def close(self):
        pass


def _no_socket(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a network connection was attempted")
    monkeypatch.setattr(socket.socket, "connect", boom)


def test_direction_one_the_archive_and_its_mirror_are_refused_recorded_and_never_reach_a_socket(guarded, monkeypatch):
    _no_socket(monkeypatch)
    for url in (ARCHIVE, MIRROR):
        with pytest.raises(lg.LivetimingRefused):
            fastf1.Cache.requests_get(url, headers={})
    assert lg.refused_urls() == [ARCHIVE, MIRROR]


def test_direction_one_also_holds_on_the_uncached_session_and_for_posts(guarded, monkeypatch):
    _no_socket(monkeypatch)
    with fastf1.Cache.disabled():                      # FastF1's other request session (no HTTP cache)
        with pytest.raises(lg.LivetimingRefused):
            fastf1.Cache.requests_get(ARCHIVE, headers={})
    with pytest.raises(lg.LivetimingRefused):
        fastf1.Cache.requests_post(ARCHIVE, data={})


def test_direction_two_other_hosts_still_get_through_both_request_sessions(guarded, server):
    assert fastf1.Cache.requests_get(server).status_code == 200
    with fastf1.Cache.disabled():
        assert fastf1.Cache.requests_get(server).status_code == 200
    assert lg.refused_urls() == []


def test_direction_two_a_jolpica_shaped_host_is_not_shadowed_by_the_guard(tmp_path, monkeypatch):
    """The fake answers EVERY https host (mounted on the short prefix "https://"), BEFORE the guard is installed. A
    guard that blocked too much - e.g. all of https:// - would replace it and refuse Jolpica and GitHub too; the real
    guard only takes the live-timing hosts, which are longer prefixes and so win only for those."""
    jolpica = "https://api.jolpi.ca/ergast/f1/2026/18/laps/1.json"
    github = "https://raw.githubusercontent.com/theOehrly/f1schedule/master/schedule_2026.json"
    monkeypatch.setattr(fastf1.Cache, "_requests_session_cached", None)
    fastf1.Cache.enable_cache(str(tmp_path))
    for session in (fastf1.Cache._requests_session, fastf1.Cache._requests_session_cached):
        session.mount("https://", _FakeJolpica())
    lg.block_livetiming()
    lg.reset()
    assert fastf1.Cache.requests_get(jolpica).status_code == 200
    assert fastf1.Cache.requests_get(github).status_code == 200
    with pytest.raises(lg.LivetimingRefused):         # ...while the archive on the SAME sessions is still refused
        fastf1.Cache.requests_get(ARCHIVE, headers={})
    assert lg.refused_urls() == [ARCHIVE]


def test_the_guard_survives_fastf1_recreating_its_cached_session(tmp_path, monkeypatch):
    monkeypatch.setattr(fastf1.Cache, "_requests_session_cached", None)
    (tmp_path / "a").mkdir()
    fastf1.Cache.enable_cache(str(tmp_path / "a"))
    lg.block_livetiming()
    first = fastf1.Cache._requests_session_cached
    (tmp_path / "b").mkdir()
    fastf1.Cache.enable_cache(str(tmp_path / "b"))      # a new cached session object
    assert fastf1.Cache._requests_session_cached is not first
    lg.block_livetiming()
    lg.block_livetiming()                               # idempotent
    lg.reset()
    with pytest.raises(lg.LivetimingRefused):
        fastf1.Cache.requests_get(ARCHIVE, headers={})
    assert lg.refused_urls() == [ARCHIVE]


def test_refused_urls_drop_query_strings_and_reset_clears_the_record(guarded):
    with pytest.raises(lg.LivetimingRefused):
        fastf1.Cache.requests_get(ARCHIVE + "?secret=1", headers={})
    assert lg.refused_urls() == [ARCHIVE]
    lg.reset()
    assert lg.refused_urls() == []
