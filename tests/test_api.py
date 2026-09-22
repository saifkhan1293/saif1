"""The read-only API, against the real persisted files (offline, no live server)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from tests.conftest import assert_importable_with_blocked

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from saif1.api.app import LOCAL_DEV_ORIGINS, SessionStore, create_app  # noqa: E402
from saif1.config import DEFAULT_RESULTS_DIR  # noqa: E402

RESULTS = Path(DEFAULT_RESULTS_DIR)
pytestmark = pytest.mark.skipif(not list(RESULTS.glob("*.json")), reason="no persisted results present")


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(RESULTS)) as c:
        yield c


def test_api_is_importable_with_fastf1_anthropic_and_openai_blocked():
    assert_importable_with_blocked("saif1.api.app", ["fastf1", "anthropic", "openai"])


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["sessions"] == len(list(RESULTS.glob("*.json")))


def test_seasons_lists_years_on_disk(client):
    years = sorted({int(p.name[:4]) for p in RESULTS.glob("*.json")})
    assert client.get("/seasons").json() == {"seasons": years}


def test_season_sessions_match_the_files(client):
    r = client.get("/seasons/2026/sessions")
    assert r.status_code == 200
    body = r.json()
    files = sorted(RESULTS.glob("2026_*.json"))
    assert len(body["sessions"]) == len(files) and body["year"] == 2026
    assert set(body["sessions"][0]) == {"year", "round_number", "event_name", "session_type"}
    rounds = [s["round_number"] for s in body["sessions"]]
    assert rounds == sorted(rounds)


def test_unknown_season_is_404(client):
    assert client.get("/seasons/1999/sessions").status_code == 404


def test_session_response_is_the_persisted_file_unchanged(client):
    path = RESULTS / "2026_13_italian-grand-prix_R.json"
    r = client.get("/sessions/2026/13/R")
    assert r.status_code == 200 and r.headers["content-type"] == "application/json"
    assert r.content == path.read_bytes()          # byte for byte: nothing computed, derived or filtered
    assert r.json() == json.loads(path.read_text(encoding="utf-8"))


def test_every_persisted_session_is_served_identically(client):
    for path in sorted(RESULTS.glob("*.json")):
        s = json.loads(path.read_text(encoding="utf-8"))["session"]
        r = client.get(f"/sessions/{s['year']}/{s['round_number']}/{s['session_type']}")
        assert r.status_code == 200 and r.content == path.read_bytes(), path.name


@pytest.mark.parametrize("url", ["/sessions/2026/99/R", "/sessions/2026/13/X", "/sessions/1999/1/R", "/sessions/2026/13/r"])
def test_unknown_session_is_404(client, url):
    assert client.get(url).status_code == 404


def test_bad_path_types_are_rejected_not_crashed(client):
    assert client.get("/sessions/abc/1/R").status_code == 422


@pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
@pytest.mark.parametrize("url", ["/health", "/seasons", "/seasons/2026/sessions", "/sessions/2026/13/R"])
def test_no_write_methods(client, method, url):
    assert getattr(client, method)(url).status_code == 405


def test_no_agent_or_question_endpoint(client):
    paths = set(client.app.openapi()["paths"])
    assert paths == {"/health", "/seasons", "/seasons/{year}/sessions", "/sessions/{year}/{round_number}/{session_type}"}


def test_cors_allows_local_dev_origin_only(client):
    ok = client.get("/health", headers={"Origin": LOCAL_DEV_ORIGINS[0]})
    assert ok.headers.get("access-control-allow-origin") == LOCAL_DEV_ORIGINS[0]
    other = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in other.headers
    assert "*" not in LOCAL_DEV_ORIGINS


def _copy(tmp_path, name):
    src = RESULTS / name
    (tmp_path / name).write_bytes(src.read_bytes())
    return tmp_path / name


def test_a_newly_ingested_race_is_served_without_a_restart(tmp_path):
    _copy(tmp_path, "2026_13_italian-grand-prix_R.json")
    c = TestClient(create_app(tmp_path))
    assert c.get("/sessions/2026/14/R").status_code == 404
    _copy(tmp_path, "2026_14_spanish-grand-prix_R.json")
    assert c.get("/sessions/2026/14/R").status_code == 200
    assert [s["round_number"] for s in c.get("/seasons/2026/sessions").json()["sessions"]] == [13, 14]
    assert c.get("/health").json()["sessions"] == 2


def test_a_removed_file_stops_being_served(tmp_path):
    f = _copy(tmp_path, "2026_13_italian-grand-prix_R.json")
    c = TestClient(create_app(tmp_path))
    assert c.get("/sessions/2026/13/R").status_code == 200
    f.unlink()
    assert c.get("/sessions/2026/13/R").status_code == 404
    assert c.get("/seasons").json() == {"seasons": []}


def test_the_index_holds_no_file_bytes_and_serves_the_current_bytes_from_disk(tmp_path):
    f = _copy(tmp_path, "2026_13_italian-grand-prix_R.json")
    store = SessionStore(tmp_path)
    assert not any(isinstance(v, (bytes, bytearray)) for v in vars(store).values())
    assert all(isinstance(v, Path) for v in store._paths.values())
    original = f.read_bytes()
    assert store.raw(2026, 13, "R") == original
    f.write_bytes(original + b" ")                      # overwritten in place: the next read is the new bytes
    assert store.raw(2026, 13, "R") == original + b" "


def test_each_file_is_parsed_once_not_per_request_or_per_refresh(tmp_path):
    _copy(tmp_path, "2026_13_italian-grand-prix_R.json")
    store = SessionStore(tmp_path)
    assert store.files_parsed == 1
    for _ in range(5):
        store.years(); store.raw(2026, 13, "R")
    assert store.files_parsed == 1
    _copy(tmp_path, "2026_14_spanish-grand-prix_R.json")
    store.years()
    assert store.files_parsed == 2                       # only the new file was parsed; the first was not re-read


def test_an_unchanged_directory_is_not_rescanned(tmp_path):
    _copy(tmp_path, "2026_13_italian-grand-prix_R.json")
    store = SessionStore(tmp_path)
    assert store.refresh() is False
    _copy(tmp_path, "2026_14_spanish-grand-prix_R.json")
    assert store.refresh() is True and store.refresh() is False


def test_non_session_json_is_skipped(tmp_path):
    (tmp_path / "junk.json").write_text("{}")
    (tmp_path / "bad.json").write_text("not json")
    assert TestClient(create_app(tmp_path)).get("/seasons").json() == {"seasons": []}


def test_response_time_for_a_full_session_file(client):
    name = max(RESULTS.glob("*.json"), key=lambda p: p.stat().st_size)
    s = json.loads(name.read_text(encoding="utf-8"))["session"]
    url = f"/sessions/{s['year']}/{s['round_number']}/{s['session_type']}"
    client.get(url)
    times = []
    for _ in range(20):
        t = time.perf_counter()
        r = client.get(url)
        times.append(time.perf_counter() - t)
    assert r.status_code == 200 and max(times) < 1.0
    print(f"\nTIMING {name.name}: {len(r.content)} bytes; median {sorted(times)[10] * 1000:.1f} ms, max {max(times) * 1000:.1f} ms")


def test_trailing_slash_redirects_with_307(client):
    r = client.get("/sessions/2026/13/R/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"].endswith("/sessions/2026/13/R")
