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

from saif1.api.app import LOCAL_DEV_ORIGINS, create_app  # noqa: E402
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


def test_index_is_built_once_at_startup_not_per_request(tmp_path):
    src = RESULTS / "2026_13_italian-grand-prix_R.json"
    (tmp_path / src.name).write_bytes(src.read_bytes())
    c = TestClient(create_app(tmp_path))
    assert c.get("/seasons").json() == {"seasons": [2026]}
    late = {"session": {"year": 2026, "round_number": 99, "event_name": "Late", "session_type": "R"}}
    (tmp_path / "2026_99_late_R.json").write_text(json.dumps(late))
    (tmp_path / src.name).unlink()
    assert [s["round_number"] for s in c.get("/seasons/2026/sessions").json()["sessions"]] == [13]   # a later file is not seen
    assert c.get("/sessions/2026/13/R").status_code == 200                                       # a removed file is still served from memory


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
