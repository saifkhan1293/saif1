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

from saif1.api.app import CORS_ORIGINS_ENV, LOCAL_DEV_ORIGINS, SessionStore, create_app, extra_origins_from_env  # noqa: E402
from saif1.config import DEFAULT_RESULTS_DIR  # noqa: E402

RESULTS = Path(DEFAULT_RESULTS_DIR)
pytestmark = pytest.mark.skipif(not list(RESULTS.glob("[0-9][0-9][0-9][0-9]_*.json")), reason="no persisted results present")


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(RESULTS)) as c:
        yield c


def test_api_is_importable_with_fastf1_anthropic_and_openai_blocked():
    assert_importable_with_blocked("saif1.api.app", ["fastf1", "anthropic", "openai"])


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["sessions"] == len(list(RESULTS.glob("[0-9][0-9][0-9][0-9]_*.json")))


def test_seasons_lists_years_on_disk(client):
    years = sorted({int(p.name[:4]) for p in RESULTS.glob("[0-9][0-9][0-9][0-9]_*.json")})
    assert client.get("/seasons").json() == {"seasons": years}


def test_season_sessions_match_the_files(client):
    r = client.get("/seasons/2026/sessions")
    assert r.status_code == 200
    body = r.json()
    files = sorted(RESULTS.glob("2026_*.json"))
    assert len(body["sessions"]) == len(files) and body["year"] == 2026
    assert set(body["sessions"][0]) == {
        "year", "round_number", "event_name", "session_type",
        "event_date", "session_date", "location", "country", "schema_version", "winner", "session_lap_count",
    }
    rounds = [s["round_number"] for s in body["sessions"]]
    assert rounds == sorted(rounds)


def test_season_sessions_metadata_matches_the_file(client):
    r = client.get("/seasons/2026/sessions").json()
    entry = next(s for s in r["sessions"] if s["round_number"] == 13)
    doc = json.loads((RESULTS / "2026_13_italian-grand-prix_R.json").read_text(encoding="utf-8"))
    assert entry["event_date"] == doc["session"]["event_date"]
    assert entry["session_date"] == doc["session"]["session_date"]
    assert entry["location"] == doc["session"]["location"]
    assert entry["country"] == doc["session"]["country"]
    assert entry["schema_version"] == doc["schema_version"]
    winner_row = next(d for d in doc["drivers"] if d["finish_position"] == 1)
    assert entry["winner"] == {"driver": winner_row["driver"], "full_name": winner_row["full_name"]}
    assert entry["session_lap_count"] == winner_row["laps_completed"]


def test_no_null_winner_in_the_current_corpus_but_the_field_stays_nullable(client):
    """Ruling requires reporting this rather than assuming: every one of the 107
    persisted sessions has a classified winner. Checked here so the claim can't
    silently go stale. The null case itself is exercised in the next test with a
    constructed file, since no real example exists to test against."""
    for year in client.get("/seasons").json()["seasons"]:
        for s in client.get(f"/seasons/{year}/sessions").json()["sessions"]:
            assert s["winner"] is not None, s
            assert s["session_lap_count"] is not None, s


def test_session_lap_count_equals_the_winners_own_laps_completed_on_every_real_session(client):
    """Confirms the derivation actually agrees with the value the frontend used to
    read out of race_pace[0].total_laps (via drivers[0].laps_completed, the
    winner's own count) on the real corpus - a robustness improvement, not a
    behavior change, verified rather than assumed."""
    for path in sorted(RESULTS.glob("[0-9][0-9][0-9][0-9]_*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        s = doc["session"]
        entry = next(x for x in client.get(f"/seasons/{s['year']}/sessions").json()["sessions"]
                     if x["round_number"] == s["round_number"] and x["session_type"] == s["session_type"])
        winner_row = next(d for d in doc["drivers"] if d["finish_position"] == 1)
        assert entry["session_lap_count"] == winner_row["laps_completed"], path.name


def test_a_session_with_no_classified_winner_has_a_null_winner_field(tmp_path):
    """No file in the real corpus has this shape (see the test above) - constructed
    here because the contract commits to the null case regardless."""
    doc = {
        "schema_version": "1.4",
        "session": {"year": 2099, "round_number": 1, "event_name": "Abandoned GP", "session_type": "R",
                    "location": "Nowhere", "country": "Nowhere", "event_date": "2099-01-01", "session_date": "2099-01-01T00:00:00"},
        "drivers": [{"driver": "AAA", "full_name": "A A", "finish_position": None}],
    }
    (tmp_path / "2099_01_abandoned-gp_R.json").write_text(json.dumps(doc), encoding="utf-8")
    c = TestClient(create_app(tmp_path))
    entry = c.get("/seasons/2099/sessions").json()["sessions"][0]
    assert entry["winner"] is None
    assert entry["session_lap_count"] is None    # no driver has a laps_completed value at all


def test_session_lap_count_is_the_max_not_tied_to_the_winners_array_position(tmp_path):
    """The point of the fix: this must work even when the winner isn't drivers[0]
    (proving it doesn't quietly depend on array order the way race_pace[0] did)."""
    doc = {
        "schema_version": "1.4",
        "session": {"year": 2099, "round_number": 2, "event_name": "Order Test GP", "session_type": "R",
                    "location": "Nowhere", "country": "Nowhere", "event_date": "2099-01-01", "session_date": "2099-01-01T00:00:00"},
        "drivers": [
            {"driver": "BBB", "full_name": "B B", "finish_position": 2, "laps_completed": 55},
            {"driver": "AAA", "full_name": "A A", "finish_position": 1, "laps_completed": 57},
        ],
    }
    (tmp_path / "2099_02_order-test-gp_R.json").write_text(json.dumps(doc), encoding="utf-8")
    c = TestClient(create_app(tmp_path))
    entry = c.get("/seasons/2099/sessions").json()["sessions"][0]
    assert entry["session_lap_count"] == 57


def test_unknown_season_is_404(client):
    assert client.get("/seasons/1999/sessions").status_code == 404


def _without_conditions(content: bytes) -> bytes:
    """The served bytes with the one inserted `conditions` key removed: what is left must be the persisted file, byte for byte."""
    doc = json.loads(content)
    inserted = b"," + b'"conditions":' + json.dumps(doc["conditions"], separators=(",", ":")).encode("utf-8")
    assert content.count(inserted) == 1
    return content.replace(inserted, b"")


def test_session_response_is_the_persisted_file_with_exactly_one_key_inserted(client):
    path = RESULTS / "2026_13_italian-grand-prix_R.json"
    r = client.get("/sessions/2026/13/R")
    assert r.status_code == 200 and r.headers["content-type"] == "application/json"
    assert _without_conditions(r.content) == path.read_bytes()          # every byte of the file is served, in order; the only addition is the one key
    served, stored = r.json(), json.loads(path.read_text(encoding="utf-8"))
    assert list(served)[-1] == "conditions" and list(served)[:-1] == list(stored)
    assert {k: v for k, v in served.items() if k != "conditions"} == stored
    assert served["weather"] == stored["weather"]                       # the stored weather block, classification included, is never touched


def test_every_persisted_session_is_served_as_its_file_plus_the_one_key(client):
    for path in sorted(RESULTS.glob("[0-9][0-9][0-9][0-9]_*.json")):
        s = json.loads(path.read_text(encoding="utf-8"))["session"]
        r = client.get(f"/sessions/{s['year']}/{s['round_number']}/{s['session_type']}")
        assert r.status_code == 200 and _without_conditions(r.content) == path.read_bytes(), path.name


@pytest.mark.parametrize("url", ["/sessions/2026/99/R", "/sessions/2026/13/X", "/sessions/1999/1/R", "/sessions/2026/13/r"])
def test_unknown_session_is_404(client, url):
    assert client.get(url).status_code == 404


def test_bad_path_types_are_rejected_not_crashed(client):
    assert client.get("/sessions/abc/1/R").status_code == 422


@pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
@pytest.mark.parametrize("url", ["/health", "/seasons", "/seasons/2026/sessions", "/seasons/2026/standings", "/sessions/2026/13/R", "/ingest-status"])
def test_no_write_methods(client, method, url):
    assert getattr(client, method)(url).status_code == 405


def test_no_agent_or_question_endpoint(client):
    paths = set(client.app.openapi()["paths"])
    assert paths == {"/health", "/seasons", "/seasons/{year}/sessions", "/seasons/{year}/standings", "/sessions/{year}/{round_number}/{session_type}",
                     "/sessions/{year}/{round_number}/{session_type}/compare", "/sessions/{year}/{round_number}/{session_type}/classification", "/ingest-status",
                     "/sessions/{year}/{round_number}/{session_type}/track-map"}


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
    name = max(RESULTS.glob("[0-9][0-9][0-9][0-9]_*.json"), key=lambda p: p.stat().st_size)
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


def test_extra_cors_origins_come_from_the_environment_and_are_added_to_the_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv(CORS_ORIGINS_ENV, "http://192.168.70.164:5173, http://192.168.70.164:3000/")
    c = TestClient(create_app(tmp_path))
    ok = c.get("/health", headers={"Origin": "http://192.168.70.164:5173"})
    assert ok.headers.get("access-control-allow-origin") == "http://192.168.70.164:5173"
    assert c.get("/health", headers={"Origin": "http://192.168.70.164:3000"}).headers.get("access-control-allow-origin")
    assert c.get("/health", headers={"Origin": LOCAL_DEV_ORIGINS[0]}).headers.get("access-control-allow-origin") == LOCAL_DEV_ORIGINS[0]
    other = c.get("/health", headers={"Origin": "http://192.168.70.165:5173"})   # a different LAN address is still refused
    assert "access-control-allow-origin" not in other.headers


def test_no_env_var_means_only_the_local_defaults(monkeypatch, tmp_path):
    monkeypatch.delenv(CORS_ORIGINS_ENV, raising=False)
    c = TestClient(create_app(tmp_path))
    assert "access-control-allow-origin" not in c.get("/health", headers={"Origin": "http://192.168.70.164:5173"}).headers


@pytest.mark.parametrize("bad", ["*", "http://*.example.com", "192.168.70.164:5173", "ftp://x"])
def test_wildcards_and_non_origins_are_refused(bad):
    with pytest.raises(ValueError):
        extra_origins_from_env({CORS_ORIGINS_ENV: bad})


def test_ingest_status_route_serves_the_real_status_file(client):
    import json as _json
    status_path = RESULTS / "_ingest_status.json"
    if not status_path.exists():
        pytest.skip("no _ingest_status.json present")
    on_disk = _json.loads(status_path.read_text(encoding="utf-8"))
    body = client.get("/ingest-status").json()
    assert body["timestamp"] == on_disk["timestamp"] and body["outcome"] == on_disk["outcome"]
    assert isinstance(body["age_seconds"], (int, float)) and body["age_seconds"] >= 0
    assert isinstance(body["age"], str) and body["age"]


def test_ingest_status_404s_when_no_status_file_exists(tmp_path):
    c = TestClient(create_app(tmp_path))
    r = c.get("/ingest-status")
    assert r.status_code == 404


def test_ingest_status_age_is_derived_fresh_not_cached(tmp_path, monkeypatch):
    import json as _json
    from datetime import datetime, timedelta, timezone
    old = (datetime.now(timezone.utc) - timedelta(days=5, hours=3)).isoformat()
    (tmp_path / "_ingest_status.json").write_text(_json.dumps({"timestamp": old, "outcome": "ok", "sessions": {}}), encoding="utf-8")
    c = TestClient(create_app(tmp_path))
    body = c.get("/ingest-status").json()
    assert body["age_seconds"] > 5 * 86400
    assert "5 day" in body["age"]


def test_ingest_status_with_a_malformed_or_missing_timestamp_still_returns_the_rest(tmp_path):
    import json as _json
    (tmp_path / "_ingest_status.json").write_text(_json.dumps({"outcome": "ok", "sessions": {}}), encoding="utf-8")
    c = TestClient(create_app(tmp_path))
    body = c.get("/ingest-status").json()
    assert body["outcome"] == "ok" and body["age_seconds"] is None and body["age"] is None


def test_ingest_status_reads_the_file_fresh_on_every_request_not_cached_at_store_creation(tmp_path):
    import json as _json
    import time
    (tmp_path / "_ingest_status.json").write_text(_json.dumps({"timestamp": "2020-01-01T00:00:00+00:00", "outcome": "failed", "sessions": {}}), encoding="utf-8")
    c = TestClient(create_app(tmp_path))
    assert c.get("/ingest-status").json()["outcome"] == "failed"
    time.sleep(0.01)
    (tmp_path / "_ingest_status.json").write_text(_json.dumps({"timestamp": "2020-01-01T00:00:00+00:00", "outcome": "ok", "sessions": {}}), encoding="utf-8")
    assert c.get("/ingest-status").json()["outcome"] == "ok"
