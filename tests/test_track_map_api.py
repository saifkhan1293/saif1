"""GET /sessions/{year}/{round}/{type}/track-map against a temporary results directory and a temporary profiles directory."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from tests.conftest import assert_importable_with_blocked
from tests.test_track_map import make_doc, race

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from saif1 import minisector_store as store  # noqa: E402
from saif1.api.app import create_app  # noqa: E402
from saif1.config import DEFAULT_RESULTS_DIR  # noqa: E402

REAL = Path(DEFAULT_RESULTS_DIR) / "2026_18_united-states-grand-prix_R.json"
OTHER = Path(DEFAULT_RESULTS_DIR) / "2026_17_singapore-grand-prix_R.json"
pytestmark = pytest.mark.skipif(not REAL.exists() or not OTHER.exists(), reason="the persisted results used as a stand-in session are not present")


@pytest.fixture
def client(tmp_path):
    results, profiles = tmp_path / "results", tmp_path / "profiles"
    results.mkdir()
    shutil.copy(REAL, results / REAL.name)
    shutil.copy(OTHER, results / OTHER.name)
    doc = make_doc(race(["AAA", "BBB", "CCC"], 30, offsets={"BBB": {4: 0.4}}))
    doc["session"].update(year=2026, round_number=18, session_type="R", event_name="United States Grand Prix")
    store.save_document(doc, profiles)
    with TestClient(create_app(results, profiles_dir=profiles)) as c:
        c.profiles = profiles
        yield c


URL = "/sessions/2026/18/R/track-map"


def test_a_pair_returns_the_map_with_the_common_lap_count_beside_the_count(client):
    r = client.get(URL, params={"driver_a": "aaa", "driver_b": "bbb"})
    assert r.status_code == 200
    body = r.json()
    assert body["available"] and body["kind"] == "pair" and body["requested"] == ["AAA", "BBB"] and len(body["segments"]) == 25
    assert body["headline"]["distinguishable_segments"] == 1 and body["headline"]["common_laps"] == 30


def test_three_drivers_are_accepted(client):
    r = client.get(URL, params={"driver_a": "AAA", "driver_b": "BBB", "driver_c": "CCC"})
    assert r.status_code == 200 and r.json()["kind"] == "triple" and len(r.json()["pairs"]) == 3


@pytest.mark.parametrize("params", [
    {"driver_a": "AAA", "driver_b": "BBB", "driver_d": "CCC"},      # a fourth driver
    {"driver_a": "AAA", "driver_b": "BBB", "lap": "5"},              # a stray parameter
    {"driver_a": "AAA", "driver_b": "AAA"},                          # a repeat
    {"driver_a": "AAA"},                                             # too few
])
def test_a_bad_query_is_rejected_never_silently_ignored(client, params):
    assert client.get(URL, params=params).status_code == 422


def test_unknown_session_and_unknown_driver_are_404s_naming_the_reason(client):
    r = client.get("/sessions/2026/99/R/track-map", params={"driver_a": "AAA", "driver_b": "BBB"})
    assert r.status_code == 404 and r.json()["detail"]["reason"] == "session_not_persisted"
    r = client.get(URL, params={"driver_a": "AAA", "driver_b": "ZZZ"})
    assert r.status_code == 404 and r.json()["detail"] == {"status": "no_data", "reason": "driver_not_in_session", "driver": "ZZZ"}


def test_a_session_without_a_profile_file_is_available_false_in_the_speed_blocks_vocabulary(client):
    r = client.get("/sessions/2026/17/R/track-map", params={"driver_a": "VER", "driver_b": "NOR"})
    assert r.status_code == 200
    assert r.json()["available"] is False and r.json()["unavailable_reason"] == "minisectors_not_persisted" and r.json()["segments"] == []


def test_a_malformed_profile_file_is_a_500_that_says_so_not_a_wrong_map(client):
    path = next(client.profiles.glob("*.minisectors.json"))
    path.write_text(path.read_text(encoding="utf-8").replace(f'"schema_version":"{store.SCHEMA_VERSION}"', '"schema_version":"0.1"'), encoding="utf-8")
    r = client.get(URL, params={"driver_a": "AAA", "driver_b": "BBB"})
    assert r.status_code == 500 and r.json()["detail"]["status"] == "profile_unreadable"


def test_the_pure_modules_import_without_fastf1_or_the_llm_sdks():
    for module in ("saif1.track_map", "saif1.minisector_store"):
        assert_importable_with_blocked(module, ["fastf1", "anthropic", "openai"])
