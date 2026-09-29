"""Official classification (DNS/DSQ/CLASSIFIED/DNF), derived from status +
laps_completed, never looked up from status. The whole point is that a lookup
table is wrong for "Withdrew" (means DNS in one session, DNF in another) - both
real cases are pinned here so a future refactor that reintroduces a lookup
fails immediately. Offline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from saif1.classification import CLASSIFICATIONS, classify_driver, classify_drivers
from saif1.config import DEFAULT_RESULTS_DIR
from tests.conftest import assert_importable_with_blocked

RESULTS = Path(DEFAULT_RESULTS_DIR)


# ------------------------------------------------------------ the rule, in isolation

def test_zero_laps_is_dns_regardless_of_status():
    for status in ("Did not start", "Withdrew", "Retired", "Disqualified", "Accident"):
        assert classify_driver(status, 0)["classification"] == "DNS", status


def test_disqualified_with_laps_is_dsq_not_dns():
    assert classify_driver("Disqualified", 44)["classification"] == "DSQ"


def test_disqualified_with_zero_laps_is_dns_not_dsq():
    """The laps_completed==0 check runs FIRST: a pre-race disqualification
    (e.g. a weighbridge failure) is a non-starter, not a DSQ."""
    assert classify_driver("Disqualified", 0)["classification"] == "DNS"


def test_finished_is_classified():
    assert classify_driver("Finished", 57)["classification"] == "CLASSIFIED"


def test_lapped_is_classified_not_dnf():
    """CRITICAL per the ruling: a lapped driver is a FINISHER (F1: '+1 Lap'),
    the second most common status in the corpus (410 rows). Treating Lapped as
    non-finishing mislabels a large part of most grids."""
    result = classify_driver("Lapped", 55)
    assert result["classification"] == "CLASSIFIED" and result["classification_reason"] is None


def test_an_unrecognized_reason_string_still_classifies_as_dnf():
    """No lookup table: a status this project has never seen must still work."""
    for status in ("Gearbox", "Hydraulics", "Power Unit", "Anything Else At All"):
        result = classify_driver(status, 30)
        assert result["classification"] == "DNF" and result["classification_reason"] == status


def test_known_reason_strings_are_dnf_with_the_reason_preserved():
    for status in ("Accident", "Collision damage", "Undertray", "Brakes"):
        result = classify_driver(status, 20)
        assert result["classification"] == "DNF" and result["classification_reason"] == status


def test_plain_did_not_start_has_no_redundant_reason():
    assert classify_driver("Did not start", 0)["classification_reason"] is None


def test_a_withdrawn_dns_reason_is_still_surfaced():
    assert classify_driver("Withdrew", 0)["classification_reason"] == "Withdrew"


@pytest.mark.parametrize("laps", [None, 0])
def test_missing_or_zero_laps_completed_is_dns(laps):
    assert classify_driver("Retired", laps)["classification"] == "DNS"


def test_every_classification_is_one_of_the_four():
    for status, laps in (("Finished", 10), ("Lapped", 10), ("Disqualified", 10), ("Disqualified", 0),
                        ("Retired", 5), ("Did not start", 0), ("Withdrew", 0), ("Withdrew", 10), ("Anything", 5)):
        assert classify_driver(status, laps)["classification"] in CLASSIFICATIONS


# ------------------------------------------------------------ the two real Withdrew cases

real = pytest.mark.skipif(not (RESULTS / "2023_15_singapore-grand-prix_R.json").exists(), reason="no persisted results present")


@real
def test_singapore_2023_stroll_withdrew_zero_laps_is_dns():
    doc = json.loads((RESULTS / "2023_15_singapore-grand-prix_R.json").read_text(encoding="utf-8"))
    row = next(d for d in doc["drivers"] if d["driver"] == "STR")
    assert (row["status"], row["laps_completed"]) == ("Withdrew", 0)          # the persisted input, unchanged
    result = classify_driver(row["status"], row["laps_completed"])
    assert result["classification"] == "DNS" and result["classification_reason"] == "Withdrew"


@real
def test_mexico_city_2023_alonso_withdrew_47_laps_is_dnf():
    doc = json.loads((RESULTS / "2023_19_mexico-city-grand-prix_R.json").read_text(encoding="utf-8"))
    row = next(d for d in doc["drivers"] if d["driver"] == "ALO")
    assert (row["status"], row["laps_completed"]) == ("Withdrew", 47)
    result = classify_driver(row["status"], row["laps_completed"])
    assert result["classification"] == "DNF" and result["classification_reason"] == "Withdrew"
    assert result["classification"] != classify_driver("Withdrew", 0)["classification"]      # same string, opposite classification


@real
def test_dutch_2023_leclerc_undertray_is_dnf_with_the_reason_preserved():
    doc = json.loads((RESULTS / "2023_13_dutch-grand-prix_R.json").read_text(encoding="utf-8"))
    row = next(d for d in doc["drivers"] if d["driver"] == "LEC")
    assert (row["status"], row["laps_completed"]) == ("Undertray", 41)
    result = classify_driver(row["status"], row["laps_completed"])
    assert result["classification"] == "DNF" and result["classification_reason"] == "Undertray"


# ------------------------------------------------------------ classify_drivers / status untouched

def test_classify_drivers_never_mutates_the_original_rows():
    drivers = [{"driver": "AAA", "status": "Withdrew", "laps_completed": 0, "points": 0.0}]
    original = json.dumps(drivers)
    out = classify_drivers(drivers)
    assert json.dumps(drivers) == original                     # the input list/dicts are untouched
    assert out[0]["status"] == "Withdrew" and out is not drivers and out[0] is not drivers[0]
    assert out[0]["classification"] == "DNS"


def test_classify_drivers_preserves_every_original_field():
    row = {"driver": "AAA", "full_name": "A A", "team": "Team", "grid_position": 1, "finish_position": 1,
           "status": "Finished", "points": 25.0, "laps_completed": 57, "finish_time_s": 5000.0}
    out = classify_drivers([row])[0]
    assert all(out[k] == v for k, v in row.items())
    assert out["classification"] == "CLASSIFIED"


@real
def test_status_field_is_byte_identical_on_every_real_driver_row_after_classification():
    """The verbatim status field must never be touched - checked against all 107
    persisted sessions, not just constructed cases."""
    for path in sorted(RESULTS.glob("[0-9][0-9][0-9][0-9]_*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        out = classify_drivers(doc["drivers"])
        for original, classified in zip(doc["drivers"], out):
            assert classified["status"] == original["status"], path.name
            assert classified["laps_completed"] == original["laps_completed"], path.name


def test_module_imports_with_every_heavy_dependency_blocked():
    assert_importable_with_blocked("saif1.classification", ["fastf1", "anthropic", "openai", "pandas", "numpy"])


# ------------------------------------------------------------ the route

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from saif1.api.app import create_app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(RESULTS))


@real
def test_route_serves_the_derived_classification_for_the_two_real_withdrew_cases(client):
    stroll = next(d for d in client.get("/sessions/2023/15/R/classification").json()["drivers"] if d["driver"] == "STR")
    alonso = next(d for d in client.get("/sessions/2023/19/R/classification").json()["drivers"] if d["driver"] == "ALO")
    assert (stroll["classification"], stroll["classification_reason"]) == ("DNS", "Withdrew")
    assert (alonso["classification"], alonso["classification_reason"]) == ("DNF", "Withdrew")


@real
def test_route_matches_classify_drivers_exactly(client):
    doc = json.loads((RESULTS / "2023_13_dutch-grand-prix_R.json").read_text(encoding="utf-8"))
    assert client.get("/sessions/2023/13/R/classification").json()["drivers"] == classify_drivers(doc["drivers"])


def test_route_404s_for_an_unknown_session(client):
    assert client.get("/sessions/1999/1/R/classification").status_code == 404


@real
def test_comparison_endpoint_also_carries_classification(client):
    body = client.get("/sessions/2023/1/R/compare?driver_a=VER&driver_b=PER").json()
    assert body["drivers"]["a"]["classification"] == "CLASSIFIED"
    assert body["drivers"]["a"]["status"] == "Finished"          # verbatim status still present, unchanged
