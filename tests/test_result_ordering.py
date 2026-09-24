"""Ordering guarantees documented in docs/api_contract.md ("Ordering
guarantees"), re-verified against every file currently in data/results/. The
frontend derives rank from array position, so a guarantee that silently lapsed
would become a wrong number on a page - these tests exist so it cannot.

Each test asserts the guarantee holds for every file that has the array in
question (an empty or absent array trivially satisfies any ordering and is
skipped). If a future ingested file breaks a stated guarantee, the matching
test here fails, not silently.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from saif1.config import DEFAULT_RESULTS_DIR

RESULTS = Path(DEFAULT_RESULTS_DIR)
FILES = sorted(RESULTS.glob("[0-9][0-9][0-9][0-9]_*.json"))  # real session results only - excludes _ingest_status.json etc.
pytestmark = pytest.mark.skipif(not FILES, reason="no persisted results present")


@pytest.fixture(scope="module")
def docs():
    return [(p, json.loads(p.read_text(encoding="utf-8"))) for p in FILES]


def test_at_least_the_known_corpus_size_is_present(docs):
    """A sanity floor, not a moving target: fails loudly if the results directory
    is somehow empty or drastically smaller than expected, rather than every
    other test in this file silently passing on zero files."""
    assert len(docs) >= 100


def test_drivers_is_ascending_by_finish_position_with_unclassified_last(docs):
    for path, d in docs:
        fps = [row["finish_position"] for row in d["drivers"]]
        first_null = next((i for i, v in enumerate(fps) if v is None), len(fps))
        assert all(v is None for v in fps[first_null:]), path.name        # nulls, once they start, run to the end
        classified = [v for v in fps[:first_null]]
        assert classified == sorted(classified), path.name


@pytest.mark.parametrize("field", ["stints", "tyre_degradation", "pit_stops"])
def test_alphabetical_by_driver(docs, field):
    for path, d in docs:
        arr = d.get(field, [])
        if not arr:
            continue
        codes = [row["driver"] for row in arr]
        assert codes == sorted(codes), (field, path.name)


@pytest.mark.parametrize("field", [
    "race_pace.representative_race_pace", "race_pace.green_flag_pace",
    "position_progression", "gap_progression", "lap_exclusions",
])
def test_matches_the_order_of_the_top_level_drivers_array(docs, field):
    for path, d in docs:
        arr = d
        for part in field.split("."):
            arr = arr[part]
        if not arr:
            continue
        driver_order = [row["driver"] for row in d["drivers"]]
        arr_order = [row["driver"] for row in arr]
        assert arr_order == [c for c in driver_order if c in set(arr_order)], (field, path.name)


def test_position_changes_is_descending_by_positions_gained(docs):
    for path, d in docs:
        arr = d.get("position_changes", [])
        gained = [row["positions_gained"] for row in arr if row["positions_gained"] is not None]
        assert gained == sorted(gained, reverse=True), path.name


def test_session_status_is_chronological_by_time_s(docs):
    for path, d in docs:
        arr = d.get("session_status", [])
        times = [row["time_s"] for row in arr]
        assert times == sorted(times), path.name


def test_track_conditions_is_chronological_by_start_lap(docs):
    for path, d in docs:
        arr = d.get("track_conditions", [])
        starts = [row["start_lap"] for row in arr]
        assert starts == sorted(starts), path.name


# race_control_messages: NO guarantee (documented). Two known files each have
# exactly one out-of-order pair in the real source data. This test pins that
# fact rather than the (false) claim that the field is always chronological -
# if a THIRD file develops a new out-of-order pair, or either known exception
# is fixed upstream, this fails and the contract doc needs updating either way.
KNOWN_RACE_CONTROL_EXCEPTIONS = {"2023_11_hungarian-grand-prix_R.json", "2026_07_barcelona-grand-prix_R.json"}


def test_race_control_messages_ordering_exceptions_are_exactly_the_documented_two(docs):
    out_of_order_files = set()
    for path, d in docs:
        times = [row["time"] for row in d.get("race_control_messages", [])]
        if times != sorted(times):
            out_of_order_files.add(path.name)
    assert out_of_order_files == KNOWN_RACE_CONTROL_EXCEPTIONS


# ---- within-driver ordering (rows of the SAME driver inside stints / tyre_degradation / pit_stops)
#
# BY CONSTRUCTION, not merely observed: stints are sorted on (driver, stint_number)
# in analysis/stints.py; pit stops are built from a sort_values(["Driver", "LapNumber"])
# in analysis/strategy.py; tyre_degradation is one row per stint emitted by iterating
# the already-sorted stints list (persistence._build_tyre_degradation), so it inherits
# that order. These tests re-verify it on every file, so an ingested file that
# somehow broke it (or a refactor that dropped a sort) fails CI.

def _by_driver(rows):
    grouped: dict[str, list] = {}
    for row in rows:
        grouped.setdefault(row["driver"], []).append(row)
    return grouped


@pytest.mark.parametrize("field,key", [("stints", "stint_number"), ("tyre_degradation", "stint_number"), ("pit_stops", "in_lap")])
def test_rows_of_the_same_driver_are_strictly_ascending(docs, field, key):
    for path, d in docs:
        for driver, rows in _by_driver(d.get(field, [])).items():
            values = [r[key] for r in rows]
            assert values == sorted(set(values)), (field, driver, path.name)      # ascending AND no duplicates


def test_each_drivers_rows_are_contiguous_not_interleaved(docs):
    """Alphabetical-by-driver plus within-driver ascending only means 'rows in source
    order' if a driver's rows are also adjacent - pin that too."""
    for path, d in docs:
        for field in ("stints", "tyre_degradation", "pit_stops"):
            seen_closed = set()
            previous = None
            for row in d.get(field, []):
                if row["driver"] != previous:
                    assert row["driver"] not in seen_closed, (field, row["driver"], path.name)
                    if previous is not None:
                        seen_closed.add(previous)
                    previous = row["driver"]


def test_tyre_degradation_is_one_row_per_stint_in_the_same_order(docs):
    for path, d in docs:
        assert [(r["driver"], r["stint_number"]) for r in d["tyre_degradation"]] == \
               [(s["driver"], s["stint_number"]) for s in d["stints"]], path.name
