"""Structured, deterministic persistence of analysis results to JSON.

This is the one place raw FastF1 Session/Laps objects get turned into
plain, JSON-serializable dicts for storage. It is pure assembly - every
number in the output comes from an existing saif1.analysis function; this
module adds no new analytical logic of its own.

Format decision (JSON, not SQLite/Parquet/a database): see README.md
"Persistence" section for the full reasoning. In short - the result is
naturally nested (session -> drivers -> stints/pace/exclusions), matches
JSON's shape directly, needs no schema migrations, is human-readable for a
public portfolio repo, and needs no new runtime dependency. SQLite is the
natural next step once there's real cross-race querying to justify it;
that need doesn't exist yet.

Raw FastF1 lap/telemetry data is never written here - only the outputs of
saif1.analysis functions (pace stats, stint summaries, exclusion counts,
etc). Raw data stays in the FastF1 cache (data/cache/), which this layer
never touches.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import fastf1
import pandas as pd
from fastf1.core import Session
from fastf1.exceptions import DataNotLoadedError

from saif1.analysis.pace import calculate_green_flag_pace, calculate_race_pace
from saif1.analysis.quality import (
    POLICY_DEFINITIONS,
    green_flag_laps,
    representative_race_pace_laps,
    summarize_exclusions_by_policy,
    summarize_track_conditions,
)
from saif1.analysis.race_control import extract_race_control_messages
from saif1.analysis.strategy import (
    build_gap_progression,
    build_position_progression,
    extract_pit_stops,
    extract_session_status,
    fastest_lap,
    position_changes,
)
from saif1.analysis.stints import extract_stints
from saif1.analysis.tyres import compound_performance, stint_degradation
from saif1.analysis.speed_traps import TRAP_COLUMNS, TRAP_KEYS, summarize_speed_traps
from saif1.analysis.weather import summarize_weather
from saif1.config import DEFAULT_RESULTS_DIR, KNOWN_TYRE_COMPOUNDS, SessionRequest, slugify
from saif1.exceptions import DriverNotFoundError

logger = logging.getLogger(__name__)

# schema_version: structural JSON shape. methodology_version: analytical
# logic/policy version. Bumped together here because both changed -
# lap_exclusions gained excluded_laps_detail (multi-label attribution),
# and compound validation/pit_stops/degradation logic changed.
#
# 1.2 / 1.6.0 (Milestone 3): two new top-level sections, position_progression
# and race_control_messages. No existing number's computation changed - the
# methodology version is bumped anyway so the aggregation layer's
# mixed-version refusal makes a partial regeneration impossible to load.
#
# schema 1.3 (Milestone 3 review): provenance.lap1_times_source records
# whether FastF1's Ergast fill of lap-1 lap times succeeded (see
# data/loader.py). No computation changed, so methodology stays 1.6.0.
#
# schema 1.4 / methodology 1.7.0 (Milestone 4 review): session_status,
# fastest_lap and gap_progression sections; drivers[] gained points,
# laps_completed and finish_time_s; pit_stops[] gained four tyre fields. New
# persisted content, so the methodology version is bumped and the aggregation
# layer refuses any half-regenerated mix.
#
# schema 1.5 / methodology 1.8.0 (session-level weather): a new top-level `weather`
# key (air/track temperature and humidity ranges, rain episodes, and a derived
# dry / wet / mixed classification - rule documented in analysis/weather.py).
# New derived classification, so the methodology version is bumped; every other
# number is computed exactly as under 1.7.0, which is why existing files could be
# BACKFILLED with only this key and the two version fields (scripts/
# backfill_weather.py) rather than regenerated.
#
# schema 1.6 / methodology 1.9.0 (speed traps): a new top-level `speed_traps` key -
# per-driver median and maximum speed at the four timing-line traps (I1, I2, FL and the
# headline ST) under the same lap policies as race_pace, with, per session and trap, a
# `feed_regime` (complete / deduplicated / mixed) and the raw counts it rests on, and,
# per driver, how many values FastF1 carried forward over omitted ones (see
# analysis/speed_traps.py). Existing files were BACKFILLED with only this key and the
# two version fields (scripts/backfill_speed_traps.py).
SCHEMA_VERSION = "1.6"
METHODOLOGY_VERSION = "1.9.0"

# If unrecognized-compound laps make up at least this fraction of either
# the whole session or a single driver's own laps, log a warning
# unprompted - the unrecognized_compound_laps field only helps a reader
# who thinks to check it; a significant miss must announce itself.
_SESSION_UNRECOGNIZED_COMPOUND_WARNING_THRESHOLD = 0.05
_DRIVER_UNRECOGNIZED_COMPOUND_WARNING_THRESHOLD = 0.20


def _to_int_or_none(value) -> int | None:
    return int(value) if pd.notna(value) else None


def _to_float_or_none(value) -> float | None:
    return float(value) if value is not None and pd.notna(value) else None


def _seconds_or_none(value) -> float | None:
    return float(value.total_seconds()) if value is not None and pd.notna(value) else None


def _build_provenance(request: SessionRequest, round_number: int, lap1_times_source: str) -> dict:
    return {
        "data_source": "FastF1",
        "fastf1_version": fastf1.__version__,
        "saif1_methodology_version": METHODOLOGY_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "session_identifier": f"{request.year}-{round_number:02d}-{request.session_type}",
        # "ergast" | "unavailable" | "not_applicable" (Sprints) | "unknown"
        # (a session that did not come through data.loader.load_session).
        "lap1_times_source": lap1_times_source,
    }


def weather_samples_from_frame(weather_data) -> list[dict]:
    """FastF1's weather DataFrame -> the plain sample dicts analysis.weather
    works on. Everything is converted to plain Python so that module needs no
    pandas; NaN becomes None (never a number). A missing or empty frame is an
    empty list - analysis.weather turns that into an explicit `available: false`."""
    if weather_data is None or len(weather_data) == 0:
        return []
    cols = set(weather_data.columns)

    def col(name):
        return weather_data[name].tolist() if name in cols else [None] * len(weather_data)

    times = [_seconds_or_none(t) for t in col("Time")]
    out = []
    for t, air, track, hum, rain in zip(times, col("AirTemp"), col("TrackTemp"), col("Humidity"), col("Rainfall")):
        out.append({
            "time_s": t, "air_temp_c": _to_float_or_none(air), "track_temp_c": _to_float_or_none(track),
            "humidity_pct": _to_float_or_none(hum), "rainfall": bool(rain) if rain is not None and not pd.isna(rain) else None,
        })
    return out


def build_weather(session: Session, session_status: list) -> dict:
    """The `weather` block for a loaded session. An unloaded or absent weather
    feed still yields the key (available: false + reason) - never omitted."""
    try:
        frame = session.weather_data
    except (AttributeError, DataNotLoadedError):
        frame = None
    return summarize_weather(weather_samples_from_frame(frame), session_status)


def _build_session_metadata(session: Session, request: SessionRequest) -> dict:
    event = session.event
    round_number = int(event["RoundNumber"])
    event_date = event.get("EventDate")
    return {
        "year": request.year,
        "event_name": event["EventName"],
        "round_number": round_number,
        "session_type": request.session_type,
        "location": event.get("Location", ""),
        "country": event.get("Country", ""),
        "event_date": event_date.date().isoformat() if pd.notna(event_date) else None,
        "session_date": session.date.isoformat() if pd.notna(session.date) else None,
    }, round_number


def _build_drivers(session: Session) -> list[dict]:
    """drivers[] schema - see README "Persisted result schema" for the
    FastF1 source field of each key. Missing GridPosition/Position are
    explicit `null`, never silently defaulted.
    """
    drivers = []
    for _, row in session.results.iterrows():
        drivers.append(
            {
                "driver": row.get("Abbreviation"),
                "driver_number": str(row.get("DriverNumber")),
                "full_name": row.get("FullName"),
                "team": row.get("TeamName"),
                "grid_position": _to_int_or_none(row.get("GridPosition")),
                "finish_position": _to_int_or_none(row.get("Position")),
                "status": row.get("Status"),
                # schema 1.4, from session.results: championship points scored
                # in this session, laps completed, and FastF1's own `Time`
                # column in seconds - the winner's total race time, and for
                # everyone else the gap behind the winner (null when FastF1
                # has none, e.g. a driver who did not finish).
                "points": _to_float_or_none(row.get("Points")),
                "laps_completed": _to_int_or_none(row.get("Laps")),
                "finish_time_s": _seconds_or_none(row.get("Time")),
            }
        )
    return drivers


def build_speed_traps(session: Session, driver_codes: list[str]) -> dict:
    """The `speed_traps` block for a loaded session. The lap set per policy is race_pace's
    (the policy's quality filter AND a recorded lap time). `session.speed_trap_raw` is the
    pre-fill feed captured by data.loader; a session without it gets regime "unknown" and
    null provenance counts, never a guessed zero."""
    laps = session.laps
    cols = ["DriverNumber", "LapNumber"] + [TRAP_COLUMNS[k] for k in TRAP_KEYS]
    final_rows = []
    for rec in laps[cols].itertuples(index=False):
        row = {"driver_number": str(rec[0]), "lap": int(rec[1])}
        for key, value in zip(TRAP_KEYS, rec[2:]):
            row[key] = None if value != value else float(value)
        final_rows.append(row)

    policy_laps = {}
    for name, filter_fn in (("representative_race_pace", representative_race_pace_laps), ("green_flag_pace", green_flag_laps)):
        kept = filter_fn(laps)
        kept = kept[kept["LapTime"].notna()]
        policy_laps[name] = {(str(n), int(l)) for n, l in zip(kept["DriverNumber"], kept["LapNumber"])}

    driver_of_number = {str(r["DriverNumber"]): r["Abbreviation"] for _, r in session.results.iterrows() if r["Abbreviation"]}
    return summarize_speed_traps(
        final_rows=final_rows,
        policy_laps=policy_laps,
        driver_codes=driver_codes,
        driver_of_number=driver_of_number,
        raw_rows=getattr(session, "speed_trap_raw", None),
    )


def _build_race_pace(laps, driver_codes: list[str]) -> dict:
    representative, green_flag = [], []
    for driver in driver_codes:
        try:
            representative.append(calculate_race_pace(laps, driver))
        except DriverNotFoundError:
            continue  # driver never completed a lap (e.g. did not start)
        try:
            green_flag.append(calculate_green_flag_pace(laps, driver))
        except DriverNotFoundError:
            continue
    return {"representative_race_pace": representative, "green_flag_pace": green_flag}


def _build_tyre_degradation(laps, stints: list[dict]) -> list[dict]:
    results = []
    for stint in stints:
        stint_laps = laps.pick_drivers([stint["driver"]])
        stint_laps = stint_laps[stint_laps["Stint"] == stint["stint_number"]]
        degradation = stint_degradation(stint_laps)
        results.append(
            {
                "driver": stint["driver"],
                "stint_number": stint["stint_number"],
                "compound": stint["compound"],
                "slope_s_per_lap": degradation["slope_s_per_lap"],
                "usable_laps": degradation["usable_laps"],
            }
        )
    return results


def _build_unrecognized_compound_summary(laps) -> dict:
    """Session-wide count of laps whose Compound value is present but not
    in KNOWN_TYRE_COMPOUNDS at all (e.g. the literal string "None",
    observed in real 2023 Canadian GP data) - genuinely missing (NaN)
    values are not counted here, and neither are FastF1's own legitimate
    "UNKNOWN"/"TEST-UNKNOWN" values (see config.normalize_compound). Never
    silently dropped from the output; if the rate is high enough to
    suggest a systemic problem rather than a one-off gap, logs a warning
    unprompted rather than relying on someone reading this field.
    """
    unrecognized = laps[laps["Compound"].notna() & ~laps["Compound"].isin(KNOWN_TYRE_COMPOUNDS)]

    by_driver: dict[str, list[int]] = {}
    for driver, group in unrecognized.groupby("Driver"):
        lap_numbers = sorted(int(n) for n in group["LapNumber"].dropna().tolist())
        if lap_numbers:
            by_driver[driver] = lap_numbers

    total_laps = len(laps)
    count = len(unrecognized)

    if total_laps and count / total_laps >= _SESSION_UNRECOGNIZED_COMPOUND_WARNING_THRESHOLD:
        logger.warning(
            "%d/%d laps (%.1f%%) in this session have an unrecognized Compound "
            "value - compound_performance and stint/pit-stop compound labeling "
            "may be significantly incomplete. Affected drivers: %s",
            count, total_laps, 100 * count / total_laps, sorted(by_driver.keys()),
        )
    for driver, lap_numbers in by_driver.items():
        driver_total = len(laps[laps["Driver"] == driver])
        if driver_total and len(lap_numbers) / driver_total >= _DRIVER_UNRECOGNIZED_COMPOUND_WARNING_THRESHOLD:
            logger.warning(
                "%s: %d/%d of their own laps (%.1f%%) have an unrecognized "
                "Compound value.",
                driver, len(lap_numbers), driver_total, 100 * len(lap_numbers) / driver_total,
            )

    return {"count": count, "by_driver": by_driver}


def _build_lap_exclusions(laps, driver_codes: list[str]) -> list[dict]:
    results = []
    for driver in driver_codes:
        driver_laps = laps.pick_drivers([driver])
        summary = summarize_exclusions_by_policy(driver_laps)
        results.append({"driver": driver, **summary})
    return results


def build_session_result(session: Session, request: SessionRequest) -> dict:
    """Assemble the full persisted-result dict for one session.

    Built for every driver present in session.results, independent of any
    display/CLI driver filter - this is meant to be a complete, reusable
    dataset for future consumers (API, frontend, agent), not just what one
    CLI invocation chose to print.

    Args:
        session: A loaded fastf1.core.Session (see data.loader.load_session).
        request: The SessionRequest that produced it (year/event/session_type).

    Returns:
        A JSON-serializable dict. See README.md "Persisted result schema"
        for the full shape.
    """
    laps = session.laps
    session_meta, round_number = _build_session_metadata(session, request)
    driver_codes = [d for d in session.results["Abbreviation"].tolist() if d]

    stints = extract_stints(laps)
    drivers = _build_drivers(session)
    session_status = extract_session_status(getattr(session, "session_status", None))

    return {
        "schema_version": SCHEMA_VERSION,
        "provenance": _build_provenance(
            request, round_number, getattr(session, "lap1_times_source", "unknown")
        ),
        "session": session_meta,
        "drivers": drivers,
        "race_pace": _build_race_pace(laps, driver_codes),
        "stints": stints,
        "tyre_degradation": _build_tyre_degradation(laps, stints),
        "compound_performance": compound_performance(laps),
        "pit_stops": extract_pit_stops(laps),
        "position_changes": position_changes(session),
        "position_progression": build_position_progression(laps, driver_codes),
        "gap_progression": build_gap_progression(laps, driver_codes),
        "session_status": session_status,
        "fastest_lap": fastest_lap(laps),
        "race_control_messages": extract_race_control_messages(session.race_control_messages, drivers),
        "lap_exclusions": _build_lap_exclusions(laps, driver_codes),
        "track_conditions": summarize_track_conditions(laps),
        "weather": build_weather(session, session_status),
        "speed_traps": build_speed_traps(session, driver_codes),
        "unrecognized_compound_laps": _build_unrecognized_compound_summary(laps),
        "quality_policy_definitions": dict(POLICY_DEFINITIONS),
    }


def result_filename(result: dict) -> str:
    session_meta = result["session"]
    slug = slugify(session_meta["event_name"])
    return (
        f"{session_meta['year']}_{session_meta['round_number']:02d}_"
        f"{slug}_{session_meta['session_type']}.json"
    )


def save_result(result: dict, output_dir: Path = DEFAULT_RESULTS_DIR) -> Path:
    """Write `result` to a deterministically-named JSON file under
    `output_dir`, overwriting any existing file for the same session (see
    README for why regeneration overwrites in place rather than
    versioning filenames).

    `allow_nan=False` is deliberate: Python's `json` module otherwise
    writes a bare `NaN` token for a float NaN, which is invalid per strict
    RFC 8259 JSON (Python allows it as a non-standard extension, but a
    browser's `JSON.parse` - directly relevant to the planned frontend/API
    - rejects it outright). If a value that should have been explicitly
    normalized to `None` upstream (see the audit in the Phase 1.5 review
    report) ever reaches this call as a raw NaN instead, this raises
    `ValueError` immediately, at the moment the bad value appears, rather
    than silently writing a corrupt file that only breaks later, in a
    different program, long after the run that produced it.

    Returns:
        The path written to.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    path = output_dir / result_filename(result)
    path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    logger.info("Saved persisted result to %s", path)
    return path
