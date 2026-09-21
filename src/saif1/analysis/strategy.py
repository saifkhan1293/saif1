"""Strategy analysis: pit stops and position changes."""

from __future__ import annotations

import logging

import pandas as pd
from fastf1.core import Laps, Session

from saif1.config import normalize_compound
from saif1.exceptions import DriverNotFoundError

logger = logging.getLogger(__name__)


def _tyre_fields(lap_row) -> tuple[int | None, bool | None]:
    """(TyreLife, FreshTyre) of one lap row as plain int/bool, None when absent."""
    life = lap_row.get("TyreLife")
    fresh = lap_row.get("FreshTyre")
    return (
        int(life) if life is not None and pd.notna(life) else None,
        bool(fresh) if fresh is not None and pd.notna(fresh) else None,
    )


def extract_pit_stops(laps: Laps) -> list[dict]:
    """Extract pit stops from lap data.

    A pit stop is identified by a lap with a non-null PitInTime, matched
    to the same driver's next lap (by LapNumber) with a non-null
    PitOutTime.

    Note: `pit_lane_time_s` measures time from crossing the pit entry line
    to crossing the pit exit line (PitOutTime - PitInTime). This includes
    pit lane travel time, not just the stationary "box" time - FastF1's
    basic timing data does not expose stationary time separately. Treat it
    as an approximation of total time lost, not a precise stop duration.

    `compound_before`/`compound_after` are validated via
    config.normalize_compound: a real compound name, "UNKNOWN" (FastF1
    itself doesn't know, or the value was missing), "UNRECOGNIZED" (a
    non-null value present but not in FastF1's known vocabulary - e.g.
    corrupted data), or None only when there's no next/out lap at all to
    read a compound from.

    Returns:
        List of dicts ordered by driver then lap:
        {
            "driver": str,
            "in_lap": int,
            "compound_before": str | None,
            "compound_after": str | None,
            "pit_lane_time_s": float | None,
            "tyre_life_in_lap": int | None,   # laps on the set being removed, at the in-lap
            "fresh_before": bool | None,      # was that set new when fitted
            "tyre_life_out_lap": int | None,  # laps on the set just fitted, at the out-lap
            "fresh_after": bool | None,       # is that set new
        }

    The four tyre fields are FastF1's `TyreLife` (laps on the set, counting
    any used before the session) and `FreshTyre`, read at the in-lap and at
    the out-lap; None where FastF1 has no value or there is no out-lap.
    """
    pit_stops: list[dict] = []
    in_laps = laps[laps["PitInTime"].notna()].sort_values(["Driver", "LapNumber"])

    for _, in_lap in in_laps.iterrows():
        driver = in_lap["Driver"]
        driver_laps = laps[laps["Driver"] == driver].sort_values("LapNumber")
        next_laps = driver_laps[driver_laps["LapNumber"] > in_lap["LapNumber"]]
        out_lap = next_laps.iloc[0] if not next_laps.empty else None

        pit_lane_time_s = None
        compound_after = None
        if out_lap is not None:
            tyre_life_out, fresh_after = _tyre_fields(out_lap)
        else:
            tyre_life_out, fresh_after = None, None
        tyre_life_in, fresh_before = _tyre_fields(in_lap)
        if out_lap is not None and pd.notna(out_lap.get("PitOutTime")):
            pit_lane_time_s = (out_lap["PitOutTime"] - in_lap["PitInTime"]).total_seconds()
            compound_after = normalize_compound(out_lap.get("Compound"))

        pit_stops.append(
            {
                "driver": driver,
                "in_lap": int(in_lap["LapNumber"]),
                "compound_before": normalize_compound(in_lap.get("Compound")),
                "compound_after": compound_after,
                "pit_lane_time_s": pit_lane_time_s,
                "tyre_life_in_lap": tyre_life_in,
                "fresh_before": fresh_before,
                "tyre_life_out_lap": tyre_life_out,
                "fresh_after": fresh_after,
            }
        )

    return pit_stops


def position_changes(session: Session) -> list[dict]:
    """Calculate grid-to-finish position changes for every driver.

    Uses session.results (official classification), not lap-by-lap
    Position data, since grid/finish position is the standard definition
    of "positions gained or lost" in F1.

    Returns:
        List of dicts sorted by positions gained, most gained first:
        {
            "driver": str,
            "start_position": int | None,
            "finish_position": int | None,
            "positions_gained": int | None,  # positive = gained places
            "status": str,
        }
    """
    results = session.results
    changes: list[dict] = []

    for _, row in results.iterrows():
        grid = row.get("GridPosition")
        finish = row.get("Position")

        gained = None
        if pd.notna(grid) and pd.notna(finish):
            gained = int(grid) - int(finish)

        changes.append(
            {
                "driver": row.get("Abbreviation"),
                "start_position": int(grid) if pd.notna(grid) else None,
                "finish_position": int(finish) if pd.notna(finish) else None,
                "positions_gained": gained,
                "status": row.get("Status"),
            }
        )

    changes.sort(key=lambda c: (c["positions_gained"] is None, -(c["positions_gained"] or 0)))
    return changes


def position_progression(laps: Laps, driver: str) -> list[dict]:
    """Lap-by-lap track position for one driver across the session.

    Returns:
        List of {"lap": int, "position": int | None}, ordered by lap.

    Raises:
        DriverNotFoundError: If the driver has no laps in the session.
    """
    driver_laps = laps.pick_drivers([driver]).sort_values("LapNumber")
    if driver_laps.empty:
        raise DriverNotFoundError(f"No lap data found for driver '{driver}'.")

    return [
        {
            "lap": int(row["LapNumber"]),
            "position": int(row["Position"]) if pd.notna(row["Position"]) else None,
        }
        for _, row in driver_laps.iterrows()
    ]


def build_position_progression(laps: Laps, driver_codes: list[str]) -> list[dict]:
    """Every driver's lap-by-lap position in the compact persisted form.

    One `position_progression` call per driver, stored as an array indexed
    from `first_lap` instead of one {lap, position} object per lap: the
    object form measured +1.64 MB across the 33 persisted sessions, this one
    +0.36 MB. A lap the driver has no row for inside their own range is
    None (never observed in the 33 persisted sessions - every driver's laps
    were contiguous - but it must not shift every later index if it happens).

    Returns:
        List of {"driver": str, "first_lap": int, "positions": [int | None]}
        in `driver_codes` order; `positions[i]` is the position on lap
        `first_lap + i`. Drivers with no laps at all are omitted.
    """
    progression: list[dict] = []
    for driver in driver_codes:
        try:
            per_lap = position_progression(laps, driver)
        except DriverNotFoundError:
            continue  # never completed a lap (e.g. did not start)
        by_lap = {entry["lap"]: entry["position"] for entry in per_lap}
        first_lap, last_lap = min(by_lap), max(by_lap)
        progression.append(
            {
                "driver": driver,
                "first_lap": first_lap,
                "positions": [by_lap.get(lap) for lap in range(first_lap, last_lap + 1)],
            }
        )
    return progression


def _seconds(delta) -> float | None:
    return None if pd.isna(delta) else float(delta.total_seconds())


def build_gap_progression(laps: Laps, driver_codes: list[str]) -> list[dict]:
    """Per-lap time gaps, from PUBLIC lap data only (the lap-end `Time` and
    `Position` columns of session.laps) - never the raw timing stream in
    `fastf1.api`, which FastF1 has said will become private.

    For a driver on lap n at position p:
      gap_ahead_s  = Time(lap n) - Time(lap n) of the driver at position p-1
      gap_leader_s = Time(lap n) - Time(lap n) of the driver at position 1
    i.e. how many seconds after the car ahead / the leader this driver
    completed the same lap. Both are None when:
      - there is no such car (the leader has no car ahead; gap_leader_s is
        0.0 for the leader itself),
      - either lap-end Time or Position is missing,
      - either car's lap n carries a red-flag track status (a stoppage sits
        inside the lap, so a difference of lap-end wall-clock times is
        meaningless - it read 909.9 s where the stream said 1.5 s), or
      - the driver is a lap or more behind that car: the driver completes lap
        n AFTER the car ahead has already completed lap n+1. A lapped car's
        "gap" would otherwise be a lap-time-sized artefact; FastF1's timing
        stream reports these as "1L" rather than a number, and so does this
        (as None). On the final lap of the car ahead (no lap n+1) nothing can
        be tested and the difference is reported.

    Checked against the raw timing stream (IntervalToPositionAhead /
    GapToLeader) - see docs/agent_tools.md "Per-lap gaps: how they were
    verified".

    Returns:
        List of {"driver", "first_lap", "gap_ahead_s": [float | None],
        "gap_leader_s": [float | None]} in `driver_codes` order, index-aligned
        with `position_progression` (same first_lap, same length); gaps are
        rounded to 3 decimals. Drivers with no laps are omitted.
    """
    has_status = "TrackStatus" in laps.columns
    frame = laps[["Driver", "LapNumber", "Time", "Position"] + (["TrackStatus"] if has_status else [])].copy()
    frame["lap"] = frame["LapNumber"].astype("Int64")
    red: set[tuple[str, int]] = set()
    time_s: dict[tuple[str, int], float] = {}
    position: dict[tuple[str, int], int] = {}
    by_position: dict[tuple[int, int], str] = {}
    for row in frame.itertuples(index=False):
        if pd.isna(row.lap):
            continue
        lap = int(row.lap)
        if has_status and isinstance(row.TrackStatus, str) and "5" in row.TrackStatus:
            red.add((row.Driver, lap))
        seconds = _seconds(row.Time) if not pd.isna(row.Time) else None
        if seconds is not None:
            time_s[(row.Driver, lap)] = seconds
        if not pd.isna(row.Position) and seconds is not None:
            position[(row.Driver, lap)] = int(row.Position)
            by_position[(lap, int(row.Position))] = row.Driver

    def gap(driver: str, lap: int, other: str | None) -> float | None:
        if other is None or (driver, lap) not in time_s or (other, lap) not in time_s:
            return None
        if (driver, lap) in red or (other, lap) in red:
            return None
        mine, theirs = time_s[(driver, lap)], time_s[(other, lap)]
        next_theirs = time_s.get((other, lap + 1))
        if next_theirs is not None and mine > next_theirs:
            return None  # a lap or more behind that car
        return round(mine - theirs, 3)

    lap_range: dict[str, tuple[int, int]] = {}
    for row in frame.itertuples(index=False):
        if pd.isna(row.lap):
            continue
        lap = int(row.lap)
        low, high = lap_range.get(row.Driver, (lap, lap))
        lap_range[row.Driver] = (min(low, lap), max(high, lap))

    progression: list[dict] = []
    for driver in driver_codes:
        if driver not in lap_range:
            continue  # no laps at all - omitted exactly as in position_progression
        first, last = lap_range[driver]  # the SAME range build_position_progression uses
        ahead_gaps: list[float | None] = []
        leader_gaps: list[float | None] = []
        for lap in range(first, last + 1):
            pos = position.get((driver, lap))
            if pos is None:
                ahead_gaps.append(None)
                leader_gaps.append(None)
                continue
            ahead_gaps.append(gap(driver, lap, by_position.get((lap, pos - 1))) if pos > 1 else None)
            leader_gaps.append(0.0 if pos == 1 else gap(driver, lap, by_position.get((lap, 1))))
        progression.append({"driver": driver, "first_lap": first, "gap_ahead_s": ahead_gaps, "gap_leader_s": leader_gaps})
    return progression


def fastest_lap(laps: Laps) -> dict | None:
    """The session's fastest lap: the smallest LapTime among laps that are not
    deleted (a deleted lap does not count), or None if there is none.

    Returns {"driver", "lap_number", "lap_time_s"}.
    """
    timed = laps[laps["LapTime"].notna()]
    if "Deleted" in timed.columns:
        timed = timed[timed["Deleted"].fillna(False).astype(bool) == False]  # noqa: E712
    if timed.empty:
        return None
    best = timed.loc[timed["LapTime"].idxmin()]
    return {
        "driver": best["Driver"],
        "lap_number": int(best["LapNumber"]),
        "lap_time_s": float(best["LapTime"].total_seconds()),
    }


def extract_session_status(session_status: pd.DataFrame | None) -> list[dict]:
    """FastF1's session-status timeline as records: {"time_s", "status"} with
    `time_s` the seconds since session start. Status values seen: Inactive,
    Started, Aborted (a stoppage - a red flag), Finished, Finalised, Ends.
    """
    if session_status is None or len(session_status) == 0:
        return []
    return [
        {"time_s": float(row.Time.total_seconds()), "status": str(row.Status)}
        for row in session_status.itertuples(index=False)
    ]
