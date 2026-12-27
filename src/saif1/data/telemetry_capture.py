"""Plain per-lap telemetry arrays from a loaded FastF1 session - the ONLY place the minisector feature touches FastF1.

analysis/minisectors.py takes the dicts built here and imports neither FastF1 nor pandas. FastF1's offline mode reads
data that is missing from the cache back as EMPTY rather than raising, so this refuses a session whose car or position
telemetry is empty: an empty read must never become "no laps with telemetry" and then a persisted profile file.
"""

from __future__ import annotations

from saif1.exceptions import TelemetryNotCached

MIN_SAMPLES = 50                     # a lap with fewer telemetry samples cannot be aligned

# A session whose position telemetry downloaded only partially reads back as laps WITHOUT telemetry rather than as an
# error, so the share of such laps is the only signal that the feed is short. Measured over the 18 derived sessions
# (2024 China, 2025 Monaco, and sixteen 2026 races): every one has laps_without_telemetry == 0. Monaco 2026, whose
# position_data.ff1pkl came down at 9.8 MB against 39.6 MB for the same race in 2025, has 1289 of 1415 - a share of
# 0.911. The gap between 0.0 and 0.911 is the whole range, so any threshold in it gives the same verdict; 0.05 is
# chosen to read as "essentially every lap has telemetry". If a session ever lands between, re-measure rather than
# nudging this number: a partial feed that derives anyway is the failure this guards against.
MAX_LAPS_WITHOUT_TELEMETRY = 0.05


def require_telemetry(session) -> dict:
    """Row counts of the loaded car and position telemetry; raises TelemetryNotCached if either is empty or missing."""
    try:
        car = int(sum(len(df) for df in session.car_data.values()))
        pos = int(sum(len(df) for df in session.pos_data.values()))
    except Exception as exc:  # noqa: BLE001 - FastF1 raises a DataNotLoadedError subclass when telemetry was not loaded
        raise TelemetryNotCached(f"raw telemetry is not loaded for this session ({type(exc).__name__}: {exc})") from exc
    if car == 0 or pos == 0:
        raise TelemetryNotCached(f"raw telemetry reads back empty (car rows {car}, position rows {pos}); it is not in the cache. "
                                 "Fetching it needs an interactive sign-in (scripts/fetch_session.py --telemetry).")
    return {"car_rows": car, "position_rows": pos}


def require_telemetry_coverage(counts: dict) -> dict:
    """The per-lap counts from laps_from_session; raises TelemetryNotCached if too many timed laps have no telemetry.

    require_telemetry catches a feed that is wholly absent. This catches one that is SHORT: a truncated download leaves
    most laps without samples, and the few that survive are enough to derive a profile from. Such a profile validates,
    calibrates and renders - it is simply built on a fraction of the race, and nothing downstream says so. Refusing here
    keeps a partial feed from becoming a persisted file, which is the same rule the module docstring states for an empty
    one. It never deletes or re-fetches anything: the caller is told to fetch the session again.
    """
    timed = int(counts.get("laps_timed") or 0)
    without = int(counts.get("laps_without_telemetry") or 0)
    if timed and (without / timed) > MAX_LAPS_WITHOUT_TELEMETRY:
        raise TelemetryNotCached(
            f"{without} of {timed} timed laps have no telemetry ({without / timed:.1%}); the cached feed for this "
            f"session is incomplete, so a profile derived from it would cover only part of the race. Fetch the session "
            f"again (scripts/fetch_session.py --telemetry), which needs an interactive sign-in."
        )
    return counts


def laps_from_session(session) -> tuple[list[dict], dict]:
    """(laps, counts): one dict per timed lap with telemetry - driver, lap, lap_time_s, stint, compound, tyre_life,
    track_status, the pit/accurate/deleted flags, and the sample arrays t (s from lap start), d (m), x, y, thr (percent)."""
    if "Deleted" not in session.laps.columns:
        raise TelemetryNotCached("the session was loaded without race-control messages, so deleted laps are not marked; load it with messages=True")
    laps, seen, without = [], 0, 0
    for _, lap in session.laps.iterlaps():
        if lap["LapTime"] is None or lap["LapTime"] != lap["LapTime"]:
            continue
        seen += 1
        try:
            tel = lap.get_telemetry()
        except Exception:  # noqa: BLE001 - FastF1 raises varied errors for a lap it cannot merge; the lap is simply not derived
            without += 1
            continue
        if len(tel) < MIN_SAMPLES:
            without += 1
            continue
        tyre = lap["TyreLife"]
        laps.append({
            "driver": str(lap["Driver"]), "lap": int(lap["LapNumber"]), "lap_time_s": float(lap["LapTime"].total_seconds()),
            "stint": None if lap["Stint"] != lap["Stint"] else int(lap["Stint"]), "compound": lap["Compound"],
            "tyre_life": None if tyre != tyre else float(tyre), "track_status": str(lap["TrackStatus"] or ""),
            "pit_in": lap["PitInTime"] == lap["PitInTime"], "pit_out": lap["PitOutTime"] == lap["PitOutTime"],
            "accurate": bool(lap["IsAccurate"]), "deleted": bool(lap.get("Deleted", False)),
            "t": tel["Time"].dt.total_seconds().to_numpy(), "d": tel["Distance"].to_numpy(dtype=float),
            "x": tel["X"].to_numpy(dtype=float), "y": tel["Y"].to_numpy(dtype=float), "thr": tel["Throttle"].to_numpy(dtype=float),
        })
    return laps, {"laps_timed": seen, "laps_without_telemetry": without}
