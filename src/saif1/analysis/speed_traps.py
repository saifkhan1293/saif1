"""Speed traps: how fast each driver was at the four timing-line speed traps
(I1, I2, the finish line FL, and the main trap ST), per driver, under the same
lap-quality policies as race pace. Pure Python, standard library only - no
pandas, no fastf1 - so persistence, the backfill script and the tests share it.
The conversion from FastF1's laps to the plain records used here lives in
persistence.py; the capture of the pre-fill feed lives in data/speed_trap_capture.py.

WHY THIS EXISTS: a lap time says how fast a lap was, not where the time came
from. Two drivers with near-identical median lap times and a 15 km/h gap at the
main trap differ in straight-line speed, and that is invisible in every other
number the corpus holds. These speeds are new information (unlike converting a
lap time to km/h, which is a monotonic transform of it).

THE PROPERTY THAT MAKES THIS HARDER THAN WEATHER - THE FORWARD-FILL.
FastF1 (core.Session._load_laps_data, "fix missing speed trap values ... #775")
forward-fills SpeedI1, SpeedI2 and SpeedST per driver - and SpeedFL except on
pit-in laps - for every lap that is neither FastF1-generated nor under a red
flag. It does this in place and leaves no marker. Its stated reason is that the
timing feed skips over consecutive EQUAL values, so a missing value means "same
as the previous one".

That is a testable claim, and it was tested (37 persisted sessions, 39,899
laps, FastF1 3.8.3): if the feed drops repeats, a session in which values are
missing should NEVER contain two equal adjacent raw values (they would have been
dropped). For SpeedST that held without exception - 0 equal adjacent pairs in
12,373 across the 15 sessions that have gaps, against 16.4% equal pairs in the
22 sessions that have none. For SpeedI1 it held almost everywhere (55 equal
pairs in 28,601) but not everywhere. So the fill is vouched for per session and
per trap, never assumed - see FEED REGIME below.

WHAT IS PERSISTED AND WHY IT IS HONEST.
  - Statistics are over the FILLED series (what FastF1 hands out). Under the
    de-duplication the evidence supports, a carried-forward value is a genuine
    measurement of that driver at that trap; only the lap it is attributed to
    is inferred. Using measured values only would drop exactly the repeats and
    bias the median and maximum.
  - Per driver and trap: `laps` (laps with a value), `carried_forward` (how many
    of those the fill supplied), median and maximum.
  - Per session and trap: `feed_regime` with the raw counts beside it:
        complete      no gaps in the raw feed (nothing was filled)
        deduplicated  gaps exist AND exactly 0 equal adjacent raw pairs
        mixed         gaps exist AND at least 1 equal adjacent raw pair
    There is no threshold: `mixed` means a gap AND an equal pair both exist,
    which is a fact, not a cutoff. A session containing one equal pair has not
    earned `deduplicated`. `gap_count` is the number of laps whose value the
    fill supplied; `equal_adjacent_pairs` counts consecutive laps of one driver
    whose two RAW values are both present and equal.
  - A genuine null stays null: red-flag laps and FastF1-generated laps are never
    filled, SpeedFL is not filled on pit-in laps, and a first lap with no prior
    value has nothing to carry.

THE LAP SET IS race_pace's. A lap counts for a policy exactly when race pace
counts it (the policy's quality filter AND a recorded lap time), so `policy_laps`
equals that policy's `usable_laps` in `race_pace` for every driver.

KNOWN LIMITATION (recorded, not measured): the feed can deliver a trap value a
few seconds late. FastF1 (_api._extended_timing_data) attributes a value arriving
within 5 seconds of a lap start to the PREVIOUS lap for I1, I2 and FL, and does
not apply that offset to ST at all. This affects which lap a value is attributed
to - it matters for any per-lap use of these speeds and barely at all for the
per-driver medians and maxima persisted here. How often a value lands on the
wrong lap has not been measured.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Optional

from saif1.exceptions import SpeedTrapAssumptionError

# (persisted key, FastF1 column, what it is). ST first: it is the headline.
TRAPS = (
    ("st", "SpeedST", "main speed trap (usually the longest straight)"),
    ("i1", "SpeedI1", "intermediate speed trap 1"),
    ("i2", "SpeedI2", "intermediate speed trap 2"),
    ("fl", "SpeedFL", "speed at the finish line"),
)
TRAP_KEYS = tuple(k for k, _, _ in TRAPS)
TRAP_COLUMNS = {k: c for k, c, _ in TRAPS}

REGIME_COMPLETE = "complete"
REGIME_DEDUPLICATED = "deduplicated"
REGIME_MIXED = "mixed"
REGIME_UNKNOWN = "unknown"   # a session that did not come through the loader's capture

# FastF1's lap-timing columns the capture must contain, or it refuses to guess.
RAW_REQUIRED_COLUMNS = ("Driver", "NumberOfLaps") + tuple(TRAP_COLUMNS.values())


def feed_regime(gap_count: int, equal_adjacent_pairs: int) -> str:
    """The regime from the two raw counts - no threshold anywhere."""
    if gap_count == 0:
        return REGIME_COMPLETE
    return REGIME_DEDUPLICATED if equal_adjacent_pairs == 0 else REGIME_MIXED


def _clean(value: Any) -> Optional[float]:
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) else value


def reconcile(raw_rows: list[dict], final_rows: list[dict]) -> dict:
    """Compare the PRE-fill feed with FastF1's final laps, per driver and trap.

    raw_rows / final_rows: dicts with "driver_number", "lap" and one key per trap
    ("st", "i1", "i2", "fl"; a missing value is None or NaN). final_rows holds every
    lap FastF1 returned; raw_rows only the laps the feed produced.

    Returns {"carried": {trap: {(driver_number, lap), ...}},
             "gap_count": {trap: int}, "equal_adjacent_pairs": {trap: int}}.

    Raises SpeedTrapAssumptionError if FastF1 did anything other than a plain
    forward-fill - a measured value that changed, or a filled value that is not the
    driver's last measured one. The fill is what this module's honesty rests on; if it
    has stopped being that, persisting provenance derived from it would be wrong.
    """
    raw = {(r["driver_number"], int(r["lap"])): r for r in raw_rows}
    by_driver: dict[str, list[dict]] = {}
    for row in final_rows:
        by_driver.setdefault(row["driver_number"], []).append(row)

    carried = {k: set() for k in TRAP_KEYS}
    gaps = {k: 0 for k in TRAP_KEYS}
    equal_pairs = {k: 0 for k in TRAP_KEYS}

    for driver, rows in by_driver.items():
        rows = sorted(rows, key=lambda r: int(r["lap"]))
        for key in TRAP_KEYS:
            last_raw: Optional[float] = None
            prev_lap: Optional[int] = None
            prev_raw: Optional[float] = None
            for row in rows:
                lap = int(row["lap"])
                final = _clean(row.get(key))
                r = raw.get((driver, lap))
                measured = _clean(r.get(key)) if r is not None else None
                if measured is not None:
                    if final != measured:
                        raise SpeedTrapAssumptionError(
                            f"driver {driver} lap {lap} {TRAP_COLUMNS[key]}: the feed measured {measured} but the "
                            f"loaded lap holds {final}. FastF1 is changing measured values, not only filling gaps."
                        )
                    if prev_lap == lap - 1 and prev_raw is not None and measured == prev_raw:
                        equal_pairs[key] += 1
                    last_raw = measured
                elif final is not None:
                    if last_raw is None or final != last_raw:
                        raise SpeedTrapAssumptionError(
                            f"driver {driver} lap {lap} {TRAP_COLUMNS[key]}: the loaded lap holds {final} with no "
                            f"measured value in the feed, and it is not the driver's last measured value "
                            f"({last_raw}). FastF1 is no longer doing a plain forward-fill."
                        )
                    carried[key].add((driver, lap))
                    gaps[key] += 1
                prev_lap, prev_raw = lap, measured
    return {"carried": carried, "gap_count": gaps, "equal_adjacent_pairs": equal_pairs}


def trap_stats(values: list[float], carried_flags: Optional[list[bool]]) -> dict:
    """median / max over the laps that have a value, with the provenance count.
    `carried_flags` is None when the pre-fill feed was not captured (count unknown)."""
    if not values:
        return {"laps": 0, "carried_forward": 0 if carried_flags is not None else None, "median_kmh": None, "max_kmh": None}
    return {
        "laps": len(values),
        "carried_forward": sum(carried_flags) if carried_flags is not None else None,
        "median_kmh": float(statistics.median(values)),
        "max_kmh": float(max(values)),
    }


DEFINITIONS = {
    "traps": {k: desc for k, _, desc in TRAPS},
    "statistics": "median_kmh and max_kmh over the laps that have a value, from the series FastF1 hands out "
                  "(measured values plus values it carried forward over omitted ones).",
    "carried_forward": "how many of `laps` were supplied by FastF1's forward-fill rather than measured on that lap. "
                       "Under a deduplicated feed a carried-forward value is a real measurement of that driver "
                       "at that trap; only the lap it is attributed to is inferred.",
    "feed_regime": {
        REGIME_COMPLETE: "no gaps in the raw feed for this trap: nothing was filled",
        REGIME_DEDUPLICATED: "gaps exist and there are exactly 0 equal adjacent raw pairs: consistent with a feed that "
                             "omits repeated values, so the fill is vouched for",
        REGIME_MIXED: "gaps exist and at least 1 equal adjacent raw pair exists: the feed does not strictly omit "
                      "repeats, so the fill cannot be vouched for",
        REGIME_UNKNOWN: "the pre-fill feed was not captured (session did not come through data.loader)",
    },
    "gap_count": "laps whose value FastF1 supplied by forward-fill, all drivers",
    "equal_adjacent_pairs": "consecutive laps of one driver whose two RAW values are both present and equal, all drivers",
    "policy_laps": "laps counted for the policy: the policy's quality filter and a recorded lap time; equals "
                   "that policy's usable_laps in race_pace",
    "known_limitation": "the feed can deliver a trap value a few seconds late; FastF1 attributes a value arriving "
                        "within 5 s of a lap start to the previous lap for I1, I2 and FL and applies no such offset "
                        "to ST. This affects which lap a value is attributed to, not the per-driver medians and "
                        "maxima here. Its frequency has not been measured.",
}


def summarize_speed_traps(
    *,
    final_rows: list[dict],
    policy_laps: dict[str, set],
    driver_codes: list[str],
    driver_of_number: dict[str, str],
    raw_rows: Optional[list[dict]],
) -> dict:
    """The persisted `speed_traps` block.

    final_rows:   every lap FastF1 returned ("driver_number", "lap", trap keys).
    policy_laps:  policy name -> set of (driver_number, lap) the policy counts.
    driver_codes: the drivers, in persisted order.
    driver_of_number: driver_number -> three-letter code.
    raw_rows:     the pre-fill feed, or None when it was not captured (regime "unknown",
                  counts null - never a guessed zero).
    """
    if raw_rows is None:
        rec = None
        regimes = {k: {"regime": REGIME_UNKNOWN, "gap_count": None, "equal_adjacent_pairs": None} for k in TRAP_KEYS}
    else:
        rec = reconcile(raw_rows, final_rows)
        regimes = {
            k: {
                "regime": feed_regime(rec["gap_count"][k], rec["equal_adjacent_pairs"][k]),
                "gap_count": rec["gap_count"][k],
                "equal_adjacent_pairs": rec["equal_adjacent_pairs"][k],
            }
            for k in TRAP_KEYS
        }

    by_number = {(r["driver_number"], int(r["lap"])): r for r in final_rows}
    number_of = {code: num for num, code in driver_of_number.items()}
    policies = []
    for policy, kept in policy_laps.items():
        drivers = []
        for code in driver_codes:
            num = number_of.get(code)
            laps = sorted(lap for (n, lap) in kept if n == num) if num is not None else []
            if num is None or not any(n == num for (n, _) in by_number):
                continue   # a driver with no laps at all (did not start): same rule as race_pace
            entry: dict[str, Any] = {"driver": code, "policy_laps": len(laps)}
            for key in TRAP_KEYS:
                values, flags = [], []
                for lap in laps:
                    v = _clean(by_number[(num, lap)].get(key))
                    if v is not None:
                        values.append(v)
                        flags.append((num, lap) in rec["carried"][key] if rec is not None else False)
                entry[key] = trap_stats(values, flags if rec is not None else None)
            drivers.append(entry)
        policies.append({"policy": policy, "drivers": drivers})

    return {
        "available": bool(final_rows),
        "unavailable_reason": None if final_rows else "no laps",
        "feed_regime": regimes,
        "policies": policies,
        "definitions": DEFINITIONS,
    }
