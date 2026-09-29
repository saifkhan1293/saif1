"""Driver-vs-driver comparison for ONE persisted session. Pure Python, standard
library only (same import discipline as saif1.standings and saif1.api): every
number is read from, or a plain subtraction of, values already in the persisted
session file. Nothing is recomputed from laps.

WHY THIS DOES NOT CALL analysis.pace.compare_driver_pace: that function takes a
FastF1 Laps object and recomputes both drivers' statistics from raw laps, so it
needs fastf1/pandas and a live session load - neither belongs in the persisted-
only API path. What it computes, though, is exactly a subtraction of two
persisted per-driver statistics (median_lap_time_s, mean_lap_time_s under the
`representative_race_pace` policy), so this module does that subtraction on the
persisted values and keeps the same sign convention: a POSITIVE difference means
driver A was SLOWER than driver B. The two are held together by
tests/test_comparison.py::test_persisted_comparison_agrees_with_compare_driver_pace_on_the_same_laps,
which runs both on the same laps and fails if they drift; this module is the
authoritative one for persisted data (compare_driver_pace is for code holding
live FastF1 laps - see its docstring). The real Bahrain 2024 figure is also pinned.

THE CAVEAT IS PART OF THE ANSWER. Race pace reflects driver pace AND track
position, and the two cannot be separated from this data. A teammate comparison
at least holds the car constant; an arbitrary pair does not, so the same
numbers mean different things. Which caveat applies is a methodological
judgement, made here from `same_team` and returned as text - never left to a
client to decide.

Refusals reuse the existing vocabulary (saif1.agent.tools.NO_DATA_REASONS):
session_not_persisted, driver_not_in_session, driver_did_not_run. A driver who
ran but has NO usable laps under a policy is not a refusal - the session is
comparable in every other respect - so that policy's difference is returned as
null with an explicit `not_computable` reason instead of a number.
"""

from __future__ import annotations

from typing import Any, Optional

from saif1.classification import classify_driver

PRIMARY_POLICY = "representative_race_pace"
POLICIES = ("representative_race_pace", "green_flag_pace")

CAVEAT_SAME_TEAM = (
    "Same team, same car: the gap reflects driver pace AND track position, which this method cannot separate. "
    "Traffic, tyre strategy and stint timing all move a driver's median lap time, so read the difference as a "
    "description of this session, not as a verdict on which driver is faster."
)
CAVEAT_DIFFERENT_TEAM = (
    "Different teams, different cars: this is a comparison of session OUTCOMES, NOT of driver performance. "
    "The gap mixes car performance, driver pace, strategy and track position, and this method cannot separate them."
)

REFUSAL_REASONS = ("session_not_persisted", "driver_not_in_session", "driver_did_not_run")


class ComparisonRefused(Exception):
    """The comparison has no answer for this request. `reason` is one of
    REFUSAL_REASONS; `driver` names the driver responsible, if any."""

    def __init__(self, reason: str, driver: Optional[str] = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.driver = driver


def _row(rows: list, driver: str) -> Optional[dict]:
    return next((r for r in rows if isinstance(r, dict) and r.get("driver") == driver), None)


def _r(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 4)


def _sub(a: Optional[float], b: Optional[float]) -> Optional[float]:
    return None if a is None or b is None else _r(a - b)


def _faster(diff: Optional[float], a: str, b: str) -> Optional[str]:
    """Who was faster given `diff` = A minus B (a lower lap time is faster)."""
    if diff is None:
        return None
    return "level" if diff == 0 else (a if diff < 0 else b)


def _pace_block(doc: dict, driver: str, policy: str) -> dict:
    stats = _row(doc.get("race_pace", {}).get(policy, []), driver) or {}
    excl = ((_row(doc.get("lap_exclusions", []), driver) or {}).get("policies") or {}).get(policy) or {}
    return {
        "median_lap_time_s": stats.get("median_lap_time_s"),
        "mean_lap_time_s": stats.get("mean_lap_time_s"),
        "best_lap_time_s": stats.get("best_lap_time_s"),
        "usable_laps": stats.get("usable_laps"),
        "total_laps": stats.get("total_laps"),
        "excluded_laps": excl.get("excluded_laps"),
        # A lap can carry several reasons (a pit-in lap is also "inaccurate"), so these counts overlap
        # and do not sum to excluded_laps.
        "excluded_by_reason": {k: {"count": v.get("count", 0), "lap_numbers": v.get("lap_numbers", [])}
                               for k, v in (excl.get("excluded_by_reason") or {}).items()},
    }


def _driver_block(doc: dict, code: str) -> dict:
    roster = _row(doc.get("drivers", []), code) or {}
    change = _row(doc.get("position_changes", []), code) or {}
    stints = [s for s in doc.get("stints", []) if s.get("driver") == code]
    stops = [p for p in doc.get("pit_stops", []) if p.get("driver") == code]
    return {
        "driver": code,
        "full_name": roster.get("full_name"),
        "team": roster.get("team"),
        "grid_position": roster.get("grid_position"),
        "finish_position": roster.get("finish_position"),
        "positions_gained": change.get("positions_gained"),
        "status": roster.get("status"),
        **classify_driver(roster.get("status"), roster.get("laps_completed")),
        "points": roster.get("points"),
        "laps_completed": roster.get("laps_completed"),
        "pace": {policy: _pace_block(doc, code, policy) for policy in POLICIES},
        "stints": {
            "count": len(stints),
            "compounds": [s.get("compound") for s in stints],
            "items": [{k: s.get(k) for k in ("stint_number", "compound", "start_lap", "end_lap", "stint_length")} for s in stints],
        },
        "pit_stops": {
            "count": len(stops),
            "in_laps": [p.get("in_lap") for p in stops],
            "items": [{k: p.get(k) for k in ("in_lap", "compound_before", "compound_after", "pit_lane_time_s",
                                             "tyre_life_in_lap", "tyre_life_out_lap", "fresh_before", "fresh_after")} for p in stops],
        },
    }


def compare_drivers(doc: Optional[dict], driver_a: str, driver_b: str) -> dict:
    """The comparison response body for two drivers in one persisted session
    document. Raises ComparisonRefused (session_not_persisted /
    driver_not_in_session / driver_did_not_run); raises ValueError if the two
    codes are the same (a caller error, not a data outcome)."""
    if driver_a == driver_b:
        raise ValueError("driver_a and driver_b must be two different drivers")
    if doc is None:
        raise ComparisonRefused("session_not_persisted")
    roster = doc.get("drivers", [])
    for code in (driver_a, driver_b):
        if _row(roster, code) is None:
            raise ComparisonRefused("driver_not_in_session", code)
    # persistence omits a roster driver from race_pace only when they have zero laps at all
    for code in (driver_a, driver_b):
        if _row(doc.get("race_pace", {}).get(PRIMARY_POLICY, []), code) is None:
            raise ComparisonRefused("driver_did_not_run", code)

    a, b = _driver_block(doc, driver_a), _driver_block(doc, driver_b)
    same_team = bool(a["team"]) and a["team"] == b["team"]

    policies: dict[str, dict] = {}
    for policy in POLICIES:
        pa, pb = a["pace"][policy], b["pace"][policy]
        median = _sub(pa["median_lap_time_s"], pb["median_lap_time_s"])
        mean = _sub(pa["mean_lap_time_s"], pb["mean_lap_time_s"])
        no_laps = [c for c, p in ((driver_a, pa), (driver_b, pb)) if not p["usable_laps"]]   # driver codes
        by_median, by_mean = _faster(median, driver_a, driver_b), _faster(mean, driver_a, driver_b)
        policies[policy] = {
            "policy": policy,
            "median_difference_s": median,
            "mean_difference_s": mean,
            "faster_by_median": by_median,
            "faster_by_mean": by_mean,
            "margin_by_median_s": None if median is None else abs(median),
            "median_and_mean_agree": None if by_median is None or by_mean is None else by_median == by_mean,
            "usable_laps": {"a": pa["usable_laps"], "b": pb["usable_laps"]},
            "not_computable": {"reason": "no_usable_laps", "drivers": no_laps} if median is None and mean is None else None,
        }

    s = doc["session"]
    return {
        "session": {k: s.get(k) for k in ("year", "round_number", "session_type", "event_name", "session_date")},
        "driver_a": driver_a,
        "driver_b": driver_b,
        "same_team": same_team,
        "caveat": {"kind": "same_team" if same_team else "different_team",
                   "text": CAVEAT_SAME_TEAM if same_team else CAVEAT_DIFFERENT_TEAM},
        "pace": {
            "primary_policy": PRIMARY_POLICY,
            "primary_statistic": "median",
            "sign_convention": "difference = driver_a minus driver_b; positive means driver_a was slower (a higher lap time)",
            "policies": policies,
        },
        "drivers": {"a": a, "b": b},
    }
