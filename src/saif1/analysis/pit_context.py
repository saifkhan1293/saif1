"""Pit stops against track conditions: was this stop made under the Safety
Car, a VSC, a red flag - or under green?

Computed, not persisted. Both halves of the join are already in every
persisted result and this is a pure function of them, so persisting the
output would only add a second copy that could drift from its sources
(and cost ~0.1 MB across 33 files for nothing a call can't recompute in
microseconds). If the definition below ever changes it changes here, once,
with no regeneration.

The per-driver answer comes from `lap_exclusions[].excluded_laps_detail`,
NOT from the session-level `track_conditions` list. `track_conditions` is a
union across the whole field (see analysis/quality.summarize_track_conditions):
"Safety Car was out somewhere on lap 24" does not mean this driver's lap 24
was run under it. `excluded_laps_detail` is per driver, per lap, and
multi-label (every condition genuinely present on that lap). A pit in-lap is
always an excluded lap (reason `pit_in`), so every pit stop has an entry
there - checked for all 1018 pit stops in the 33 persisted sessions, and the
function still reports "unknown" rather than guessing if one is ever missing.

Lap-level, not moment-level: a lap's condition set says a flag or Safety Car
period was present at some point during that lap. A driver who entered the
pits just before the Safety Car was deployed later on the same lap is
reported as having pitted on a lap with `safety_car`. Timing the pit entry
against the exact deployment needs data this layer does not persist.

Deliberately does not import fastf1 (nor anything that does): it runs on
persisted dicts, so the agent tool surface can use it without FastF1.
"""

from __future__ import annotations

# Every condition a lap can carry in lap_exclusions, in the fixed order they
# are reported. yellow_flag is listed but is not a neutralisation.
_LAP_CONDITIONS = ("red_flag", "safety_car", "virtual_safety_car", "yellow_flag")
# Precedence for the single-label `neutralisation_on_in_lap`: a red flag
# stoppage outranks the Safety Car that may accompany it, and so on.
_NEUTRALISATIONS = ("red_flag", "safety_car", "virtual_safety_car")


def _lap_conditions(detail_by_lap: dict[int, dict], lap: int) -> list[str] | None:
    """Conditions on one lap of one driver, or None when there is no
    excluded-lap entry for that lap at all (unknown - not "green")."""
    entry = detail_by_lap.get(lap)
    if entry is None:
        return None
    return [c for c in _LAP_CONDITIONS if c in entry["reasons"]]


def pit_stops_with_conditions(result: dict) -> list[dict]:
    """Every pit stop of one persisted session, with the track conditions
    on its in-lap and out-lap.

    Args:
        result: one persisted session result (needs `pit_stops` and
            `lap_exclusions`).

    Returns:
        The `pit_stops` entries in their persisted order, each extended with:
            "conditions_on_in_lap":  [str] | None - subset of red_flag,
                safety_car, virtual_safety_car, yellow_flag present on the
                driver's own in-lap; [] means none of them (a green lap);
                None means unknown (no entry for that lap).
            "conditions_on_out_lap": [str] | None - the same for the lap
                after; None also when the driver has no out-lap (e.g.
                retired in the pits).
            "neutralisation_on_in_lap": "red_flag" | "safety_car" |
                "virtual_safety_car" | "none" | "unknown" - the highest of
                the first three present on the in-lap. yellow_flag alone is
                "none".
    """
    detail_by_driver = {
        entry["driver"]: {d["lap_number"]: d for d in entry["excluded_laps_detail"]}
        for entry in result["lap_exclusions"]
    }

    stops: list[dict] = []
    for stop in result["pit_stops"]:
        detail_by_lap = detail_by_driver.get(stop["driver"], {})
        in_conditions = _lap_conditions(detail_by_lap, stop["in_lap"])
        out_conditions = _lap_conditions(detail_by_lap, stop["in_lap"] + 1)

        if in_conditions is None:
            neutralisation = "unknown"
        else:
            neutralisation = next((c for c in _NEUTRALISATIONS if c in in_conditions), "none")

        stops.append(
            {
                **stop,
                "conditions_on_in_lap": in_conditions,
                "conditions_on_out_lap": out_conditions,
                "neutralisation_on_in_lap": neutralisation,
            }
        )
    return stops


def lap_conditions_for_driver(result: dict, driver: str) -> dict[int, list[str]]:
    """The track conditions on each of one driver's laps, from the persisted
    per-driver, multi-label `lap_exclusions[].excluded_laps_detail` (the same
    source and the same reasoning as the pit-stop join above): lap number ->
    subset of red_flag, safety_car, virtual_safety_car, yellow_flag.

    A lap with NO entry carries none of the four - green - because any lap with
    a flag or Safety Car is excluded under at least one policy and so is listed
    (verified: every one of the 19,924 flagged (policy, lap) entries across all
    107 persisted sessions appears in excluded_laps_detail). Laps absent from the
    returned dict are therefore green, not unknown.
    """
    entry = next((e for e in result["lap_exclusions"] if e["driver"] == driver), None)
    if entry is None:
        return {}
    return {
        d["lap_number"]: [c for c in _LAP_CONDITIONS if c in d["reasons"]]
        for d in entry["excluded_laps_detail"]
    }
