"""Framework-neutral tool surface over persisted SAIF1 results.

See docs/agent_tools.md for the full specification (every tool's inputs,
return shape, and the refusal contract they all follow) - this module
implements exactly what that document describes and should not drift from
it. Every tool here is a thin wrapper over an already-existing,
already-tested function or persisted field; no new analysis logic is
introduced in this module.

Reads ONLY persisted JSON (via saif1.aggregation), never a live FastF1
load. Same import discipline as aggregation.py, for the same reason and
more urgently: an agent calling these tools must never transitively
require fastf1 to be installed. See test_agent_tools.py's blocked-import
test.

No agent, no LLM, no framework coupling. TOOLS below is a plain dict of
plain dataclasses - a future adapter to a specific agent SDK's tool format
is a separate, later layer, not this one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional

from saif1.classification import classify_drivers
from saif1.aggregation import SeasonIndex, load_season_index, teammate_pace_head_to_head
from saif1.agent.measurement_notes import GAP_AGREEMENT, GAP_DEFINITION
from saif1.analysis.pit_context import lap_conditions_for_driver, pit_stops_with_conditions
from saif1.analysis.race_control import is_notable_message
from saif1.config import VALID_SESSION_TYPES

# Fixed, small set of "no data" reason codes - see docs/agent_tools.md
# "The refusal contract" for exactly what each one covers and why.
#
# driver_not_in_session and driver_did_not_run were originally one code
# (driver_not_found), collapsed. Split after review found a real 2024
# case that made the collapse actively misleading: British GP round 12,
# Gasly (GAS) is on the grid in P19 with status "Did not start" - a real,
# reportable fact - but a query for his race pace and a query for a
# nonsense driver code ("ZZZ") returned byte-identical no_data results.
# "Gasly did not start" and "ZZZ is not a driver" are different facts an
# agent needs to tell apart, not the same refusal.
NO_DATA_REASONS = {
    "session_not_persisted": "No persisted result exists for this year/round_number/session_type.",
    "season_not_persisted": "No persisted results exist for this year/session_type at all.",
    "driver_not_in_session": "The driver code does not appear in this session's roster at all.",
    "driver_did_not_run": "The driver is in this session's roster but has zero laps recorded (e.g. did not start).",
}

_RACE_PACE_POLICIES = {"representative_race_pace", "green_flag_pace"}


@dataclass(frozen=True)
class ToolResult:
    """Every tool function returns this - never a bare value, never prose.

    status="ok": `data` holds the answer. May legitimately be an empty
        list, or contain a real zero/None field within it (e.g. a driver
        with usable_laps=0) - those are valid answers, not missing data.
    status="no_data": the query was well-formed but has no answer. `data`
        is always None; `reason` is one of NO_DATA_REASONS, never prose.

    Invalid input (e.g. an unrecognized session_type) raises ValueError
    instead of returning a ToolResult - a caller contract violation, not
    a legitimate "no answer" business outcome.
    """

    status: Literal["ok", "no_data"]
    data: Any = None
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if self.status == "no_data":
            if self.reason not in NO_DATA_REASONS:
                raise ValueError(
                    f"no_data reason must be one of {sorted(NO_DATA_REASONS)}, got {self.reason!r}"
                )
            if self.data is not None:
                raise ValueError("a no_data result must not carry data")
        elif self.reason is not None:
            raise ValueError("reason is only meaningful when status='no_data'")


def _validate_session_type(session_type: str) -> None:
    if session_type not in VALID_SESSION_TYPES:
        raise ValueError(
            f"Unknown session_type {session_type!r}. Expected one of {sorted(VALID_SESSION_TYPES)}"
        )


def _find_session(year: int, round_number: int, session_type: str) -> Optional[dict]:
    _validate_session_type(session_type)
    index = load_season_index(year, session_type)
    for result in index.results:
        if result["session"]["round_number"] == round_number:
            return result
    return None


def _classify_driver(result: dict, driver: str) -> Literal["not_in_session", "did_not_run", "ran"]:
    """Classify `driver` against one already-found session's roster and
    lap record, for the three-way distinction driver-filtered tools need:

    - "not_in_session": the driver code isn't on this session's roster at
      all (wrong code, or the wrong session).
    - "did_not_run": on the roster, but laps_recorded == 0 for them (a
      real fact - e.g. Gasly, British GP round 12, grid P19, status "Did
      not start"). Every roster driver has a lap_exclusions entry (same
      source driver list as `drivers[]` - see persistence.py), so this
      never has to guess.
    - "ran": on the roster with laps_recorded > 0. A driver-filtered tool
      finding zero matching entries for a driver classified "ran" (e.g.
      Sargeant, Canadian GP round 9: 24 laps recorded, retired without
      ever pitting) must return status="ok" with an empty list - that's
      a real, valid answer ("no pit stops happened"), never "no_data".
    """
    if not any(d["driver"] == driver for d in result["drivers"]):
        return "not_in_session"
    exclusions_entry = next((e for e in result["lap_exclusions"] if e["driver"] == driver), None)
    if exclusions_entry is not None and exclusions_entry["laps_recorded"] == 0:
        return "did_not_run"
    return "ran"


def list_available_sessions(year: int, session_type: Optional[str] = None) -> ToolResult:
    """Every persisted session for `year`, optionally filtered to one
    session_type. Always status="ok" - see docs/agent_tools.md.
    """
    if session_type is not None:
        _validate_session_type(session_type)
        session_types = (session_type,)
    else:
        session_types = tuple(sorted(VALID_SESSION_TYPES))

    sessions: list[dict] = []
    for st in session_types:
        index = load_season_index(year, st)
        for result in index.results:
            s = result["session"]
            sessions.append(
                {
                    "year": s["year"],
                    "round_number": s["round_number"],
                    "event_name": s["event_name"],
                    "session_type": s["session_type"],
                }
            )

    sessions.sort(key=lambda s: (s["round_number"], s["session_type"]))
    return ToolResult(status="ok", data=sessions)


def get_session_summary(year: int, round_number: int, session_type: str) -> ToolResult:
    """Roster, classification, and track conditions for one session."""
    result = _find_session(year, round_number, session_type)
    if result is None:
        return ToolResult(status="no_data", reason="session_not_persisted")
    return ToolResult(
        status="ok",
        data={
            "session": result["session"],
            # official classification (DNS/DSQ/CLASSIFIED/DNF), derived from
            # status + laps_completed - see saif1.classification for why this
            # is computed rather than looked up (e.g. "Withdrew" means DNS in
            # one session and DNF in another). The raw `status` string is
            # still present on each row, untouched.
            "drivers": classify_drivers(result["drivers"]),
            "track_conditions": result["track_conditions"],
            "position_changes": result["position_changes"],
            # schema 1.4: the session's stoppages are the "Aborted" entries of
            # FastF1's session-status timeline (a red flag), returned as their
            # own list so a filterless count IS the number of stoppages; the
            # official-style fastest lap (deleted laps excluded) is one object.
            "stoppages": [e for e in result["session_status"] if e["status"] == "Aborted"],
            "fastest_lap": result["fastest_lap"],
        },
    )


def get_race_pace(
    year: int,
    round_number: int,
    session_type: str,
    policy: str = "representative_race_pace",
    driver: Optional[str] = None,
) -> ToolResult:
    """Race pace for one or every driver, under an explicitly-named
    policy. Defaults to representative_race_pace (the answer), not
    green_flag_pace (the sensitivity check) - see README.
    """
    if policy not in _RACE_PACE_POLICIES:
        raise ValueError(f"Unknown policy {policy!r}. Expected one of {sorted(_RACE_PACE_POLICIES)}")

    result = _find_session(year, round_number, session_type)
    if result is None:
        return ToolResult(status="no_data", reason="session_not_persisted")

    pace_list = result["race_pace"][policy]
    if driver is None:
        return ToolResult(status="ok", data=pace_list)

    entry = next((p for p in pace_list if p["driver"] == driver), None)
    if entry is not None:
        return ToolResult(status="ok", data=entry)

    # Absent from the pace list. persistence.py only omits a roster
    # driver from race_pace when they have zero laps at all (see
    # persistence._build_race_pace catching DriverNotFoundError) - so
    # "ran" can't actually occur here, but _classify_driver is still the
    # single source of truth for the not_in_session/did_not_run split
    # rather than duplicating that logic.
    classification = _classify_driver(result, driver)
    if classification == "not_in_session":
        return ToolResult(status="no_data", reason="driver_not_in_session")
    return ToolResult(status="no_data", reason="driver_did_not_run")


def _get_driver_filtered_field(
    year: int, round_number: int, session_type: str, field_name: str, driver: Optional[str]
) -> ToolResult:
    """Shared implementation for get_stints/get_tyre_degradation/
    get_pit_stops - all three are "filter a persisted list by driver,
    optionally" with identical refusal behavior.

    Unlike get_race_pace, a driver who genuinely ran can have zero
    entries here for a real reason (e.g. Sargeant, Canadian GP round 9:
    24 laps recorded, retired without ever pitting - zero pit_stops is
    the correct, complete answer for him, not a refusal). So an empty
    match list is only "no_data" when _classify_driver says the driver
    didn't run at all or isn't in the session - a "ran" classification
    with zero matches is status="ok", data=[].
    """
    result = _find_session(year, round_number, session_type)
    if result is None:
        return ToolResult(status="no_data", reason="session_not_persisted")

    return _filter_items_by_driver(result, result[field_name], driver)


def _filter_items_by_driver(result: dict, items: list[dict], driver: Optional[str]) -> ToolResult:
    """The driver filter and its refusal split, shared by every tool whose
    answer is a list of per-driver records (see _get_driver_filtered_field
    for why an empty match is only sometimes no_data)."""
    if driver is None:
        return ToolResult(status="ok", data=items)

    matching = [item for item in items if item["driver"] == driver]
    if matching:
        return ToolResult(status="ok", data=matching)

    classification = _classify_driver(result, driver)
    if classification == "not_in_session":
        return ToolResult(status="no_data", reason="driver_not_in_session")
    if classification == "did_not_run":
        return ToolResult(status="no_data", reason="driver_did_not_run")
    return ToolResult(status="ok", data=[])  # ran, genuinely zero of this category


def get_stints(
    year: int, round_number: int, session_type: str, driver: Optional[str] = None
) -> ToolResult:
    """Tyre stint history for one or every driver.

    `lap_times_s` (every lap time of the stint) is returned ONLY when
    `driver` is given. The session-wide overview needs compound, lap range
    and stint length, not twenty drivers' lap-by-lap times - and a live run
    showed the model calls the unfiltered form regardless of what the
    description says (16-17 KB per call, over half of a round's tool
    payload), so the affordance is fixed at the source rather than by
    wording. The single-driver response is unchanged.
    """
    result = _get_driver_filtered_field(year, round_number, session_type, "stints", driver)
    if driver is None and result.status == "ok":
        overview = [{k: v for k, v in stint.items() if k != "lap_times_s"} for stint in result.data]
        return ToolResult(status="ok", data=overview)
    return result


def get_tyre_degradation(
    year: int, round_number: int, session_type: str, driver: Optional[str] = None
) -> ToolResult:
    """Per-stint degradation slope for one or every driver. Net trend
    (tyre wear confounded with fuel burn-off), not pure degradation - see
    README; this tool surfaces the number as already computed.
    """
    return _get_driver_filtered_field(year, round_number, session_type, "tyre_degradation", driver)


def get_pit_stops(
    year: int, round_number: int, session_type: str, driver: Optional[str] = None
) -> ToolResult:
    """Pit stops for one or every driver."""
    return _get_driver_filtered_field(year, round_number, session_type, "pit_stops", driver)


def get_compound_performance(year: int, round_number: int, session_type: str) -> ToolResult:
    """Session-wide median pace per tyre compound. No driver parameter -
    inherently session-wide. A compound nobody ran simply doesn't appear
    in the list; that's `ok` with a shorter list, not `no_data`.
    """
    result = _find_session(year, round_number, session_type)
    if result is None:
        return ToolResult(status="no_data", reason="session_not_persisted")
    return ToolResult(status="ok", data=result["compound_performance"])


def get_lap_exclusions(year: int, round_number: int, session_type: str, driver: str) -> ToolResult:
    """Full exclusion accounting for one driver - all three quality
    policies, multi-label per-lap detail. `driver` is required, unlike
    the other per-driver tools - this one is only meaningful for one
    driver at a time.

    Note: unlike the other driver-filtered tools, there is no separate
    "did not run" no_data case here - every roster driver has a
    lap_exclusions entry regardless of whether they ever set a lap time
    (a did-not-start driver's entry simply shows laps_recorded=0, a real
    ok answer - see Gasly, British GP round 12). Absence here can only
    mean the driver isn't on this session's roster at all.
    """
    result = _find_session(year, round_number, session_type)
    if result is None:
        return ToolResult(status="no_data", reason="session_not_persisted")

    entry = next((e for e in result["lap_exclusions"] if e["driver"] == driver), None)
    if entry is None:
        return ToolResult(status="no_data", reason="driver_not_in_session")
    return ToolResult(status="ok", data=entry)


def get_teammate_head_to_head(year: int, session_type: str = "R") -> ToolResult:
    """Season-long teammate representative_race_pace head-to-head - the
    one cross-session tool in this surface. Every caller presenting a
    result from this tool must attach the track-position/strategy
    confound caveat documented in the README - this tool does not repeat
    that text itself, to avoid a second copy drifting from the canonical
    one.
    """
    _validate_session_type(session_type)
    index: SeasonIndex = load_season_index(year, session_type)
    if len(index) == 0:
        return ToolResult(status="no_data", reason="season_not_persisted")
    return ToolResult(status="ok", data=teammate_pace_head_to_head(index))


_RACE_CONTROL_CATEGORIES = {"Flag", "SafetyCar", "Drs", "CarEvent", "Other"}


def get_race_control_messages(
    year: int,
    round_number: int,
    session_type: str,
    driver: Optional[str] = None,
    category: Optional[str] = None,
    start_lap: Optional[int] = None,
    end_lap: Optional[int] = None,
    text_contains: Optional[str] = None,
    include_routine: bool = False,
) -> ToolResult:
    """The FIA's own race control messages for one session, in order:
    penalties, investigations, deleted laps, incidents, flags, Safety Car and
    DRS status. Official text, verbatim - never a summary.

    A session-wide call with no filter returns the NOTABLE messages
    (analysis.race_control.is_notable_message: penalties, investigations and
    incidents, deleted laps, Safety Car/VSC/red flag, chequered, restarts)
    and reports what it left out - the routine traffic (blue flags, sector
    yellow/clear, DRS, green lights, housekeeping text) - as counts by
    category and flag in `omitted`, so nothing is hidden and everything is
    retrievable. ANY filter (driver, category, start_lap, end_lap,
    text_contains) returns every message in scope, unabridged; `include_routine=True` forces the full
    session-wide firehose. The unfiltered notable read was 7.9 KB on average
    (18 KB at most), against 19 KB (44 KB) for everything.

    A driver filter matches the structured racing number AND the driver
    codes written in the message text ("CAR 55 (SAI)"), because penalties and
    deleted laps carry only the latter. `category` is one of Flag, SafetyCar,
    Drs, CarEvent, Other (anything else is a caller error). start_lap/end_lap
    are inclusive; a message with no lap number is excluded whenever a lap
    bound is given. A driver not on the roster is no_data; a rostered driver
    with no matching message is an ok, empty list - "the FIA said nothing
    about him" is an answer.
    """
    if text_contains is not None and not (isinstance(text_contains, str) and text_contains.strip()):
        raise ValueError("text_contains must be a non-empty string")
    if category is not None and category not in _RACE_CONTROL_CATEGORIES:
        raise ValueError(
            f"Unknown category {category!r}. Expected one of {sorted(_RACE_CONTROL_CATEGORIES)}"
        )
    result = _find_session(year, round_number, session_type)
    if result is None:
        return ToolResult(status="no_data", reason="session_not_persisted")
    if driver is not None and _classify_driver(result, driver) == "not_in_session":
        return ToolResult(status="no_data", reason="driver_not_in_session")

    messages = result["race_control_messages"]
    if driver is not None:
        messages = [m for m in messages if driver in m["drivers"]]
    if category is not None:
        messages = [m for m in messages if m["category"] == category]
    if text_contains is not None:
        needle = text_contains.casefold()
        messages = [m for m in messages if needle in m["message"].casefold()]
    if start_lap is not None:
        messages = [m for m in messages if m["lap"] is not None and m["lap"] >= start_lap]
    if end_lap is not None:
        messages = [m for m in messages if m["lap"] is not None and m["lap"] <= end_lap]

    filtered = any(value is not None for value in (driver, category, start_lap, end_lap, text_contains))
    omitted = {"count": 0, "by_category": {}, "by_flag": {}}
    scope = "everything_in_scope"
    if not filtered and not include_routine:
        kept = []
        for m in messages:
            if is_notable_message(m):
                kept.append(m)
                continue
            omitted["count"] += 1
            omitted["by_category"][m["category"]] = omitted["by_category"].get(m["category"], 0) + 1
            flag = m["flag"] or "none"
            omitted["by_flag"][flag] = omitted["by_flag"].get(flag, 0) + 1
        messages = kept
        scope = "notable_only"
    return ToolResult(status="ok", data={"messages": messages, "scope": scope, "omitted": omitted})


def get_gaps(
    year: int,
    round_number: int,
    session_type: str,
    driver: str,
    start_lap: Optional[int] = None,
    end_lap: Optional[int] = None,
) -> ToolResult:
    """One driver's per-lap time gaps to the car ahead and to the leader, as
    explicit {lap, gap_ahead_s, gap_leader_s, conditions} rows (built from the persisted
    index-aligned arrays). `driver` is REQUIRED: a session-wide response would
    be about 14 KB (two float arrays for every driver), the get_stints lesson,
    and a gap question is about one driver against another. start_lap/end_lap
    (inclusive) trim to the laps in question.

    A gap is the driver's lap-completion time minus the car ahead's / the
    leader's on the same lap - how many seconds later they crossed the line.
    None means there is no such car (the leader has no car ahead), a lap-end
    time or position is missing, a red-flag stoppage sits in that lap, or the
    driver is a lap or more behind that car (the timing stream's "1L").
    gap_leader_s is 0.0 for the leader. `conditions` is the track conditions on
    THE DRIVER'S OWN lap (red_flag / safety_car / virtual_safety_car /
    yellow_flag; [] = none of them, a green lap), from lap_exclusions; the
    response also carries `definition`, the fixed sentence saying what a gap is
    and is not. Refusals: session_not_persisted;
    driver_not_in_session; driver_did_not_run.
    """
    result = _find_session(year, round_number, session_type)
    if result is None:
        return ToolResult(status="no_data", reason="session_not_persisted")
    entry = next((g for g in result["gap_progression"] if g["driver"] == driver), None)
    if entry is None:
        if _classify_driver(result, driver) == "not_in_session":
            return ToolResult(status="no_data", reason="driver_not_in_session")
        return ToolResult(status="no_data", reason="driver_did_not_run")
    conditions = lap_conditions_for_driver(result, driver)
    laps = []
    for i, (ahead, leader) in enumerate(zip(entry["gap_ahead_s"], entry["gap_leader_s"])):
        lap = entry["first_lap"] + i
        if (start_lap is not None and lap < start_lap) or (end_lap is not None and lap > end_lap):
            continue
        laps.append({"lap": lap, "gap_ahead_s": ahead, "gap_leader_s": leader, "conditions": conditions.get(lap, [])})
    return ToolResult(status="ok", data={"driver": driver, "definition": GAP_DEFINITION, "laps": laps})


def get_position_progression(
    year: int, round_number: int, session_type: str, driver: Optional[str] = None
) -> ToolResult:
    """Lap-by-lap running position. Session-wide: one compact record per
    driver ({driver, first_lap, positions}; positions[i] is the position on
    lap first_lap + i) - about 3 KB for a whole race. With `driver`: that
    driver's laps as explicit {lap, position} pairs, so a cited value carries
    its own lap number instead of an index the reader has to offset. Position
    is FastF1's per-lap value; None where FastF1 has none.
    """
    result = _find_session(year, round_number, session_type)
    if result is None:
        return ToolResult(status="no_data", reason="session_not_persisted")

    progression = result["position_progression"]
    if driver is None:
        return ToolResult(status="ok", data=progression)

    entry = next((p for p in progression if p["driver"] == driver), None)
    if entry is not None:
        laps = [
            {"lap": entry["first_lap"] + i, "position": position}
            for i, position in enumerate(entry["positions"])
        ]
        return ToolResult(status="ok", data={"driver": driver, "laps": laps})

    # Same split as get_race_pace: a rostered driver with no laps at all is
    # absent from the progression.
    if _classify_driver(result, driver) == "not_in_session":
        return ToolResult(status="no_data", reason="driver_not_in_session")
    return ToolResult(status="no_data", reason="driver_did_not_run")


_PIT_CONDITION_FILTERS = {"red_flag", "safety_car", "virtual_safety_car", "green"}


def get_pit_stop_conditions(
    year: int,
    round_number: int,
    session_type: str,
    driver: Optional[str] = None,
    condition: Optional[str] = None,
) -> ToolResult:
    """Each pit stop with the track conditions on its in-lap and out-lap -
    "pitted under the Safety Car" versus "pitted under green". Computed from
    persisted fields (analysis/pit_context.py) at call time. The condition is
    lap-level: it says the condition was present at some point on the
    driver's own lap, not that it was in force at the instant of pit entry.

    Returns ONE object: `stops` (the get_pit_stops fields plus the condition
    fields) and `drivers` (the distinct driver codes of those stops, in order
    of first appearance - computed here so that a filterless count or list
    over it IS a distinct-driver answer; the validator has no distinct op).

    `condition` narrows `stops` to exactly the stops the question is about:
    red_flag / safety_car / virtual_safety_car match `neutralisation_on_in_lap`
    (a red-flag lap that also carried the Safety Car is a red_flag stop),
    "green" matches an in-lap carrying none of red flag, Safety Car, VSC or
    yellow flag. Any other value is a caller error. Same driver filter and
    refusals as get_pit_stops.
    """
    if condition is not None and condition not in _PIT_CONDITION_FILTERS:
        raise ValueError(f"Unknown condition {condition!r}. Expected one of {sorted(_PIT_CONDITION_FILTERS)}")
    result = _find_session(year, round_number, session_type)
    if result is None:
        return ToolResult(status="no_data", reason="session_not_persisted")

    filtered = _filter_items_by_driver(result, pit_stops_with_conditions(result), driver)
    if filtered.status != "ok":
        return filtered
    stops = filtered.data
    if condition == "green":
        stops = [s for s in stops if s["conditions_on_in_lap"] == []]
    elif condition is not None:
        stops = [s for s in stops if s["neutralisation_on_in_lap"] == condition]
    distinct: list[str] = []
    for stop in stops:
        if stop["driver"] not in distinct:
            distinct.append(stop["driver"])
    return ToolResult(status="ok", data={"stops": stops, "drivers": distinct})


# Fixed set of severe track-condition codes surfaced by get_notable_candidates -
# deliberately excludes yellow_flag (a routine, frequent occurrence; see the
# advisor's exact category list: "safety car, VSC and red flag periods").
_SEVERE_TRACK_CONDITIONS = {"safety_car", "virtual_safety_car", "red_flag"}
# A driver's classified status counts as "finished the race" for the
# retirements category - anything else (Retired, Did not start, and any
# future status this data has never shown) is a retirement of some kind.
_FINISHED_STATUSES = {"Finished", "Lapped"}


def get_notable_candidates(year: int, round_number: int, session_type: str) -> ToolResult:
    """Structured, categorical facts already present in this session's
    persisted result, worth investigating further - never a new
    calculation, never prose, never an interestingness score. Every field
    below is read directly from an existing persisted field; see
    docs/agent_tools.md for the exact, fixed rule behind each category.

    This exists because nothing else in this tool surface points an agent
    at what's unusual about a session - finding it depended entirely on
    the model happening to look. The categories are candidates to
    investigate, not conclusions: a caller is expected to still verify
    each one against the other tools (e.g. get_lap_exclusions,
    get_stints) before making a claim, and finding nothing notable here
    is a legitimate outcome, not a tool failure.
    """
    result = _find_session(year, round_number, session_type)
    if result is None:
        return ToolResult(status="no_data", reason="session_not_persisted")

    exclusions_by_driver = {e["driver"]: e for e in result["lap_exclusions"]}

    did_not_start = [
        {"driver": d["driver"], "full_name": d["full_name"], "grid_position": d["grid_position"]}
        for d in result["drivers"]
        if d["status"] == "Did not start"
    ]

    zero_usable_laps = [
        {
            "driver": pace["driver"],
            "excluded_laps_detail": exclusions_by_driver[pace["driver"]]["excluded_laps_detail"],
        }
        for pace in result["race_pace"]["representative_race_pace"]
        if pace["usable_laps"] == 0
    ]

    retirements = [
        {"driver": d["driver"], "full_name": d["full_name"], "status": d["status"]}
        for d in result["drivers"]
        if d["status"] not in _FINISHED_STATUSES
    ]

    severe_track_conditions = [
        tc for tc in result["track_conditions"] if tc["condition"] in _SEVERE_TRACK_CONDITIONS
    ]

    comparable_position_changes = [p for p in result["position_changes"] if p["positions_gained"] is not None]
    largest_position_gain = (
        max(comparable_position_changes, key=lambda p: p["positions_gained"])
        if comparable_position_changes
        else None
    )
    largest_position_loss = (
        min(comparable_position_changes, key=lambda p: p["positions_gained"])
        if comparable_position_changes
        else None
    )

    return ToolResult(
        status="ok",
        data={
            "did_not_start": did_not_start,
            "zero_usable_laps": zero_usable_laps,
            "unrecognized_compound_by_driver": result["unrecognized_compound_laps"]["by_driver"],
            "severe_track_conditions": severe_track_conditions,
            "retirements": retirements,
            "largest_position_gain": largest_position_gain,
            "largest_position_loss": largest_position_loss,
        },
    )


@dataclass(frozen=True)
class ToolSpec:
    """Framework-neutral tool description - name, description, a plain
    input schema, and the callable itself. Not coupled to any agent SDK's
    tool format; that adapter is a separate, later layer.
    """

    name: str
    description: str
    input_schema: dict[str, dict[str, Any]]
    func: Callable[..., ToolResult]


TOOLS: dict[str, ToolSpec] = {
    "list_available_sessions": ToolSpec(
        name="list_available_sessions",
        description="List every persisted session for a season, optionally filtered by session type. Returns a flat list of objects, each with year, round_number, event_name, session_type.",
        input_schema={
            "year": {"type": "int", "required": True, "description": "Championship year, e.g. 2024"},
            "session_type": {
                "type": "str", "required": False,
                "description": "e.g. 'R' or 'S'; omit for every session type",
            },
        },
        func=list_available_sessions,
    ),
    "get_session_summary": ToolSpec(
        name="get_session_summary",
        description="Roster, classification, and track conditions for one session. Returns ONE object with named lists: drivers (each: driver, driver_number, full_name, team, grid_position, finish_position, status), track_conditions (each: condition, code, start_lap, end_lap), position_changes (each: driver, start_position, finish_position, positions_gained, status), plus session (an object), stoppages (a list of {time_s, status}: one per red-flag stoppage, so a count of it is the number of stoppages) and fastest_lap (an object: driver, lap_number, lap_time_s - the quickest non-deleted lap). Each drivers entry also has points (championship points scored in this session, a number or null), laps_completed and finish_time_s (the winner's total race time in seconds, and for everyone else the gap behind the winner; null if none). Not a bare list - to count one of the named lists use a derived value with a path.",
        input_schema={
            "year": {"type": "int", "required": True, "description": "Championship year"},
            "round_number": {"type": "int", "required": True, "description": "Schedule round number"},
            "session_type": {"type": "str", "required": True, "description": "e.g. 'R' or 'S'"},
        },
        func=get_session_summary,
    ),
    "get_race_pace": ToolSpec(
        name="get_race_pace",
        description="Race pace for one or every driver in a session, under an explicitly-named policy. Returns ONE object (driver, policy, mean_lap_time_s, median_lap_time_s, best_lap_time_s, usable_laps, total_laps) when driver is given, otherwise a flat list of those objects.",
        input_schema={
            "year": {"type": "int", "required": True, "description": "Championship year"},
            "round_number": {"type": "int", "required": True, "description": "Schedule round number"},
            "session_type": {"type": "str", "required": True, "description": "e.g. 'R' or 'S'"},
            "policy": {
                "type": "str", "required": False,
                "description": "'representative_race_pace' (default, the answer) or 'green_flag_pace' (the sensitivity check)",
            },
            "driver": {
                "type": "str", "required": False,
                "description": "3-letter driver code; omit for every driver",
            },
        },
        func=get_race_pace,
    ),
    "get_stints": ToolSpec(
        name="get_stints",
        description="Tyre stint history for one or every driver in a session. Always returns a flat LIST of stint objects (never a dict keyed by driver), each with driver, stint_number, compound, start_lap, end_lap, stint_length; lap_times_s (every lap time of the stint) is included ONLY when driver is given - the session-wide list omits it.",
        input_schema={
            "year": {"type": "int", "required": True, "description": "Championship year"},
            "round_number": {"type": "int", "required": True, "description": "Schedule round number"},
            "session_type": {"type": "str", "required": True, "description": "e.g. 'R' or 'S'"},
            "driver": {
                "type": "str", "required": False,
                "description": "3-letter driver code; omit for every driver",
            },
        },
        func=get_stints,
    ),
    "get_tyre_degradation": ToolSpec(
        name="get_tyre_degradation",
        description="Per-stint tyre degradation slope for one or every driver (net trend, not pure wear). Always returns a flat LIST of objects, each with driver, stint_number, compound, slope_s_per_lap, usable_laps.",
        input_schema={
            "year": {"type": "int", "required": True, "description": "Championship year"},
            "round_number": {"type": "int", "required": True, "description": "Schedule round number"},
            "session_type": {"type": "str", "required": True, "description": "e.g. 'R' or 'S'"},
            "driver": {
                "type": "str", "required": False,
                "description": "3-letter driver code; omit for every driver",
            },
        },
        func=get_tyre_degradation,
    ),
    "get_compound_performance": ToolSpec(
        name="get_compound_performance",
        description="Session-wide median pace per tyre compound (real compounds only). Returns a flat list of objects, each with compound, median_lap_time_s, usable_laps.",
        input_schema={
            "year": {"type": "int", "required": True, "description": "Championship year"},
            "round_number": {"type": "int", "required": True, "description": "Schedule round number"},
            "session_type": {"type": "str", "required": True, "description": "e.g. 'R' or 'S'"},
        },
        func=get_compound_performance,
    ),
    "get_pit_stops": ToolSpec(
        name="get_pit_stops",
        description="Pit stops for one or every driver in a session. Always returns a flat LIST of objects, each with driver, in_lap, compound_before, compound_after, pit_lane_time_s, tyre_life_in_lap (laps on the set being removed, counting any use before the session), fresh_before (whether that set was new when fitted), tyre_life_out_lap and fresh_after (the same for the set just fitted; null when there is no out-lap or no value) (an empty list is a real answer: no stops).",
        input_schema={
            "year": {"type": "int", "required": True, "description": "Championship year"},
            "round_number": {"type": "int", "required": True, "description": "Schedule round number"},
            "session_type": {"type": "str", "required": True, "description": "e.g. 'R' or 'S'"},
            "driver": {
                "type": "str", "required": False,
                "description": "3-letter driver code; omit for every driver",
            },
        },
        func=get_pit_stops,
    ),
    "get_lap_exclusions": ToolSpec(
        name="get_lap_exclusions",
        description="Full lap-quality exclusion accounting for one driver in one session. Returns ONE object: driver, laps_recorded, excluded_laps_detail (a list; each: lap_number, reasons, primary_reason), policies (an object keyed by policy name).",
        input_schema={
            "year": {"type": "int", "required": True, "description": "Championship year"},
            "round_number": {"type": "int", "required": True, "description": "Schedule round number"},
            "session_type": {"type": "str", "required": True, "description": "e.g. 'R' or 'S'"},
            "driver": {"type": "str", "required": True, "description": "3-letter driver code"},
        },
        func=get_lap_exclusions,
    ),
    "get_teammate_head_to_head": ToolSpec(
        name="get_teammate_head_to_head",
        description=(
            "Season-long teammate representative_race_pace head-to-head. Returns a flat list of pairing objects, each with team, driver_a, driver_b, races_compared, driver_a_faster, driver_b_faster, races_no_data, median_gap_s, min_gap_s, max_gap_s, races_decided_by_under_0.05s. "
            "Callers must attach the track-position/strategy confound caveat "
            "(see README) to any presented result."
        ),
        input_schema={
            "year": {"type": "int", "required": True, "description": "Championship year"},
            "session_type": {
                "type": "str", "required": False,
                "description": "Defaults to 'R' - Sprint/Race are not pooled",
            },
        },
        func=get_teammate_head_to_head,
    ),
    "get_race_control_messages": ToolSpec(
        name="get_race_control_messages",
        description=(
            "The FIA's official race control messages for one session, verbatim: penalties, investigations, deleted laps, incidents, flags, Safety Car and DRS status. "
            "Returns ONE object: messages (a list, in time order; each: time, lap, category, message, flag, scope, sector, status, racing_number, drivers - drivers is the list of driver codes the message is about), "
            "scope ('notable_only' or 'everything_in_scope') and omitted (an object: count, by_category, by_flag - each of the last two an object of counts). "
            "With NO filter you get the notable messages only (penalties, investigations and incidents, deleted laps, Safety Car/VSC/red flag, chequered, restarts); the routine rest (blue flags, sector yellow/clear flags, DRS, green lights, housekeeping text) is counted in omitted, never hidden. "
            "ANY filter - driver, category, start_lap, end_lap, text_contains - returns every message in scope, unabridged (omitted is then zero); include_routine=true returns everything session-wide. "
            "text_contains is a case-insensitive substring over the message text (e.g. 'time penalty', 'deleted', 'investigation') and combines with the other filters, so a filterless count of ['messages'] over the result IS the count of messages about that thing - prefer it to fetching a category and counting yourself. "
            "The driver filter also matches codes written in the message text, so a penalty for 'CAR 55 (SAI)' is found. category is one of Flag, SafetyCar, Drs, CarEvent, Other. start_lap and end_lap are inclusive. "
            "Not a bare list - to count messages use a derived value with path ['messages']. The messages are official text and say what happened, not why."
        ),
        input_schema={
            "year": {"type": "int", "required": True, "description": "Championship year"},
            "round_number": {"type": "int", "required": True, "description": "Schedule round number"},
            "session_type": {"type": "str", "required": True, "description": "e.g. 'R' or 'S'"},
            "driver": {"type": "str", "required": False, "description": "3-letter driver code; returns every message about that driver"},
            "category": {"type": "str", "required": False, "description": "Flag, SafetyCar, Drs, CarEvent or Other; returns every message of that category"},
            "start_lap": {"type": "int", "required": False, "description": "First lap to include (inclusive); returns every message from that lap"},
            "end_lap": {"type": "int", "required": False, "description": "Last lap to include (inclusive)"},
            "text_contains": {"type": "str", "required": False, "description": "Case-insensitive substring of the message text; returns every message containing it (combines with the other filters)"},
            "include_routine": {"type": "bool", "required": False, "description": "Return every message session-wide, routine ones included (default false)"},
        },
        func=get_race_control_messages,
    ),
    "get_position_progression": ToolSpec(
        name="get_position_progression",
        description=(
            "Lap-by-lap running position. Returns, without driver, a flat LIST with one object per driver, each with driver, first_lap and positions (a list of integers or null; positions[i] is that driver's position on lap first_lap + i). "
            "With driver it returns ONE object with driver and laps (a list of {lap, position} objects, so every value carries its own lap number). A driver with no laps is no_data."
        ),
        input_schema={
            "year": {"type": "int", "required": True, "description": "Championship year"},
            "round_number": {"type": "int", "required": True, "description": "Schedule round number"},
            "session_type": {"type": "str", "required": True, "description": "e.g. 'R' or 'S'"},
            "driver": {"type": "str", "required": False, "description": "3-letter driver code; omit for every driver"},
        },
        func=get_position_progression,
    ),
    "get_pit_stop_conditions": ToolSpec(
        name="get_pit_stop_conditions",
        description=(
            "Pit stops with the track conditions on the stop's in-lap and out-lap, for one or every driver. "
            "Returns ONE object: stops (a list of objects, each with driver, in_lap, compound_before, compound_after, pit_lane_time_s, tyre_life_in_lap, fresh_before, tyre_life_out_lap, fresh_after, "
            "conditions_on_in_lap and conditions_on_out_lap - each a list drawn from red_flag, safety_car, virtual_safety_car, yellow_flag; an empty list means none of them; null means unknown - "
            "and neutralisation_on_in_lap, one of red_flag, safety_car, virtual_safety_car, none, unknown) and drivers (a list of the distinct driver codes among those stops, in order of first appearance). "
            "condition narrows stops to exactly the stops asked about: red_flag, safety_car, virtual_safety_car (matching neutralisation_on_in_lap) or green (an in-lap with no red flag, Safety Car, VSC or yellow flag). "
            "So 'how many drivers pitted under the Safety Car' is a count of ['drivers'] with condition=safety_car, 'how many stops' a count of ['stops'], and 'which drivers' a list over ['drivers']. "
            "Lap-level: the condition was present on the driver's own lap, not necessarily at the instant of pit entry. An empty stops list is a real answer: no such stops."
        ),
        input_schema={
            "year": {"type": "int", "required": True, "description": "Championship year"},
            "round_number": {"type": "int", "required": True, "description": "Schedule round number"},
            "session_type": {"type": "str", "required": True, "description": "e.g. 'R' or 'S'"},
            "driver": {"type": "str", "required": False, "description": "3-letter driver code; omit for every driver"},
            "condition": {"type": "str", "required": False, "description": "red_flag, safety_car, virtual_safety_car or green; omit for every stop"},
        },
        func=get_pit_stop_conditions,
    ),
    "get_gaps": ToolSpec(
        name="get_gaps",
        description=(
            "One driver's per-lap time gaps to the car ahead and to the leader. Returns ONE object: driver, definition (a fixed sentence saying what a gap is and is not - always present) and laps (a list of {lap, gap_ahead_s, gap_leader_s, conditions}). "
            "A gap is how many seconds later the driver completed that lap than the car ahead / the leader did: a lap-line difference of lap-completion times, NOT the live-timing interval. "
            "gap_leader_s is 0.0 for the leader; a gap is null when there is no such car (the leader has no car ahead), a time or position is missing, a red-flag stoppage sits in that lap, or the driver is a lap or more behind that car. "
            "conditions is the track conditions on the driver's own lap: a list drawn from red_flag, safety_car, virtual_safety_car, yellow_flag ([] means none - a green lap); gaps under a Safety Car, VSC or yellow flag are compressed or distorted and should be read with that in mind. "
            "Measured agreement of these gaps with the raw timing stream: " + GAP_AGREEMENT + " "
            "driver is REQUIRED (a session-wide gap table is too large); start_lap and end_lap (inclusive) trim to the laps in question. A driver who did not start is no_data."
        ),
        input_schema={
            "year": {"type": "int", "required": True, "description": "Championship year"},
            "round_number": {"type": "int", "required": True, "description": "Schedule round number"},
            "session_type": {"type": "str", "required": True, "description": "e.g. 'R' or 'S'"},
            "driver": {"type": "str", "required": True, "description": "3-letter driver code"},
            "start_lap": {"type": "int", "required": False, "description": "First lap to include (inclusive)"},
            "end_lap": {"type": "int", "required": False, "description": "Last lap to include (inclusive)"},
        },
        func=get_gaps,
    ),
    "get_notable_candidates": ToolSpec(
        name="get_notable_candidates",
        description=(
            "Structured, categorical facts already in this session's persisted result that "
            "are worth investigating (did-not-start drivers, zero-usable-lap drivers, "
            "unrecognized tyre compounds, safety car/VSC/red flag periods, retirements, "
            "largest position gain/loss). Returns ONE object with named keys: did_not_start, zero_usable_laps, retirements, severe_track_conditions (each a list), unrecognized_compound_by_driver (an object: driver code -> list of lap numbers), largest_position_gain and largest_position_loss (each a single position_changes object or null). Not a bare list - to count a named list use a derived value with a path. Candidates to check, not conclusions - no prose, "
            "no scoring, no new calculation."
        ),
        input_schema={
            "year": {"type": "int", "required": True, "description": "Championship year"},
            "round_number": {"type": "int", "required": True, "description": "Schedule round number"},
            "session_type": {"type": "str", "required": True, "description": "e.g. 'R' or 'S'"},
        },
        func=get_notable_candidates,
    ),
}
