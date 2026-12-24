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
the first driver of a pair was SLOWER than the second. The two are held together by
tests/test_comparison.py::test_persisted_comparison_agrees_with_compare_driver_pace_on_the_same_laps,
which runs both on the same laps and fails if they drift; this module is the
authoritative one for persisted data (compare_driver_pace is for code holding
live FastF1 laps - see its docstring). The real Bahrain 2024 figure is also pinned.

TWO OR THREE DRIVERS, ONE SHAPE. Two drivers is n=2 of the general case: a
`drivers` list in requested order and a `pairs` list - (1,2), (1,3), (2,3) over
that order. The caveat and `same_team` live ON EACH PAIR, because they genuinely
differ between pairs: no team fields more than two drivers (verified over every
persisted session), so three drivers is either three different teams or exactly
one same-team pair plus two cross-team pairs, and one top-level caveat would be
wrong for two of the three. Every pair is computed independently from the
persisted per-driver values - never from another pair - so the 4dp rounding
cannot compound; sums of pair differences therefore agree only within rounding.

TWO KINDS OF CAVEAT, AT TWO LEVELS. The team caveat is PER PAIR (same team or
not genuinely varies between the pairs of a three-driver comparison). The
CONDITIONS caveat is SESSION-LEVEL, at the top of the response beside `session`:
whether the track changed state is a property of the session and applies
identically to every pair, so repeating it per pair would imply a distinction
that does not exist. It is derived at response time from persisted data
(`weather` + `stints`) - the stored `weather.classification` is deliberately left
answering only "was sustained rain recorded"; this answers a different question,
"could conditions have confounded this comparison". See conditions_block().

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

from itertools import combinations
from typing import Any, Optional

from saif1.analysis.speed_traps import TRAPS
from saif1.analysis.weather import WEATHER_RULE_VERSION, WET_RACE_COVERAGE
from saif1.classification import classify_driver
from saif1.thresholds import MIN_COMMON_LAPS as MIN_USABLE_LAPS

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
    """Who was faster given `diff` = a minus b (a lower lap time is faster)."""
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


FEW_USABLE_LAPS = "few_usable_laps"


def sample_caveat(usable_laps_by_driver: dict) -> Optional[dict]:
    """`few_usable_laps` for the drivers whose published median lap time rests on fewer than MIN_USABLE_LAPS usable laps (1 up to the threshold; zero is the
    existing `not_computable` refusal), or None. A CAVEAT, never a suppression: the median is still published and still the headline. A median's robustness is
    a large-sample property: at n=2 it IS the mean, at n=3 one traffic lap can be the median, so the stated reason for preferring it does not hold at small n.
    Machine fields only (kind, threshold, driver, usable_laps); the words are the client's. The threshold is the project's one MIN_COMMON_LAPS."""
    rows = [{"driver": d, "usable_laps": n} for d, n in usable_laps_by_driver.items() if isinstance(n, int) and not isinstance(n, bool) and 1 <= n < MIN_USABLE_LAPS]
    return {"kind": FEW_USABLE_LAPS, "threshold": MIN_USABLE_LAPS, "drivers": rows} if rows else None


MIN_DRIVERS, MAX_DRIVERS = 2, 3

PAIR_ORDER_RULE = (
    "pairs are (1,2), (1,3), (2,3) over the requested driver order; within a pair, `first` is the earlier-requested "
    "driver and `second` the later one"
)
SIGN_CONVENTION = (
    "difference = first minus second for each pair; positive means `first` was slower (a higher lap time), "
    "negative means `first` was faster"
)


def _pair_block(a: dict, b: dict) -> dict:
    """One pair, computed independently from the two drivers' PERSISTED values
    (never derived from other pairs: the 4dp rounding in _sub would compound)."""
    first, second = a["driver"], b["driver"]
    same_team = bool(a["team"]) and a["team"] == b["team"]
    policies: dict[str, dict] = {}
    for policy in POLICIES:
        pa, pb = a["pace"][policy], b["pace"][policy]
        median = _sub(pa["median_lap_time_s"], pb["median_lap_time_s"])
        mean = _sub(pa["mean_lap_time_s"], pb["mean_lap_time_s"])
        no_laps = [c for c, p in ((first, pa), (second, pb)) if not p["usable_laps"]]
        by_median, by_mean = _faster(median, first, second), _faster(mean, first, second)
        policies[policy] = {
            "policy": policy,
            "median_difference_s": median,
            "mean_difference_s": mean,
            "faster_by_median": by_median,
            "faster_by_mean": by_mean,
            "margin_by_median_s": None if median is None else abs(median),
            "median_and_mean_agree": None if by_median is None or by_mean is None else by_median == by_mean,
            "usable_laps": {first: pa["usable_laps"], second: pb["usable_laps"]},
            "not_computable": {"reason": "no_usable_laps", "drivers": no_laps} if median is None and mean is None else None,
            "sample_caveat": sample_caveat({first: pa["usable_laps"], second: pb["usable_laps"]}),
        }
    return {
        "first": first,
        "second": second,
        "same_team": same_team,
        "caveat": {"kind": "same_team" if same_team else "different_team",
                   "text": CAVEAT_SAME_TEAM if same_team else CAVEAT_DIFFERENT_TEAM},
        "policies": policies,
    }


def _ranking(blocks: list[dict], policy: str) -> dict:
    """Drivers ordered fastest-first by each statistic, for one policy. Safe to
    expose: every difference is a subtraction of single persisted per-driver
    values, so the ordering is internally consistent (no intransitivity).
    Drivers with no usable laps are listed in `not_ranked`, never placed."""
    rows = [(b["driver"], b["pace"][policy]["median_lap_time_s"], b["pace"][policy]["mean_lap_time_s"]) for b in blocks]
    ranked = [r for r in rows if r[1] is not None and r[2] is not None]
    by_median = [r[0] for r in sorted(ranked, key=lambda r: r[1])]
    by_mean = [r[0] for r in sorted(ranked, key=lambda r: r[2])]
    return {
        "by_median": by_median,
        "by_mean": by_mean,
        "median_and_mean_orderings_agree": (by_median == by_mean) if len(ranked) >= 2 else None,
        "not_ranked": [r[0] for r in rows if r[1] is None or r[2] is None],
    }


WET_COMPOUNDS = ("INTERMEDIATE", "WET")
CONDITIONS_KINDS = ("track_changed_state", "wet_session", "wet_tyres_in_dry_classification", "conditions_unknown")

# Share of a session's laps run on wet-weather tyres at or above which `track_state` reads "wet".
#
# NOT a round number picked for looking reasonable. Measured 2026-12-24 over the 117 persisted sessions that
# carry stints: 15 used wet tyres at all, and their wet-lap share is bimodal -
#
#     100.0  100.0  100.0  84.0  80.9  73.7  69.8  66.5  |  36.3  29.3  27.3  24.4  24.4  10.7  1.2   (%)
#
# Nothing lands between 66.5% and 36.3%, a 30-point gap, so EVERY threshold in roughly 40-65% produces the
# same partition: the number is read off the data, not chosen. 0.5 sits inside the gap with room either side.
# If an ingest ever puts a session in that gap this constant becomes a judgement call again - re-measure
# before trusting it, and say so rather than nudging it.
WET_LAP_SHARE_FOR_WET = 0.5
TRACK_STATES = ("dry", "wet", "mixed", "unknown")

_SAME_RACE_WARNING = (
    "Laps were not all run in the same conditions, so the compared median lap times may not describe the same race - "
    "a driver who ran more laps on a wet track than another is not being measured against the same race."
)


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _wet_tyre_use(doc: dict, requested: list[str]) -> dict:
    """Wet-weather tyre use in the WHOLE session by ANY driver (not just the
    compared ones: the track state is a session fact). Any INTERMEDIATE or WET
    stint counts - deliberately not a percentage: the error of a low threshold
    is a caveat nobody needed, the error of a high one is a missed confound."""
    stints = [s for s in doc.get("stints", []) if isinstance(s, dict)]
    wet = [s for s in stints if s.get("compound") in WET_COMPOUNDS]
    drivers = sorted({s["driver"] for s in wet if s.get("driver")})
    # Share of all laps the field ran that were on wet-weather tyres. `stint_length` is the persisted lap
    # count; a stint missing it contributes 0 to both sides rather than being guessed from start/end laps.
    total_laps = sum(s.get("stint_length") or 0 for s in stints)
    wet_laps = sum(s.get("stint_length") or 0 for s in wet)
    return {
        "stints": len(wet),
        "drivers": drivers,
        "requested_drivers": [c for c in requested if c in drivers],
        "wet_laps": wet_laps,
        "total_laps": total_laps,
        "lap_share": (wet_laps / total_laps) if total_laps else None,
    }


def _wet_tyre_sentence(use: dict, n_requested: int) -> str:
    if not use["stints"]:
        return "No driver in the session ran wet-weather tyres."
    s = f"Wet-weather tyres were used by {_plural(len(use['drivers']), 'driver')} in the session ({_plural(use['stints'], 'stint')})"
    if use["requested_drivers"]:
        return s + f", including {' and '.join(use['requested_drivers'])} of the compared drivers."
    return s + f". {'Neither' if n_requested == 2 else 'None'} of the compared drivers did."


def _rain_detail(weather: dict) -> str:
    episodes = (weather.get("rain") or {}).get("relevant_episodes") or []
    if any(e.get("relation") in ("during_race", "spans_start") for e in episodes):
        return "during the race"
    gap = (weather.get("rain") or {}).get("seconds_between_last_relevant_rain_and_start")
    if gap is not None:
        return f"that stopped about {round(gap / 60)} minutes before the start, leaving the track wet"
    return "in the lead-up to the race"


def conditions_kind(classification: str, wet_tyre_stints: int) -> Optional[str]:
    """THE ONE place the wet/dry contradiction is decided; /compare's caveat and the session endpoint's `conditions` both come from here.

    ASYMMETRY (the safety property): the weather feed's classification decides first, and wet tyres can only ADD a finding to a `dry` verdict
    (`wet_tyres_in_dry_classification`). They never produce a `dry`, never remove a caveat, and never change `mixed`, `wet` or `unknown`: wet tyres on a
    dry track are essentially never a free choice, slicks in light rain are routine, so the tyre evidence is strong in one direction only. That keeps the
    check one-way against compound_performance, tyre_degradation and race_pace, which consume both the flag and the compounds."""
    if classification == "unknown":
        return "conditions_unknown"
    if classification == "mixed":
        return "track_changed_state"
    if classification == "wet":
        return "wet_session"
    return "wet_tyres_in_dry_classification" if wet_tyre_stints else None


def track_state(classification: str, rain_coverage: Optional[float], wet_lap_share: Optional[float]) -> str:
    """Was the TRACK wet? A different question from `weather.classification`, which answers only *was sustained
    rain recorded* - and the two genuinely diverge, because a track stays wet after the rain stops. São Paulo
    2026 is the proof: the downpour began 47.7 s AFTER the flag, so the feed honestly recorded no rain in the
    window, while 21 of 21 drivers ran intermediates.

        wet    rain covered at least half the window, OR at least half the laps were on wet tyres
        mixed  any rain episode at all, OR any wet-tyre use below the wet bar
        dry    neither

    THREE PROPERTIES THIS MUST KEEP (ruling 2026-12-24):

    1. Never stored. Computed per request, like the caveat beside it. No tyre-derived value may enter the
       persisted artifact - that is the three-layer rule, and it is why option B was refused.
    2. Never read by an analysis. Presentation only. race_pace, compound_performance and tyre_degradation all
       consume the compounds, so a tyre-derived verdict feeding back into them would be circular.
    3. Asymmetric: tyres only ESCALATE dry -> mixed -> wet, never the reverse, and never produce a `dry`. Wet
       tyres on a dry track is essentially never a free choice; slicks in light rain is routine. So the tyre
       evidence is strong in one direction only, and it may contradict a dry verdict but never assert one.

    `unknown` stays `unknown`: with no usable weather the tyres alone do not establish what the track was."""
    if classification == "unknown":
        return "unknown"
    share = wet_lap_share or 0.0
    coverage = rain_coverage or 0.0
    if classification == "wet" or coverage >= WET_RACE_COVERAGE or share >= WET_LAP_SHARE_FOR_WET:
        return "wet"
    if classification == "mixed" or coverage > 0.0 or share > 0.0:
        return "mixed"
    return "dry"


def conditions_facts(doc: dict, requested: Optional[list[str]] = None) -> dict:
    """The machine-readable facts behind the conditions caveat: the stored weather classification (never modified), the whole-session wet-tyre use, and
    the `kind` enum from conditions_kind. No prose: callers that need words compose them from `kind` and the counts."""
    requested = list(requested or [])
    weather = doc.get("weather") if isinstance(doc.get("weather"), dict) else None
    available = bool(weather and weather.get("available"))
    classification = weather.get("classification") if available else "unknown"
    if classification not in ("dry", "wet", "mixed"):
        classification = "unknown"
    rain_coverage = (weather or {}).get("rain", {}).get("race_window_coverage") if available else None
    use = _wet_tyre_use(doc, requested)
    return {
        "weather_available": available,
        "weather_classification": classification,
        "weather_unavailable_reason": (weather or {}).get("unavailable_reason") if not available else None,
        "wet_tyre_stints": use["stints"],
        "wet_tyre_drivers": use["drivers"],
        "requested_drivers_on_wet_tyres": use["requested_drivers"],
        "wet_tyre_lap_share": use["lap_share"],
        "wet_tyre_laps": use["wet_laps"],
        "session_laps": use["total_laps"],
        "track_state": track_state(classification, rain_coverage, use["lap_share"]),
        "kind": conditions_kind(classification, use["stints"]),
    }


def conditions_block(doc: dict, requested: list[str]) -> dict:
    """The SESSION-LEVEL conditions caveat for a comparison. Always returned; its
    `caveat` is null only when the session was dry by classification AND no driver
    ran wet-weather tyres.

    TRIGGER: weather.classification != "dry"  OR  any INTERMEDIATE/WET stint by any
    driver. Both, because each catches what the other misses: the classification
    records sustained RAIN, and three persisted sessions are dry by that rule although
    wet tyres were used (Canada 2026 R, Bahrain 2026 R, Sao Paulo 2026 R20 - damp, no
    rain flag inside the lead-in or the race window) - the dangerous direction, no caveat where one was needed.
    `unknown` is NOT dry: absent evidence is never read as evidence of absence."""
    facts = conditions_facts(doc, requested)
    kind = facts.pop("kind")
    weather = doc.get("weather") if isinstance(doc.get("weather"), dict) else None
    classification = facts["weather_classification"]
    use = {"stints": facts["wet_tyre_stints"], "drivers": facts["wet_tyre_drivers"], "requested_drivers": facts["requested_drivers_on_wet_tyres"]}
    triggers = facts
    tyres = _wet_tyre_sentence(use, len(requested))

    if kind == "conditions_unknown":
        text = ("Track conditions for this session could not be determined (no usable weather data). This is NOT a clean dry race: "
                "it is a weaker-confidence comparison, because laps may have been run in different conditions without the data showing it. "
                f"{tyres}")
    elif kind == "track_changed_state":
        text = (f"Track conditions changed during this session: sustained rain was recorded {_rain_detail(weather)}. "
                f"{_SAME_RACE_WARNING} {tyres}")
    elif kind == "wet_session":
        text = ("Rain was recorded for at least half of this race, so much of it was run on a wet or damp track, and the track state still "
                f"varied across the session. {_SAME_RACE_WARNING} {tyres}")
    elif kind == "wet_tyres_in_dry_classification":
        text = ("The weather data recorded no sustained rain for this session, but wet-weather tyres were used, so the track was not uniformly "
                f"dry for at least part of the race (the rain flag can miss a damp track). {_SAME_RACE_WARNING} {tyres}")
    else:
        text = None

    return {**triggers, "caveat": None if kind is None else {"kind": kind, "text": text}}


def session_conditions(doc: dict) -> dict:
    """What GET /sessions/... serves beside `weather`: the SAME facts /compare's conditions caveat is built from (conditions_facts, one implementation), without
    the compare-only requested-driver field and without prose, plus the per-policy `few_usable_laps` caveats for the whole field. Computed at response time from
    the persisted file; nothing is stored and `weather.classification` is never changed."""
    facts = conditions_facts(doc)
    facts.pop("requested_drivers_on_wet_tyres")
    weather = doc.get("weather") if isinstance(doc.get("weather"), dict) else {}
    # The rule's own threshold, so a client can say why a coverage figure reads `mixed` rather than `wet` without retyping it. Served at response time, never stored
    # (it is a code constant, not a measurement of the session), and only for a file classified by THIS rule: for any other rule version the current constant
    # might not be the one that produced the stored verdict, so it is null rather than a guess.
    facts["wet_race_coverage_threshold"] = WET_RACE_COVERAGE if weather.get("available") and weather.get("rule") == WEATHER_RULE_VERSION else None
    pace = doc.get("race_pace") if isinstance(doc.get("race_pace"), dict) else {}
    facts["sample_caveats"] = {policy: sample_caveat({r["driver"]: r.get("usable_laps") for r in pace.get(policy, []) if isinstance(r, dict) and r.get("driver")})
                               for policy in POLICIES}
    return facts


SPEED_TRAP = "st"
SPEED_NOTE = (
    "Trap speed is context for a pace gap, not a second verdict on who was better. Trap speed and lap time cannot be "
    "decomposed into straight-line and cornering performance from this data (circuit geometry is not in it)."
)
SPEED_KEYS = ("policy_laps", "laps", "carried_forward", "median_kmh", "max_kmh")


def _speed_entry(rows: list, code: str) -> dict:
    """One requested driver's persisted `st` statistics under one policy, copied as-is. A driver the persisted
    block does not list has no counted laps for it: zero laps and null speeds - never a guessed number."""
    row = _row(rows, code)
    if row is None:
        return {"driver": code, "policy_laps": 0, "laps": 0, "carried_forward": None, "median_kmh": None, "max_kmh": None}
    st = row.get(SPEED_TRAP) or {}
    return {"driver": code, "policy_laps": row.get("policy_laps"), "laps": st.get("laps"),
            "carried_forward": st.get("carried_forward"), "median_kmh": st.get("median_kmh"), "max_kmh": st.get("max_kmh")}


def _speed_pair(first: dict, second: dict) -> dict:
    """One pair's median trap-speed comparison, from the two PERSISTED medians. Deliberately has NO signed
    difference: median_difference_s (pace) is positive when `first` was slower, a speed difference would be
    positive when `first` was FASTER, and two opposite sign conventions on one page is a trap. So: who was higher,
    and by how much, unsigned - the same shape as faster_by_median + margin_by_median_s."""
    a, b = first["median_kmh"], second["median_kmh"]
    missing = [e["driver"] for e in (first, second) if not e["laps"] or e["median_kmh"] is None]
    if missing:
        return {"higher_by_median": None, "margin_median_kmh": None,
                "not_computable": {"reason": "no_trap_laps", "drivers": missing}}
    diff = a - b
    return {"higher_by_median": None if diff == 0 else (first["driver"] if diff > 0 else second["driver"]),
            "margin_median_kmh": abs(diff), "not_computable": None}


def speed_block(doc: dict, requested: list[str]) -> dict:
    """The `speed` block: the main speed trap (`st`) for the REQUESTED drivers, under the same two policies as
    `pace`, with the session's `st` feed regime and each driver's carried_forward count so a consumer can say
    "n of m laps carried forward". Every number is copied from the persisted `speed_traps` block - nothing is
    recomputed here except the unsigned margin between two persisted medians.

    Only `st`: it is the only trap suitable for a headline claim (`i1` is `mixed` in most sessions; `i2` and `fl`
    add nothing a head-to-head needs). No ranking, no signed difference, no max difference, no interpretation. The
    regime travels with the figure; whether a given FIGURE has anything to disclose is the conjunction of the regime
    being `mixed` and that driver's carried_forward being above zero - applied identically to median_kmh and
    max_kmh (max can take a value copied from a lap the policy excluded; rare, but not impossible)."""
    base = {"trap": SPEED_TRAP, "trap_description": next(desc for k, _, desc in TRAPS if k == SPEED_TRAP),
            "primary_policy": PRIMARY_POLICY, "primary_statistic": "median", "note": SPEED_NOTE}
    persisted = doc.get("speed_traps")
    if not isinstance(persisted, dict):
        return {"available": False, "unavailable_reason": "speed_traps_not_persisted", **base,
                "regime": None, "policies": {}, "pairs": []}
    if not persisted.get("available"):
        return {"available": False, "unavailable_reason": persisted.get("unavailable_reason") or "speed_traps_unavailable", **base,
                "regime": None, "policies": {}, "pairs": []}
    regime = (persisted.get("feed_regime") or {}).get(SPEED_TRAP)
    by_policy = {p.get("policy"): p.get("drivers", []) for p in persisted.get("policies", [])}
    policies = {policy: [_speed_entry(by_policy.get(policy, []), code) for code in requested] for policy in POLICIES}
    pairs = []
    for i, j in combinations(range(len(requested)), 2):
        pairs.append({"first": requested[i], "second": requested[j],
                      "policies": {policy: _speed_pair(policies[policy][i], policies[policy][j]) for policy in POLICIES}})
    return {"available": True, "unavailable_reason": None, **base,
            "regime": None if regime is None else {k: regime.get(k) for k in ("regime", "gap_count", "equal_adjacent_pairs")},
            "policies": policies, "pairs": pairs}


def compare_drivers(doc: Optional[dict], *drivers: str) -> dict:
    """The comparison response body for two or three drivers in one persisted
    session document.

    Raises ComparisonRefused (session_not_persisted / driver_not_in_session /
    driver_did_not_run - naming the FIRST requested driver at fault; nothing is
    ever silently dropped); raises ValueError for a caller error (fewer than 2
    or more than 3 drivers, or a repeated code). Two drivers is simply n=2 of the
    general case: one pair."""
    codes = list(drivers)
    if not MIN_DRIVERS <= len(codes) <= MAX_DRIVERS:
        raise ValueError(f"compare takes {MIN_DRIVERS} to {MAX_DRIVERS} drivers, got {len(codes)}")
    if len(set(codes)) != len(codes):
        raise ValueError("every requested driver must be a different driver")
    if doc is None:
        raise ComparisonRefused("session_not_persisted")
    roster = doc.get("drivers", [])
    for code in codes:
        if _row(roster, code) is None:
            raise ComparisonRefused("driver_not_in_session", code)
    # persistence omits a roster driver from race_pace only when they have zero laps at all
    for code in codes:
        if _row(doc.get("race_pace", {}).get(PRIMARY_POLICY, []), code) is None:
            raise ComparisonRefused("driver_did_not_run", code)

    blocks = [_driver_block(doc, code) for code in codes]
    pairs = [_pair_block(blocks[i], blocks[j]) for i, j in combinations(range(len(blocks)), 2)]

    s = doc["session"]
    return {
        "session": {k: s.get(k) for k in ("year", "round_number", "session_type", "event_name", "session_date")},
        "conditions": conditions_block(doc, codes),
        "requested": codes,
        "drivers": blocks,
        "pair_order": PAIR_ORDER_RULE,
        "pairs": pairs,
        "pace": {
            "primary_policy": PRIMARY_POLICY,
            "primary_statistic": "median",
            "few_usable_laps_threshold": MIN_USABLE_LAPS,
            "sign_convention": SIGN_CONVENTION,
            "ranking": {policy: _ranking(blocks, policy) for policy in POLICIES},
        },
        "speed": speed_block(doc, codes),
    }
