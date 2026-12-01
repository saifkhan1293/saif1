"""Session-level weather: what the track conditions were across a session, and
a deterministic DRY / WET / MIXED classification of them. Pure Python,
standard library only - no pandas, no fastf1 - so persistence, the backfill
script, the API and the tests can all import it. The conversion from FastF1's
weather DataFrame to the plain sample dicts used here lives in persistence.py.

WHY THIS EXISTS: race pace is a median lap time over a session. If the track
changed state during that session (wet to dry, or the reverse) two drivers'
medians can describe different races - one ran more laps on a wet track than
the other - which is a larger confound than any caveat the comparison carries
today. This module records the conditions so that confound can be named. It
deliberately does NOT join weather to individual laps: matching a time series
to laps (nearest sample? interpolate?) is a methodology decision of its own,
and is out of scope here.

THE FIELD THE RULE READS, AND WHY NOT THE OBVIOUS ALTERNATIVES.
FastF1 supplies a per-sample boolean `Rainfall`. It is noisy: isolated single
samples flag as rain in otherwise dry races (Spain 2024, Austria 2024,
Canada 2025, Sao Paulo 2023 each have exactly one), and in genuinely wet
sessions it flickers off for a sample or two inside the same shower (Australia
2025). It is therefore never read straight off. The rule below is built from
it defensively - sustained, gap-tolerant episodes - rather than from a
raw "was any sample True".

The air/track temperature fields were examined as an independent signal and
REJECTED as a classifier input, measured against 111 persisted sessions
(tyre usage used only as outside corroboration): the track-minus-air gap that
marks a wet track by day (about 3-6 C) is also what a dry night race produces
(Las Vegas, Qatar, Singapore, Abu Dhabi all sit at or below it), and wet
sessions overlap dry ones throughout. Temperatures and humidity are recorded
as descriptive ranges only.

THE RULE (checked in this order; every constant is a module constant, below):

  1. RACE WINDOW. From the first "Started" to the last "Finished" in the
     session's own status timeline (persisted `session_status`, same session
     clock as the weather samples). If that timeline has no usable pair the
     whole weather feed is the window.
  2. RAIN EPISODES. Flagged samples are merged into one episode while no more
     than MAX_GAP_SAMPLES consecutive unflagged samples separate them (a
     flicker inside one shower is not two showers). An episode counts only if
     it holds at least MIN_FLAGGED_SAMPLES flagged samples: with samples about
     a minute apart, one or two isolated flags are sensor noise, not weather.
  3. RELEVANT EPISODES. An episode is relevant if it overlaps the interval from
     LEAD_IN_S before the race start to the finish. The lead-in exists because
     a track stays wet after the rain stops: in the 2025 Belgian GP the last
     rain flag precedes the race start by about 15 minutes and drivers still
     opened on intermediates. Rain that ended more than LEAD_IN_S before the
     start is not counted.
  4. CLASSIFICATION
        dry    no relevant episode: no sustained rain was recorded from
               LEAD_IN_S before the start to the finish.
        wet    relevant episodes were flagged for at least WET_RACE_COVERAGE
               of the race window itself (start to finish).
        mixed  at least one relevant episode, but less than WET_RACE_COVERAGE
               of the race window flagged. The track changed state during the
               session - wet at the start and drying, drying and then
               re-wetting, or an intermittent shower - so laps in this
               session were not all run in the same conditions. "Mixed" is
               the confound flag; it does not say which laps were wet.
        unknown  no usable weather samples (see `unavailable_reason`).

KNOWN LIMITS, measured not guessed (111 persisted sessions; wet-tyre usage - at
least 5% of stints on INTERMEDIATE/WET - used as outside corroboration only,
never as an input):
  - 95 dry, 14 mixed, 2 wet. Of the 97 sessions with no wet tyres in use, 93 are
    dry by the rule; of the 14 with wet tyres, 12 are mixed or wet.
  - dry-by-rule although wet tyres were used: 3 sessions of 114 with stints
    (Canada 2026 R, Bahrain 2026 R, Sao Paulo 2026 R20). The track was damp with
    no rain flag inside the lead-in. Three different causes, none fixed by this
    rule: Bahrain's rain ended about 54 minutes before the start (outside
    LEAD_IN_S); Sao Paulo's one flag inside the race was an isolated sample
    (below MIN_FLAGGED_SAMPLES) and the only sustained episode began 47.7 s after
    the finish; Canada's feed flagged no rain at all (0 of 160 samples), so no
    constant could classify it. "Dry" means no sustained rain was RECORDED in the
    window, not that the track was certainly dry. The persisted classification is
    deliberately left as the rule gave it; the contradiction is served beside it as
    `conditions` on the session endpoint (see docs/decisions/weather-tyre-evidence.md).
  - the only `wet` with no wet tyres in use: Sao Paulo 2024 S, coverage 0.504 against
    WET_RACE_COVERAGE = 0.5 on a short session (16 of 76 samples flagged). A margin of
    0.004: that label turns on one sample.
  - rain recorded but no wet tyres used: 4 sessions (Belgium 2023 R, Sao Paulo
    2024 S, Miami 2025 R, Dutch 2026 R) - showers that dry tyres coped with.
    "Mixed" or "wet" there means rain was recorded, not that it forced a change.
  - "wet" is rare: the flag flickers, so most of the race window being flagged
    is uncommon (2 sessions of 111).
"""

from __future__ import annotations

from typing import Any, Optional

WEATHER_RULE_VERSION = "rain_episodes_v1"

LEAD_IN_S = 1800.0
MIN_FLAGGED_SAMPLES = 3
MAX_GAP_SAMPLES = 3
WET_RACE_COVERAGE = 0.5
MIN_SAMPLES_FOR_STATS = 3

CLASSIFICATIONS = ("dry", "wet", "mixed", "unknown")
UNAVAILABLE_REASONS = ("no_weather_data", "no_usable_samples")

# Sensor sanity. A track temperature at or below this while the air is at or
# above _TRACK_DROPOUT_MIN_AIR_C is a dropout, not weather (two exact 0.0
# readings in Bahrain 2026 beside 25+ C air).
_TRACK_DROPOUT_MAX_C = 3.0
_TRACK_DROPOUT_MIN_AIR_C = 10.0


def _num(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if f != f else f          # NaN


def _clean_samples(samples: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """Samples with a usable time, in time order, with invalid readings blanked
    (never invented): a dropout track temperature becomes None. Counts what was
    rejected so nothing is dropped silently."""
    rejected = {"no_time": 0, "invalid_track_temp": 0, "invalid_air_temp": 0, "invalid_humidity": 0}
    out = []
    for s in samples:
        t = _num(s.get("time_s"))
        if t is None:
            rejected["no_time"] += 1
            continue
        air, track, hum = _num(s.get("air_temp_c")), _num(s.get("track_temp_c")), _num(s.get("humidity_pct"))
        if air is not None and not -20.0 <= air <= 60.0:
            air = None
            rejected["invalid_air_temp"] += 1
        if track is not None and not -10.0 <= track <= 80.0:
            track = None
            rejected["invalid_track_temp"] += 1
        elif track is not None and air is not None and track <= _TRACK_DROPOUT_MAX_C and air >= _TRACK_DROPOUT_MIN_AIR_C:
            track = None
            rejected["invalid_track_temp"] += 1
        if hum is not None and not 0.0 <= hum <= 100.0:
            hum = None
            rejected["invalid_humidity"] += 1
        rain = s.get("rainfall")
        out.append({"time_s": t, "air": air, "track": track, "hum": hum, "rain": rain if isinstance(rain, bool) else None})
    out.sort(key=lambda s: s["time_s"])
    return out, rejected


def race_window(session_status: Optional[list], first_s: float, last_s: float) -> tuple[float, float, str]:
    """(start_s, finish_s, source). The first "Started" to the last "Finished"
    of the session's own status timeline; the whole feed if there is no usable
    pair (absent timeline, or finish not after start)."""
    start = finish = None
    for e in session_status or []:
        if not isinstance(e, dict):
            continue
        t, status = _num(e.get("time_s")), e.get("status")
        if t is None:
            continue
        if status == "Started" and start is None:
            start = t
        if status == "Finished":
            finish = t
    if start is not None and finish is not None and finish > start:
        return start, finish, "session_status"
    return first_s, last_s, "weather_feed"


def _episodes(samples: list[dict]) -> list[dict]:
    """Rain episodes: runs of flagged samples merged across gaps of up to
    MAX_GAP_SAMPLES unflagged samples, kept if they hold MIN_FLAGGED_SAMPLES."""
    episodes: list[dict] = []
    current: Optional[dict] = None
    gap = 0
    for s in samples:
        if s["rain"] is True:
            if current is None:
                current = {"start_s": s["time_s"], "end_s": s["time_s"], "flagged_samples": 1}
            else:
                current["end_s"] = s["time_s"]
                current["flagged_samples"] += 1
            gap = 0
        elif current is not None:
            gap += 1
            if gap > MAX_GAP_SAMPLES:
                episodes.append(current)
                current, gap = None, 0
    if current is not None:
        episodes.append(current)
    return [e for e in episodes if e["flagged_samples"] >= MIN_FLAGGED_SAMPLES]


def _stat(values: list[float]) -> Optional[dict]:
    if not values:
        return None
    return {"min": round(min(values), 2), "max": round(max(values), 2), "mean": round(sum(values) / len(values), 2)}


def _unavailable(reason: str, detail: str, samples_seen: int = 0, rejected: Optional[dict] = None) -> dict:
    return {
        "available": False,
        "unavailable_reason": reason,
        "unavailable_detail": detail,
        "classification": "unknown",
        "samples_seen": samples_seen,
        "rejected_samples": rejected or {},
        "rule": WEATHER_RULE_VERSION,
    }


def summarize_weather(samples: Optional[list[dict]], session_status: Optional[list] = None) -> dict:
    """The persisted `weather` block for one session.

    `samples`: plain dicts {time_s, air_temp_c, track_temp_c, humidity_pct,
    rainfall} from the session's weather feed (None / empty if the feed was
    absent). The key is ALWAYS produced: an absent or unusable feed yields
    `available: false` with an explicit reason and classification "unknown" -
    never an omitted key, never a bare null."""
    if not samples:
        return _unavailable("no_weather_data", "the session's weather feed was absent or empty")
    clean, rejected = _clean_samples(list(samples))
    if not clean:
        return _unavailable("no_usable_samples", "no weather sample carried a usable time", len(samples), rejected)

    first_s, last_s = clean[0]["time_s"], clean[-1]["time_s"]
    start, finish, source = race_window(session_status, first_s, last_s)

    episodes = _episodes(clean)
    lead_start = start - LEAD_IN_S
    window = finish - start
    relevant = []
    for e in episodes:
        if e["end_s"] >= lead_start and e["start_s"] <= finish:
            during = max(0.0, min(e["end_s"], finish) - max(e["start_s"], start))
            if e["end_s"] < start:
                relation = "before_start"
            elif e["start_s"] < start:
                relation = "spans_start"
            else:
                relation = "during_race"
            relevant.append({**e, "relation": relation, "seconds_during_race": round(during, 1)})
    race_coverage = (sum(e["seconds_during_race"] for e in relevant) / window) if window > 0 else 0.0

    if not relevant:
        classification = "dry"
    elif race_coverage >= WET_RACE_COVERAGE:
        classification = "wet"
    else:
        classification = "mixed"

    # Descriptive ranges over the race window (lead-in included, so a track that
    # was wet at the start is described); the whole feed if that slice is too thin.
    in_window = [s for s in clean if lead_start <= s["time_s"] <= finish]
    stats_samples, stats_source = (in_window, "race_window_with_lead_in") if len(in_window) >= MIN_SAMPLES_FOR_STATS else (clean, "weather_feed")
    flagged_total = sum(1 for s in clean if s["rain"] is True)

    return {
        "available": True,
        "unavailable_reason": None,
        "classification": classification,
        "rule": WEATHER_RULE_VERSION,
        "window": {"start_s": round(start, 3), "finish_s": round(finish, 3), "source": source, "lead_in_s": LEAD_IN_S},
        "rain": {
            "flagged_samples": flagged_total,
            "samples": len(clean),
            "unknown_samples": sum(1 for s in clean if s["rain"] is None),
            "episodes": len(episodes),
            "relevant_episodes": [{**e, "start_s": round(e["start_s"], 1), "end_s": round(e["end_s"], 1)} for e in relevant],
            "race_window_coverage": round(race_coverage, 3),
            "seconds_between_last_relevant_rain_and_start": (
                round(start - max(e["end_s"] for e in relevant if e["relation"] == "before_start"), 1)
                if any(e["relation"] == "before_start" for e in relevant) else None
            ),
        },
        "air_temp_c": _stat([s["air"] for s in stats_samples if s["air"] is not None]),
        "track_temp_c": _stat([s["track"] for s in stats_samples if s["track"] is not None]),
        "humidity_pct": _stat([s["hum"] for s in stats_samples if s["hum"] is not None]),
        "stats_window": stats_source,
        "samples": {"total": len(samples), "used": len(clean), "first_s": round(first_s, 1), "last_s": round(last_s, 1),
                    "rejected": {k: v for k, v in rejected.items() if v}},
    }
