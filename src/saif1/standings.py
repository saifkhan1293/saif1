"""Season driver standings: a deterministic aggregation over persisted session
results. Pure Python, standard library only - no fastf1, anthropic, openai or
pandas - so the read API can import it under the same import discipline as the
rest of saif1.api. Nothing here is new data: points, finish_position, status
and session_type are all already persisted; this only adds them up.

WHICH SESSION TYPES COUNT FOR WHICH STAT (stated per stat, returned in the
response under "rules", and documented in docs/api_contract.md - never left to
be inferred):

    points          Races AND Sprints. Sprints award championship points and
                    the official standings count them.
    wins, podiums,  Races ONLY. A sprint podium is not a race podium, and
    best_finish,    "30 races" is wrong for a 24-race season.
    races_started,
    races_finished

A driver counts as having STARTED a race unless their status is "Did not start"
or "Withdrew" or they have no finish_position. FINISHED means status "Finished"
or "Lapped" (classified at the flag). best_finish is the best finish_position
over races the driver FINISHED - a retirement's finish_position is not a
result, so a driver who never finished has best_finish null. A podium is a
finish_position of 1 to 3 in a race the driver finished.

RANKING: by points, then the official countback - most wins, then most second
places, then third, and so on through every finishing position - counted over
Races only. Drivers still level after that are ordered by driver code and keep
distinct consecutive ranks.

COVERAGE: standings only ever cover the sessions that are persisted. A partial
season (2026 while it is running, or any time ingestion lags) is a partial
table, and the response says so: how many races/sprints it covers and the last
round included, plus any round below that with no Race persisted.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

RULES: dict[str, dict[str, Any]] = {
    "points": {
        "session_types": ["R", "S"],
        "definition": "Sum of the persisted per-session `points` over Races and Sprints. Sprints award championship points.",
    },
    "wins": {"session_types": ["R"], "definition": "Races finished in position 1. Sprint wins are not counted."},
    "podiums": {"session_types": ["R"], "definition": "Races finished in positions 1 to 3. Sprint podiums are not counted."},
    "best_finish": {
        "session_types": ["R"],
        "definition": "Best finish_position over Races the driver finished (status Finished or Lapped); null if they never finished one.",
    },
    "races_started": {
        "session_types": ["R"],
        "definition": "Races in which the driver has a classification row with a finish_position and a status other than 'Did not start' / 'Withdrew'.",
    },
    "races_finished": {"session_types": ["R"], "definition": "Races started with status Finished or Lapped (not Retired or Disqualified)."},
    "standing": {
        "session_types": ["R"],
        "definition": (
            "Rank by points; ties broken by countback over Races - most wins, then most second places, then third, and so on; "
            "any remaining tie is ordered by driver code and still gets a distinct consecutive rank."
        ),
    },
}

_FINISHED = ("Finished", "Lapped")
_NOT_STARTED = ("Did not start", "Withdrew")
_MAX_POSITIONS = 30      # countback depth; far beyond any grid


def _session_sort_key(doc: dict) -> tuple:
    s = doc["session"]
    return (int(s["round_number"]), 0 if s["session_type"] == "S" else 1, str(s.get("session_date") or ""))


def compute_standings(year: int, docs: Iterable[dict]) -> Optional[dict]:
    """The standings response body for `year` from that season's persisted
    session documents (Races and Sprints; any other session type is ignored).
    Returns None if there is no Race or Sprint to aggregate."""
    sessions = sorted(
        (d for d in docs if int(d["session"]["year"]) == year and d["session"]["session_type"] in ("R", "S")),
        key=_session_sort_key,
    )
    if not sessions:
        return None

    acc: dict[str, dict[str, Any]] = {}
    for doc in sessions:
        stype = doc["session"]["session_type"]
        for row in doc.get("drivers", []):
            code = row.get("driver")
            if not code:
                continue
            a = acc.setdefault(code, {
                "driver": code, "full_name": None, "team": None, "teams": [],
                "points": 0.0, "points_race": 0.0, "points_sprint": 0.0,
                "wins": 0, "podiums": 0, "best_finish": None,
                "races_started": 0, "races_finished": 0,
                "_countback": [0] * _MAX_POSITIONS,
            })
            # identity: the most recent session's name and team win (later sessions overwrite earlier ones)
            if row.get("full_name"):
                a["full_name"] = row["full_name"]
            team = row.get("team")
            if team:
                a["team"] = team
                if team not in a["teams"]:
                    a["teams"].append(team)

            points = row.get("points") or 0.0
            a["points"] += points
            a["points_race" if stype == "R" else "points_sprint"] += points

            status, pos = row.get("status"), row.get("finish_position")
            started = pos is not None and status not in _NOT_STARTED
            if stype == "S":
                continue
            if not started:
                continue
            a["races_started"] += 1
            if status in _FINISHED:
                a["races_finished"] += 1
                if a["best_finish"] is None or pos < a["best_finish"]:
                    a["best_finish"] = pos
                if 1 <= pos <= _MAX_POSITIONS:
                    a["_countback"][pos - 1] += 1
                if pos == 1:
                    a["wins"] += 1
                if pos <= 3:
                    a["podiums"] += 1

    ordered = sorted(acc.values(), key=lambda a: (-a["points"], [-c for c in a["_countback"]], a["driver"]))
    drivers = []
    for rank, a in enumerate(ordered, start=1):
        a = dict(a)
        a.pop("_countback")
        a["standing"] = rank
        for k in ("points", "points_race", "points_sprint"):
            a[k] = round(a[k], 4)
        drivers.append({"standing": rank, **{k: v for k, v in a.items() if k != "standing"}})

    races = [d for d in sessions if d["session"]["session_type"] == "R"]
    sprints = [d for d in sessions if d["session"]["session_type"] == "S"]
    race_rounds = sorted({int(d["session"]["round_number"]) for d in races})
    last_round = int(sessions[-1]["session"]["round_number"])
    return {
        "year": year,
        "coverage": {
            "races_counted": len(races),
            "sprints_counted": len(sprints),
            "sessions_counted": len(sessions),
            "first_round_included": int(sessions[0]["session"]["round_number"]),
            "last_round_included": last_round,
            "last_session_date": sessions[-1]["session"].get("session_date"),
            "race_rounds_included": race_rounds,
            "rounds_before_last_with_no_race_persisted": [r for r in range(1, last_round + 1) if r not in race_rounds],
            "note": (
                "Covers only the sessions persisted here. Present as 'after round N' (last_round_included), never as "
                "current or final standings unless the season is known to be complete."
            ),
        },
        "rules": RULES,
        "drivers": drivers,
    }
