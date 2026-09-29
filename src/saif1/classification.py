"""A driver's OFFICIAL classification (DNS / DSQ / CLASSIFIED / DNF), derived
from the persisted `status` and `laps_completed` - never looked up from
`status` by a table. Pure Python, standard library only, so this can be
imported by the read API and by the agent tool layer under the same
import discipline as saif1.standings and saif1.comparison.

WHY DERIVED, NOT MAPPED: the corpus contains "Withdrew" meaning DNS in one
session (Singapore 2023, STR: 0 laps, no finish position) and DNF in another
(Mexico City 2023, ALO: 47 laps, finished 18th). A lookup table keyed on the
status string is wrong for one of those every time it is used. FastF1 also
mixes two different kinds of fact into `status`: "Finished", "Lapped", "Did
not start" and "Disqualified" are CLASSIFICATIONS; "Accident", "Collision
damage", "Undertray", "Brakes" and anything else are RETIREMENT REASONS - the
classification for all of those is DNF, and the string names why. A reason
string this project has never seen (e.g. "Gearbox", "Hydraulics") must still
classify correctly without a code change, which a lookup table cannot do.

THE RULE (checked in this order):
    laps_completed == 0                    -> DNS
    status == "Disqualified"               -> DSQ
    status in ("Finished", "Lapped")       -> CLASSIFIED  (Lapped IS a finisher
                                               - F1 classifies a lapped driver
                                               as finishing, e.g. "+1 Lap" -
                                               410 of 2199 driver-rows in the
                                               corpus are Lapped, the second
                                               most common status; treating
                                               them as non-finishers mislabels
                                               a large part of most grids)
    anything else                          -> DNF, and `status` IS the reason

laps_completed == 0 is checked FIRST, before Disqualified: a driver
disqualified before completing a lap (5 cases in the corpus, e.g. a pre-race
weighbridge failure) is DNS, not DSQ - they never started, whatever the reason
given. This is also why "Retired" can be DNS (37 cases: retired before lap 1,
e.g. a formation-lap or grid-start incident) as well as DNF (205 cases:
retired after running laps) - the SAME status string, two different
classifications, decided by laps_completed exactly like Withdrew.

THE VERBATIM `status` FIELD IS NEVER TOUCHED. This only ADDS
`classification` and `classification_reason` beside it - a caller that wants
the original FastF1 string keeps reading `status`.
"""

from __future__ import annotations

from typing import Optional

CLASSIFICATIONS = ("DNS", "DSQ", "CLASSIFIED", "DNF")
_FINISHED_STATUSES = ("Finished", "Lapped")


def classify_driver(status: Optional[str], laps_completed: Optional[int]) -> dict:
    """{classification, classification_reason} for one driver row. `status`
    and `laps_completed` are read verbatim from the persisted `drivers` entry
    and never modified - this returns a NEW pair of fields, not a rewrite of
    either input."""
    if not laps_completed:                    # 0 or None (a null laps_completed is not observed, but treated the same as 0: never started)
        classification = "DNS"
        reason = status if status and status != "Did not start" else None
    elif status == "Disqualified":
        classification = "DSQ"
        reason = None
    elif status in _FINISHED_STATUSES:
        classification = "CLASSIFIED"
        reason = None
    else:
        classification = "DNF"
        reason = status
    return {"classification": classification, "classification_reason": reason}


def classify_drivers(drivers: list) -> list:
    """A NEW list of driver dicts, each the original row plus the two derived
    fields - the persisted list itself is never mutated in place."""
    out = []
    for row in drivers:
        if not isinstance(row, dict):
            out.append(row)
            continue
        out.append({**row, **classify_driver(row.get("status"), row.get("laps_completed"))})
    return out
