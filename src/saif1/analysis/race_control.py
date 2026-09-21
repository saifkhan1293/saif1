"""Race control messages: the official FIA text, persisted as-is.

Penalties, investigations, deleted laps, incidents, flags, Safety Car and
DRS status. The messages are the FIA's own words - nothing here interprets
or summarises them. This module only turns FastF1's DataFrame into plain
JSON-serializable records and attaches the one deterministic join that makes
a driver filter possible (see `drivers`).

Deliberately does not import fastf1: it takes the already-loaded
`session.race_control_messages` DataFrame, so it stays importable and
testable without FastF1's session machinery.
"""

from __future__ import annotations

import re

import pandas as pd

# The FIA writes driver references as "CAR 55 (SAI)". Half of all messages
# that name a driver (863 of 1680 across the 33 persisted sessions) carry no
# structured RacingNumber - penalties and deleted laps are "Other"-category
# messages with the driver only in the text - so the code in the text is the
# only way to find them. Codes are accepted only when they are on the
# session roster: "(PIT)" also appears in parentheses ("... LAP 31 14:52:46
# (PIT)") and must never become a driver.
_CODE_IN_TEXT = re.compile(r"\(([A-Z]{3})\)")


def _none_if_na(value):
    return None if pd.isna(value) else value


def extract_race_control_messages(messages: pd.DataFrame | None, roster: list[dict]) -> list[dict]:
    """One record per FIA message, in FastF1's (chronological) order.

    Args:
        messages: `session.race_control_messages`.
        roster: the persisted `drivers[]` list (needs `driver` and
            `driver_number`).

    Returns:
        List of {
            "time": str,          # ISO 8601, timezone-naive, same clock as session.session_date
            "lap": int | None,    # FastF1's lap counter at message time (None when it has none)
            "category": str,      # Flag | Other | SafetyCar | Drs | CarEvent (as observed)
            "message": str,       # the FIA text, verbatim
            "flag": str | None,   # GREEN, YELLOW, DOUBLE YELLOW, RED, BLUE, CLEAR, ...
            "scope": str | None,  # Track | Sector | Driver
            "sector": int | None,
            "status": str | None, # e.g. DISABLED/ENABLED (DRS), DEPLOYED/IN THIS LAP (Safety Car)
            "racing_number": str | None,
            "drivers": [str],     # roster codes this message is about; [] if none
        }
    """
    if messages is None or len(messages) == 0:
        return []

    code_by_number = {str(d["driver_number"]): d["driver"] for d in roster}
    roster_codes = set(code_by_number.values())

    records: list[dict] = []
    for row in messages.itertuples(index=False):
        text = str(row.Message)
        racing_number = _none_if_na(row.RacingNumber)
        racing_number = None if racing_number is None else str(racing_number)

        about: list[str] = []
        if racing_number is not None and racing_number in code_by_number:
            about.append(code_by_number[racing_number])
        for code in _CODE_IN_TEXT.findall(text):
            if code in roster_codes and code not in about:
                about.append(code)

        lap = _none_if_na(row.Lap)
        sector = _none_if_na(row.Sector)
        records.append(
            {
                "time": pd.Timestamp(row.Time).isoformat(),
                "lap": None if lap is None else int(lap),
                "category": _none_if_na(row.Category),
                "message": text,
                "flag": _none_if_na(row.Flag),
                "scope": _none_if_na(row.Scope),
                "sector": None if sector is None else int(sector),
                "status": _none_if_na(row.Status),
                "racing_number": racing_number,
                "drivers": about,
            }
        )
    return records


# What a session-wide read of the messages keeps by default ("notable"); every
# other message is omitted from that read - counted, never hidden - and is
# always retrievable with a filter or include_routine. The rule is fixed and
# reads only fields already persisted:
#   - the SafetyCar and CarEvent categories, and the RED / CHEQUERED /
#     BLACK AND WHITE flags (Safety Car, VSC, red flag, chequered);
#   - any message whose text names a penalty, an investigation or an incident
#     and its outcome, a deleted lap, a warning, a restart or a resumption.
# What it leaves out is routine traffic: blue flags (29% of all messages),
# sector yellow/double-yellow/clear flags, DRS enable/disable, green lights,
# "track clear", and housekeeping text (pit exit open/closed, risk of rain).
_NOTABLE_FLAGS = {"RED", "CHEQUERED", "BLACK AND WHITE"}
_NOTABLE_CATEGORIES = {"SafetyCar", "CarEvent"}
_NOTABLE_TEXT = (
    "PENALTY", "INVESTIGATION", "NOTED", "REVIEWED", "DELETED", "SAFETY CAR",
    "RED FLAG", "CHEQUERED", "RESUME", "RESTART", "WARNING",
)


def is_notable_message(message: dict) -> bool:
    """True for a record from `extract_race_control_messages` that a
    session-wide read keeps by default (see the rule above)."""
    if message["category"] in _NOTABLE_CATEGORIES or message["flag"] in _NOTABLE_FLAGS:
        return True
    text = message["message"]
    return any(marker in text for marker in _NOTABLE_TEXT)
