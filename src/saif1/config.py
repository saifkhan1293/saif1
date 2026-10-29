"""Project-wide configuration for SAIF1."""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Where FastF1's on-disk cache lives. The cache is IRREPLACEABLE: F1's live-timing archive now needs an
# authenticated account (unauthenticated requests get a 401, even for races already ingested), so the
# cached raw data cannot simply be re-downloaded. In a recovery it may have to be mounted from somewhere
# else, which should not require a code edit: set SAIF1_CACHE_DIR. Read once, when this module is imported -
# restart the process after changing it.
CACHE_DIR_ENV = "SAIF1_CACHE_DIR"


def resolve_cache_dir(environ=None) -> Path:
    """SAIF1_CACHE_DIR if set to a non-blank value, else <repo>/data/cache."""
    raw = ((environ if environ is not None else os.environ).get(CACHE_DIR_ENV) or "").strip()
    return Path(raw).expanduser() if raw else PROJECT_ROOT / "data" / "cache"


CACHE_DIR_FROM_ENV = bool((os.environ.get(CACHE_DIR_ENV) or "").strip())
DEFAULT_CACHE_DIR = resolve_cache_dir()
# Deliberately defined here, not in persistence.py: config.py has no
# fastf1 dependency, so any module that only needs to know where
# persisted results live (e.g. aggregation.py) can get this path without
# transitively importing fastf1 - see aggregation.py's module docstring
# for why that boundary matters (persisted JSON is meant to be the clean
# interface to everything downstream of analysis, not something that
# drags the ingestion library along with it).
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "data" / "results"

# FastF1 session-type identifiers as accepted by fastf1.get_session().
VALID_SESSION_TYPES = {"FP1", "FP2", "FP3", "Q", "S", "SQ", "R"}

# Every Compound value FastF1 is known to emit, determined empirically -
# NOT hand-written from assumption - by reading fastf1.plotting's own
# per-season Constants[year].compound_colors keys for every year FastF1
# defines them (2018-2025 at time of writing), then cross-checked by
# loading real sessions across compound-naming eras: 2018 Monaco/Abu Dhabi
# (HYPERSOFT/SUPERSOFT/ULTRASOFT), 2018/2019 German GP (wet races, for
# INTERMEDIATE/WET), and 2021/2024 Bahrain (current SOFT/MEDIUM/HARD
# naming). "UNKNOWN" and "TEST-UNKNOWN" are genuine FastF1-emitted values
# (FastF1 itself reporting it doesn't know the compound), not errors -
# see normalize_compound() below for how a truly-unrecognized value (e.g.
# the literal string "None", observed in real 2023 Canadian GP data) is
# distinguished from these.
KNOWN_TYRE_COMPOUNDS = {
    "SOFT", "MEDIUM", "HARD",  # current era (2019+) relative naming
    "HYPERSOFT", "ULTRASOFT", "SUPERSOFT", "SUPERHARD",  # 2018 absolute naming
    "INTERMEDIATE", "WET",
    "UNKNOWN", "TEST-UNKNOWN",  # FastF1's own "don't know" sentinels
}

# The subset of KNOWN_TYRE_COMPOUNDS that represents an actual physical
# tyre choice, for analyses that rank/compare compound pace - UNKNOWN and
# TEST-UNKNOWN are legitimate FastF1 values but not a "compound" in that
# sense, so they're excluded from pace ranking without being treated as
# unrecognized/invalid data.
RANKABLE_COMPOUNDS = KNOWN_TYRE_COMPOUNDS - {"UNKNOWN", "TEST-UNKNOWN"}

# Sentinel for a non-null Compound value that isn't in KNOWN_TYRE_COMPOUNDS
# at all - i.e. SAIF1 doesn't recognize it, as opposed to FastF1 reporting
# it doesn't know (that's "UNKNOWN"/"TEST-UNKNOWN", both real FastF1
# values passed through unchanged). Never invented from missing data - see
# normalize_compound().
UNRECOGNIZED_COMPOUND = "UNRECOGNIZED"


def normalize_compound(value) -> Optional[str]:
    """Validate a raw Compound value against FastF1's known vocabulary.

    Returns:
        The value unchanged if it's a real FastF1 compound (including its
        own "UNKNOWN"/"TEST-UNKNOWN" sentinels), UNRECOGNIZED_COMPOUND if
        a non-null value is present but not recognized (e.g. corrupted
        data), or None if the value is genuinely missing (NaN).
    """
    if pd.isna(value):
        return None
    if value in KNOWN_TYRE_COMPOUNDS:
        return value
    return UNRECOGNIZED_COMPOUND


def slugify(text: str) -> str:
    """Transliterate to ASCII (not strip) before slugifying, so an accented
    event name degrades gracefully - "São Paulo Grand Prix" becomes
    "sao-paulo-grand-prix", not "s-o-paulo-grand-prix". NFKD decomposition
    splits an accented character into its base letter plus a combining
    mark; encoding to ASCII with errors dropped then discards only the
    mark, keeping the base letter.

    Lives here rather than in persistence.py (its original home) because
    it's pure string manipulation with no fastf1 dependency, and
    agent/investigator.py needs the identical slug logic for findings
    filenames without pulling in fastf1 to get it - same reasoning as
    DEFAULT_RESULTS_DIR living here. persistence.result_filename and any
    agent-findings filename both depend on this producing the same slug
    for the same event name - see test_result_filename_is_stable_for_known_events.
    """
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = text.strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "-", slug)
    return slug.strip("-")


@dataclass(frozen=True)
class SessionRequest:
    """Identifies a single F1 session to load, by event name OR round
    number - exactly one of the two must be given.

    Attributes:
        year: Championship year, e.g. 2024.
        event: Event name, e.g. "Bahrain Grand Prix". Resolved against
            FastF1's event schedule via saif1.data.event_resolution's
            confidence-gated matcher (see that module for the exact
            resolution rules - never silently fuzzy-accepted).
        round_number: Schedule round number, e.g. 1. Unambiguous by
            construction, so it bypasses event-name resolution entirely -
            prefer this over `event` whenever the caller already knows the
            round number (e.g. a batch job iterating a season's own
            schedule), rather than round-tripping an already-known-correct
            identifier through the name matcher. One real motivating case:
            in the 2024 season, "United States Grand Prix" and "Qatar
            Grand Prix" are both legitimate event names that a matcher can
            struggle with (three same-country US races; several other
            events' OfficialEventName carrying "Qatar Airways" sponsor
            text) - a caller that already has the round number sidesteps
            that entirely rather than depending on the matcher getting it
            right.
        session_type: One of VALID_SESSION_TYPES. Defaults to "R" (Race).
    """

    year: int
    event: Optional[str] = None
    round_number: Optional[int] = None
    session_type: str = "R"

    def __post_init__(self) -> None:
        if self.session_type.upper() not in VALID_SESSION_TYPES:
            raise ValueError(
                f"Unknown session_type '{self.session_type}'. "
                f"Expected one of: {sorted(VALID_SESSION_TYPES)}"
            )
        if (self.event is None) == (self.round_number is None):
            raise ValueError(
                "SessionRequest requires exactly one of `event` or "
                "`round_number` - got "
                f"event={self.event!r}, round_number={self.round_number!r}."
            )
