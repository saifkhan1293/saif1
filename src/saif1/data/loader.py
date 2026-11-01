"""Session loading from FastF1, wrapped with clear error handling.

FastF1 itself is tolerant of bad input in ways that can silently produce
the wrong data - its own event matching fuzzy-matches unrecognized event
names to the closest known event instead of raising an error, and only
logs a warning. When request.event is given, this module resolves it
through saif1.data.event_resolution first, which requires an unambiguous,
confident match before any session is loaded, then requests the session
by validated round number so FastF1's fuzzy matcher is never invoked. When
request.round_number is given instead, event-name resolution is skipped
entirely - a round number is unambiguous by construction, so there is
nothing to resolve.
"""

from __future__ import annotations

import logging

import fastf1
from fastf1.core import Session

from saif1.config import SessionRequest
from saif1.data.cache import enable_cache
from saif1.data import livetiming_guard
from saif1.data.event_resolution import resolve_event
from saif1.data.speed_trap_capture import capture_pre_fill_speed_traps
from saif1.exceptions import FirstLapTimesUnavailableError, SessionNotFetched, SessionNotFoundError

logger = logging.getLogger(__name__)

# Values of the `lap1_times_source` a loaded session is stamped with (and
# persistence.py writes into provenance):
#   "ergast"         - the Race's lap-1 lap times were filled from Ergast/Jolpica
#   "unavailable"    - that fill failed or was partial; lap-1 times are missing
#   "not_applicable" - FastF1 only attempts the fill for Race sessions
#                      (Sprints never get it, and never have)
LAP1_SOURCE_ERGAST = "ergast"
LAP1_SOURCE_UNAVAILABLE = "unavailable"
LAP1_SOURCE_NOT_APPLICABLE = "not_applicable"

# FastF1 (core.Session._add_first_lap_time_from_ergast) swallows every failure
# of that fill - a network error, an empty response, a per-driver failure -
# and reports it only as a WARNING on its own logger. These are its messages;
# matching them is how a silent failure becomes a detectable one.
_LAP1_FILL_FAILURE_MARKERS = (
    "Failed to add first lap time from Ergast",
    "Cannot load lap times for first lap from Ergast",
)


class _FirstLapFillWatcher(logging.Handler):
    """Collects FastF1's own warnings about the first-lap fill."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.failures: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if any(marker in message for marker in _LAP1_FILL_FAILURE_MARKERS):
            self.failures.append(message)


def _lap1_times_source(session: Session, watcher: _FirstLapFillWatcher) -> str:
    """Decide the state from BOTH signals: FastF1's failure warnings, and
    the data itself (a Race in which no driver has any lap-1 lap time did not
    get the fill, whatever was or was not logged)."""
    if session.name != "Race":
        return LAP1_SOURCE_NOT_APPLICABLE
    if watcher.failures:
        return LAP1_SOURCE_UNAVAILABLE
    laps = session.laps
    if laps is None or laps.empty:
        return LAP1_SOURCE_UNAVAILABLE
    first_laps = laps[laps["LapNumber"] == 1]
    if first_laps.empty or first_laps["LapTime"].notna().sum() == 0:
        return LAP1_SOURCE_UNAVAILABLE
    return LAP1_SOURCE_ERGAST


def _raise_if_not_fetched(request: SessionRequest, resolved_name: str, cause) -> None:
    """If this load tried to reach the F1 live-timing archive (and was refused), the session's data is not in the
    cache: raise SessionNotFetched, which ingestion reports as `awaiting_fetch` - not a failure and not an outage."""
    urls = livetiming_guard.refused_urls()
    if not urls:
        return
    raise SessionNotFetched(
        f"{request.year} '{resolved_name}' ({request.session_type}) is not in the local cache "
        f"({len(urls)} live-timing request(s) refused, e.g. {urls[0]}). F1's archive needs a signed-in account, so "
        "it is never contacted here: fetch the session with scripts/fetch_session.py."
    ) from cause


def load_session(
    request: SessionRequest,
    *,
    laps: bool = True,
    telemetry: bool = False,
    weather: bool = True,
    messages: bool = True,
    allow_missing_lap1_times: bool = False,
) -> Session:
    """Load a completed F1 session via FastF1.

    Args:
        request: Identifies the year, event, and session type to load.
        laps: Whether to load lap-by-lap timing data.
        telemetry: Whether to load car telemetry. Defaults to False since
            it is large (tens of MB per session) and not required by the
            Phase 1 analytical functions, which work off lap-level data.
        weather: Whether to load weather data.
        messages: Whether to load race control messages (flags, penalties).
        allow_missing_lap1_times: FastF1 adds each Race driver's lap-1 lap
            time from Ergast/Jolpica with a network call whose failure it
            only logs as a warning. By default a Race for which that fill
            did not succeed raises FirstLapTimesUnavailableError, so a file
            silently missing data that another run would include can never
            be persisted by accident. Pass True to load it anyway; the
            session is stamped `lap1_times_source="unavailable"` so a
            persisted file says which state it is in.

    Returns:
        A loaded fastf1.core.Session.

    Raises:
        SessionNotFoundError: If the event/session cannot be located, has
            not occurred yet, or FastF1 fails to load its data.
    """
    enable_cache()
    # Never ask F1's live-timing archive for anything: it needs a signed-in account (see data/livetiming_guard.py).
    # Cache hits are untouched; a session whose data is not cached is reported as SessionNotFetched below.
    livetiming_guard.block_livetiming()
    livetiming_guard.reset()

    if request.round_number is not None:
        # Round number is unambiguous by construction - no schedule fetch
        # or name resolution needed, and FastF1's fuzzy matcher is never
        # invoked (get_session with an int round takes a deterministic
        # schedule-lookup path, not the string fuzzy-match path).
        try:
            session = fastf1.get_session(request.year, request.round_number, request.session_type)
        except Exception as exc:
            raise SessionNotFoundError(
                f"Could not resolve session: {request.year} round "
                f"{request.round_number} ({request.session_type}). "
                f"Underlying error: {exc}"
            ) from exc
        resolved_name = session.event.get("EventName", f"round {request.round_number}")
    else:
        try:
            schedule = fastf1.get_event_schedule(request.year, include_testing=False)
        except Exception as exc:
            raise SessionNotFoundError(
                f"Could not load the {request.year} event schedule. Underlying "
                f"error: {exc}"
            ) from exc

        # Raises SessionNotFoundError itself on no/ambiguous match -
        # resolution must be unambiguous and confident before any session
        # is requested.
        resolved = resolve_event(schedule, request.event, request.year)
        resolved_name = resolved.event_name

        try:
            session = fastf1.get_session(request.year, resolved.round_number, request.session_type)
        except Exception as exc:
            raise SessionNotFoundError(
                f"Could not resolve session: {request.year} round "
                f"{resolved.round_number} '{resolved_name}' ({request.session_type}). "
                f"Underlying error: {exc}"
            ) from exc

    watcher = _FirstLapFillWatcher()
    fastf1_logger = logging.getLogger("fastf1")
    fastf1_logger.addHandler(watcher)
    try:
        with capture_pre_fill_speed_traps() as speed_trap_capture:
            session.load(laps=laps, telemetry=telemetry, weather=weather, messages=messages)
    except Exception as exc:
        _raise_if_not_fetched(request, resolved_name, exc)
        raise SessionNotFoundError(
            f"Session data could not be loaded for {request.year} "
            f"'{resolved_name}' ({request.session_type}). This session may "
            f"not have occurred yet, or FastF1/F1 timing data is "
            f"unavailable for it. Underlying error: {exc}"
        ) from exc
    finally:
        fastf1_logger.removeHandler(watcher)
    _raise_if_not_fetched(request, resolved_name, None)    # FastF1 swallows most load failures; the refusal record does not

    if not laps:
        return session

    if session.laps is None or session.laps.empty:
        raise SessionNotFoundError(
            f"Session {request.year} '{resolved_name}' ({request.session_type}) "
            "loaded but contains no lap data."
        )

    # The unfilled speed-trap feed (FastF1 forward-fills it in place), so persistence can record what was
    # carried forward. Raises SpeedTrapCaptureError rather than letting a session persist wrong provenance.
    session.speed_trap_raw = speed_trap_capture.require()

    source = _lap1_times_source(session, watcher)
    session.lap1_times_source = source
    if source == LAP1_SOURCE_UNAVAILABLE:
        detail = "; ".join(watcher.failures) or "no lap-1 lap time present for any driver"
        if not allow_missing_lap1_times:
            raise FirstLapTimesUnavailableError(
                f"{request.year} '{resolved_name}' ({request.session_type}): FastF1 could not add the "
                f"first-lap times from Ergast/Jolpica ({detail}). The result would silently lack "
                "lap-1 data that another run would include. Retry when the network is available, "
                "or pass allow_missing_lap1_times=True (--allow-missing-lap1-times) to persist it "
                'explicitly marked lap1_times_source="unavailable".'
            )
        logger.warning("%s %s: lap-1 times UNAVAILABLE (allowed explicitly): %s", request.year, resolved_name, detail)

    logger.info(
        "Loaded %s %s (%s): %d laps across %d drivers",
        request.year,
        resolved_name,
        request.session_type,
        len(session.laps),
        len(session.drivers),
    )
    return session
