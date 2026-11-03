"""Custom exceptions so callers get clear, actionable errors instead of
raw FastF1/pandas tracebacks."""


class SAIF1Error(Exception):
    """Base exception for all SAIF1-specific errors."""


class SessionNotFoundError(SAIF1Error):
    """Raised when a requested session could not be located or loaded."""


class DriverNotFoundError(SAIF1Error):
    """Raised when a requested driver has no data in the loaded session."""


class DataUnavailableError(SAIF1Error):
    """Raised when required timing/session data is missing or empty."""


class FirstLapTimesUnavailableError(DataUnavailableError):
    """Raised when FastF1's first-lap-time fill from Ergast/Jolpica did not
    succeed for a Race session. FastF1 reports that only as a logged warning;
    SAIF1 refuses to persist such a session unless the caller explicitly
    passes allow_missing_lap1_times."""


class SpeedTrapCaptureError(SAIF1Error):
    """Raised when the pre-fill speed-trap feed could not be captured while
    loading a session (the private FastF1 function it is read from is missing,
    changed shape, or was never called). Persisting speed-trap provenance
    without it would record a wrong "n_carried_forward: 0", so SAIF1 refuses."""


class SpeedTrapAssumptionError(SAIF1Error):
    """Raised when FastF1's speed-trap fill is not the plain forward-fill the
    persisted provenance is derived from (a measured value changed, or a filled
    value is not the driver's last measured one)."""


class PromotionRefused(SAIF1Error):
    """Raised when promoting a staged fetch into the real FastF1 cache would overwrite a file whose bytes
    differ, touch a protected directory, or otherwise damage the cache. Nothing is written when it is raised."""


class SessionNotFetched(DataUnavailableError):
    """Raised when loading a session would need the F1 live-timing archive because its data is not in the local
    cache. F1's archive now requires a signed-in account, so scheduled ingestion never contacts it: the session
    waits (outcome `awaiting_fetch`) until an interactive fetch (scripts/fetch_session.py) puts it in the cache."""


class MinisectorReconciliationError(SAIF1Error):
    """Raised when a session's minisector profiles do not reconcile: a lap's 25 durations do not sum to its telemetry
    span (a code error), or too many laps differ from their official lap time for the alignment to be trusted. The
    session is then refused rather than persisted with profiles that disagree with the timing data."""


class TelemetryNotCached(DataUnavailableError):
    """Raised when a session's raw car or position telemetry is not in the local cache (FastF1's offline mode reads it back
    empty rather than raising). Telemetry is fetched interactively (scripts/fetch_session.py --telemetry)."""
