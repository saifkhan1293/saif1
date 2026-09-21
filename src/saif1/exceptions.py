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
