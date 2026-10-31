"""Capture FastF1's speed-trap feed BEFORE its forward-fill, so the fill can be
recorded instead of being invisible (see analysis/speed_traps.py for why).

FastF1 builds the per-lap table in fastf1._api._extended_timing_data and then, in
Session._load_laps_data, forward-fills SpeedI1/I2/ST/FL IN PLACE. The only place
the unfilled values exist is the return value of that private function, so this
wraps it for the duration of one session load and keeps a plain-Python copy.

THIS IS A PRIVATE-API DEPENDENCY, and it fails LOUDLY by design. If a FastF1
upgrade renames the function, changes the frame's columns, or stops calling it,
a quiet failure would persist `carried_forward: 0` where the truth is thousands -
worse than not having the field. So: the function must exist, the frame must hold
the expected columns, and it must have been called exactly once, or load_session
raises SpeedTrapCaptureError. (FastF1 swallows exceptions raised inside its load
steps, so the wrapper records its own failure and `require()` raises it afterwards.)

The wrapper swaps a module attribute, so it is not safe to run two session loads
concurrently in one process. Ingestion and the scripts load sessions one at a time.
"""

from __future__ import annotations

import contextlib
from typing import Iterator, Optional

import fastf1._api as _api

from saif1.analysis.speed_traps import RAW_REQUIRED_COLUMNS, TRAP_COLUMNS, TRAP_KEYS
from saif1.exceptions import SpeedTrapCaptureError

_TARGET = "_extended_timing_data"


class SpeedTrapCapture:
    def __init__(self) -> None:
        self.calls = 0
        self.rows: Optional[list[dict]] = None
        self.error: Optional[Exception] = None

    def require(self) -> list[dict]:
        """The captured rows, or SpeedTrapCaptureError saying why there are none."""
        if self.error is not None:
            raise SpeedTrapCaptureError(f"could not read FastF1's pre-fill speed-trap feed: {self.error}") from self.error
        if self.calls != 1 or self.rows is None:
            raise SpeedTrapCaptureError(
                f"expected FastF1 to call {_TARGET} exactly once while loading laps, but it was called {self.calls} "
                "time(s). FastF1's internals have changed; the speed-trap provenance cannot be derived."
            )
        return self.rows


def rows_from_frame(frame) -> list[dict]:
    """The pre-fill frame as plain dicts: driver_number, lap, st, i1, i2, fl."""
    missing = [c for c in RAW_REQUIRED_COLUMNS if c not in getattr(frame, "columns", [])]
    if missing:
        raise SpeedTrapCaptureError(f"FastF1's timing frame lacks the expected column(s) {missing}")
    rows = []
    for _, r in frame[list(RAW_REQUIRED_COLUMNS)].iterrows():
        row = {"driver_number": str(r["Driver"]), "lap": int(r["NumberOfLaps"])}
        for key in TRAP_KEYS:
            v = r[TRAP_COLUMNS[key]]
            row[key] = None if v != v else float(v)   # NaN -> None
        rows.append(row)
    return rows


@contextlib.contextmanager
def capture_pre_fill_speed_traps() -> Iterator[SpeedTrapCapture]:
    original = getattr(_api, _TARGET, None)
    if not callable(original):
        raise SpeedTrapCaptureError(f"fastf1._api.{_TARGET} no longer exists; the speed-trap fill cannot be recorded.")
    capture = SpeedTrapCapture()

    def wrapper(*args, **kwargs):
        result = original(*args, **kwargs)
        capture.calls += 1
        try:
            capture.rows = rows_from_frame(result[0])
        except Exception as exc:  # noqa: BLE001 - FastF1 would swallow it; require() re-raises it
            capture.error = exc
        return result

    setattr(_api, _TARGET, wrapper)
    try:
        yield capture
    finally:
        setattr(_api, _TARGET, original)
