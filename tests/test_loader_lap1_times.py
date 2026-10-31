"""The first-lap-times Ergast fill: FastF1 fails it silently (a WARNING, no
exception), SAIF1 must not. Tests drive data.loader.load_session with a fake
FastF1 session - no network, no FastF1 session load."""

from __future__ import annotations

import contextlib
import logging

import pandas as pd
import pytest

from saif1.config import SessionRequest
from saif1.data import loader
from saif1.exceptions import FirstLapTimesUnavailableError
from saif1.persistence import build_session_result
from tests.conftest import make_laps
from tests.test_persistence import _make_fake_session

_FASTF1_CORE_LOGGER = "fastf1.core"


class _FakeLoadedSession:
    """Stands in for fastf1.core.Session: load() optionally emits the same
    WARNING FastF1 emits when its Ergast fill fails."""

    def __init__(self, name: str, lap1_time: float | None, warning: str | None = None):
        self.name = name
        self.event = pd.Series({"EventName": "Test Grand Prix"})
        self.drivers = ["1"]
        self._warning = warning
        rows = [{"Driver": "AAA", "LapNumber": lap, "LapTime": 90.0 if lap > 1 or lap1_time is None else lap1_time} for lap in (1, 2, 3)]
        if lap1_time is None:
            rows[0]["LapTime"] = None
        self.laps = make_laps(rows)

    def load(self, **kwargs):
        if self._warning:
            logging.getLogger(_FASTF1_CORE_LOGGER).warning(self._warning)


@contextlib.contextmanager
def _fake_capture():
    class _C:
        @staticmethod
        def require():
            return []

    yield _C()


@pytest.fixture
def patched(monkeypatch):
    holder = {}
    monkeypatch.setattr(loader, "enable_cache", lambda: None)
    # The fake session never calls FastF1's timing function, so stand in for the pre-fill capture
    # (its own loud failure modes are tested in tests/test_speed_traps.py).
    monkeypatch.setattr(loader, "capture_pre_fill_speed_traps", _fake_capture)
    monkeypatch.setattr(loader.fastf1, "get_session", lambda *a, **k: holder["session"])
    return holder


def _request():
    return SessionRequest(year=2024, round_number=13, session_type="R")


def test_successful_fill_is_stamped_ergast(patched):
    patched["session"] = _FakeLoadedSession("Race", lap1_time=93.24)
    session = loader.load_session(_request())
    assert session.lap1_times_source == "ergast"


def test_a_logged_ergast_failure_is_detected_and_refused_by_default(patched):
    patched["session"] = _FakeLoadedSession("Race", 93.24, warning="Failed to add first lap time from Ergast!")
    with pytest.raises(FirstLapTimesUnavailableError) as excinfo:
        loader.load_session(_request())
    assert "Ergast" in str(excinfo.value) and "allow_missing_lap1_times" in str(excinfo.value)


def test_the_empty_response_warning_is_detected_too(patched):
    patched["session"] = _FakeLoadedSession(
        "Race", 93.24, warning="Cannot load lap times for first lap from Ergast. Timing data is not available for this session."
    )
    with pytest.raises(FirstLapTimesUnavailableError):
        loader.load_session(_request())


def test_a_race_with_no_lap1_times_at_all_is_unavailable_even_without_a_warning(patched):
    patched["session"] = _FakeLoadedSession("Race", lap1_time=None)
    with pytest.raises(FirstLapTimesUnavailableError):
        loader.load_session(_request())


def test_explicit_flag_persists_it_marked_unavailable(patched):
    patched["session"] = _FakeLoadedSession("Race", 93.24, warning="Failed to add first lap time from Ergast!")
    session = loader.load_session(_request(), allow_missing_lap1_times=True)
    assert session.lap1_times_source == "unavailable"


def test_sprint_is_not_applicable_never_refused(patched):
    patched["session"] = _FakeLoadedSession("Sprint", lap1_time=None)
    session = loader.load_session(SessionRequest(year=2024, round_number=6, session_type="S"))
    assert session.lap1_times_source == "not_applicable"


def test_unrelated_fastf1_warnings_do_not_trigger_it(patched):
    patched["session"] = _FakeLoadedSession("Race", 93.24, warning="Failed to load weather data!")
    assert loader.load_session(_request()).lap1_times_source == "ergast"


def test_watcher_is_removed_after_the_load(patched):
    patched["session"] = _FakeLoadedSession("Race", 93.24)
    before = list(logging.getLogger("fastf1").handlers)
    loader.load_session(_request())
    assert list(logging.getLogger("fastf1").handlers) == before


def test_provenance_carries_the_source_and_defaults_to_unknown():
    request = SessionRequest(year=2024, event="Test Grand Prix", session_type="R")
    fake = _make_fake_session()
    assert build_session_result(fake, request)["provenance"]["lap1_times_source"] == "unknown"
    fake.lap1_times_source = "unavailable"
    assert build_session_result(fake, request)["provenance"]["lap1_times_source"] == "unavailable"


def test_every_persisted_file_states_its_lap1_source_and_is_never_unavailable_or_unknown():
    import json

    from saif1.config import DEFAULT_RESULTS_DIR

    seen = {}
    for path in sorted(DEFAULT_RESULTS_DIR.glob("[0-9][0-9][0-9][0-9]_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        source = data["provenance"]["lap1_times_source"]
        seen[path.name] = source
        assert source == ("not_applicable" if data["session"]["session_type"] == "S" else "ergast"), path.name
    assert len(seen) >= 33  # the 33 originals plus the backfill
