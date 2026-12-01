"""Shared fixtures: synthetic Laps data so analysis tests run offline and
fast, without hitting the FastF1 API.
"""

from __future__ import annotations

import ipaddress
import socket
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastf1.core import Laps


def blocked_import_script(blocked_packages: list[str], body: str) -> str:
    """A fresh-interpreter script that installs a meta-path finder refusing each of `blocked_packages` (and their submodules), then runs `body`."""
    src_dir = Path(__file__).resolve().parents[1] / "src"
    lines = [
        "import sys",
        f"sys.path.insert(0, {str(src_dir)!r})",
        f"_blocked = {blocked_packages!r}",
        "class _BlockImports:",
        "    def find_spec(self, name, path, target=None):",
        "        if any(name == b or name.startswith(b + '.') for b in _blocked):",
        "            raise ImportError(name + ' blocked for this test')",
        "        return None",
        "sys.meta_path.insert(0, _BlockImports())",
    ]
    return "\n".join(lines) + "\n" + body


def assert_importable_with_blocked(module_to_import: str, blocked_packages: list[str]) -> None:
    """Assert `import module_to_import` succeeds in a fresh subprocess with
    each of `blocked_packages` (and any of their submodules) blocked at the
    meta-path level - i.e. as if that package were not installed at all.

    Shared by the agent-layer module-boundary tests: saif1.agent.tools and
    saif1.agent.adapter must stay importable with EITHER fastf1 or
    anthropic blocked (they must never transitively require either), and
    saif1.agent.investigator must stay importable with fastf1 blocked (it
    only needs anthropic). Runs in a subprocess, not an in-process
    sys.modules patch, so a failure can never leak into another test.
    """
    script = blocked_import_script(blocked_packages, f"import {module_to_import}\nprint('OK')\n")
    # Generous on purpose. This limit exists ONLY to stop a genuinely hung
    # subprocess wedging the suite forever - it asserts nothing about speed, and
    # a slow import is not a failure. At 30s it flaked: one of these imports
    # takes ~14s cold on a 2-core machine, and under a full-suite run a
    # different one of the 26 call sites crossed 30s on each of two consecutive
    # runs (test_question_mode, then test_milestone3_tools - both passed in
    # isolation). A timeout here must mean "hung", never "the machine was busy".
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    assert "OK" in result.stdout


# ---------------------------------------------------------------------------------------------------------------------------------------
# NO OUTBOUND NETWORK DURING TESTS.
#
# A full-suite run once hung for a day on a transient network call (776 s of CPU against 24 h of wall clock) and produced nothing. The suite is meant to be a
# function of the repository and the cache alone: this guard makes any attempt to resolve or connect to a non-loopback host FAIL LOUDLY AND NAME THE HOST, no
# matter which library makes it. FastF1's own offline_mode is deliberately NOT used: it would also block Jolpica and the schedule (see
# data/livetiming_guard.py) and, on a cache miss, it does not raise - it reads back EMPTY, and a test that passes against an empty read is worse than one that hangs.
#
# Two layers, because application code often catches Exception and carries on: (1) the socket call raises UnexpectedNetworkAccess at the moment of the attempt;
# (2) the attempt is also RECORDED, and an autouse fixture fails the test afterwards even if something swallowed the exception. Loopback (localhost, 127.0.0.0/8, ::1,
# the TestClient host) and Unix sockets are allowed. Subprocesses are not covered by an in-process patch.
# ---------------------------------------------------------------------------------------------------------------------------------------

class UnexpectedNetworkAccess(AssertionError):
    """A test tried to reach a non-loopback host."""


_LOCAL_NAMES = {"localhost", "testserver", "127.0.0.1", "::1", "::ffff:127.0.0.1"}
_network_attempts: list[str] = []


def _is_local(host) -> bool:
    if host is None or host == "":
        return True                                                    # a bind/any-address call, not a destination
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if not isinstance(host, str):
        return True                                                    # not a name or an address we can judge (e.g. an int); let the real call decide
    if host.lower() in _LOCAL_NAMES:
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False


def _refuse(kind: str, host, port=None) -> None:
    where = f"{host}:{port}" if port is not None else str(host)
    message = f"UNEXPECTED NETWORK ACCESS in a test: {kind} {where!r}. Tests must run offline; stub the call or read the cache."
    _network_attempts.append(message)
    raise UnexpectedNetworkAccess(message)


@pytest.fixture(scope="session", autouse=True)
def _no_outbound_network():
    real_getaddrinfo, real_connect, real_connect_ex = socket.getaddrinfo, socket.socket.connect, socket.socket.connect_ex

    def getaddrinfo(host, *args, **kwargs):
        if not _is_local(host):
            _refuse("DNS lookup of", host)
        return real_getaddrinfo(host, *args, **kwargs)

    def _destination(address):
        return (address[0], address[1] if len(address) > 1 else None) if isinstance(address, tuple) else (None, None)

    def connect(self, address):
        host, port = _destination(address)
        if self.family != getattr(socket, "AF_UNIX", object()) and not _is_local(host):
            _refuse("connection to", host, port)
        return real_connect(self, address)

    def connect_ex(self, address):
        host, port = _destination(address)
        if self.family != getattr(socket, "AF_UNIX", object()) and not _is_local(host):
            _refuse("connection to", host, port)
        return real_connect_ex(self, address)

    socket.getaddrinfo, socket.socket.connect, socket.socket.connect_ex = getaddrinfo, connect, connect_ex
    try:
        yield
    finally:
        socket.getaddrinfo, socket.socket.connect, socket.socket.connect_ex = real_getaddrinfo, real_connect, real_connect_ex


@pytest.fixture(autouse=True)
def _fail_a_test_that_attempted_network_even_if_the_error_was_swallowed(request):
    before = len(_network_attempts)
    yield
    attempts = _network_attempts[before:]
    if attempts and "allow_network_attempts" not in request.keywords:
        pytest.fail("this test attempted network access, even if the error was caught inside the code under test:" + chr(10) + "  " + (chr(10) + "  ").join(attempts), pytrace=False)


def _td(seconds: float | None) -> pd.Timedelta:
    return pd.NaT if seconds is None else pd.to_timedelta(seconds, unit="s")


def make_laps(rows: list[dict]) -> Laps:
    """Build a minimal, well-formed Laps object from plain dicts.

    Each row may omit any column; sensible defaults are filled in so the
    pick_* quality-filter methods (which expect these columns to exist)
    work correctly.
    """
    defaults = {
        "Time": pd.NaT,
        "Driver": "XXX",
        "DriverNumber": "0",
        "LapTime": None,
        "LapNumber": 1,
        "Stint": 1,
        "PitInTime": None,
        "PitOutTime": None,
        "Compound": "MEDIUM",
        "TyreLife": 1,
        "FreshTyre": True,
        "Team": "Test Team",
        "TrackStatus": "1",
        "Position": None,
        "Deleted": False,
        "DeletedReason": "",
        "IsAccurate": True,
        # FastF1's speed-trap columns (NaN = no value), present on every real Laps
        "SpeedI1": float("nan"),
        "SpeedI2": float("nan"),
        "SpeedFL": float("nan"),
        "SpeedST": float("nan"),
    }

    built_rows = []
    for row in rows:
        merged = {**defaults, **row}
        merged["LapTime"] = _td(merged["LapTime"])
        merged["PitInTime"] = _td(merged["PitInTime"])
        merged["PitOutTime"] = _td(merged["PitOutTime"])
        built_rows.append(merged)

    # Explicit columns so an empty `rows` list still yields a DataFrame
    # with the columns pick_*() methods expect, instead of a zero-column
    # frame that raises KeyError on first access.
    df = pd.DataFrame(built_rows, columns=list(defaults.keys()))
    return Laps(df)


@pytest.fixture
def two_driver_race_laps() -> Laps:
    """Ten green-flag racing laps each for two drivers, VER slightly
    faster than HAM, with one pit stop each and one deleted lap for HAM.
    """
    rows = []
    for lap in range(1, 11):
        rows.append(
            {
                "Driver": "VER",
                "DriverNumber": "1",
                "LapNumber": lap,
                "LapTime": 90.0 + (lap * 0.01),
                "Stint": 1 if lap <= 5 else 2,
                "Compound": "SOFT" if lap <= 5 else "HARD",
                "TyreLife": lap if lap <= 5 else lap - 5,
                "PitInTime": 90.0 * lap if lap == 5 else None,
                "PitOutTime": 90.0 * lap + 24 if lap == 6 else None,
                "Position": 1,
            }
        )
    for lap in range(1, 11):
        rows.append(
            {
                "Driver": "HAM",
                "DriverNumber": "44",
                "LapNumber": lap,
                "LapTime": 91.0 + (lap * 0.01),
                "Stint": 1 if lap <= 6 else 2,
                "Compound": "SOFT" if lap <= 6 else "HARD",
                "TyreLife": lap if lap <= 6 else lap - 6,
                "PitInTime": 91.0 * lap if lap == 6 else None,
                "PitOutTime": 91.0 * lap + 25 if lap == 7 else None,
                "Position": 2,
                "Deleted": lap == 3,
                "DeletedReason": "TRACK LIMITS" if lap == 3 else "",
            }
        )
    return make_laps(rows)
