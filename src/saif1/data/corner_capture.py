"""The ONLY FastF1-touching step of the corner markers: read the circuit key a cached session recorded, and the third-party corner list for it.

OFFLINE BY DEFAULT. The corner list comes from MultiViewer's public API (api.multiviewer.app) through fastf1.mvapi.get_circuit_info - NOT through
Session.get_circuit_info(), which needs telemetry only to fill a Distance column we do not use (we project onto OUR outline). The response is cached by FastF1's
HTTP cache, so with the cache on disk and offline mode on this makes no request; an uncached circuit then fails loudly instead of reaching the network.
No F1 account, token or sign-in is involved anywhere in this path.
"""

from __future__ import annotations

import pickle
from pathlib import Path


class CornerSourceError(RuntimeError):
    pass


def circuit_from_session_info(cache_dir: Path, year: int, session_date: str, event_name: str) -> dict:
    """{key, short_name} from the session_info.ff1pkl FastF1 cached for that race (Meeting.Circuit.Key). The file survives the removal of the raw telemetry."""
    root = Path(cache_dir) / str(year)
    hits = sorted(root.glob(f"{session_date}_*/{session_date}_*/session_info.ff1pkl"))
    if len(hits) != 1:
        raise CornerSourceError(f"expected exactly one cached session_info for {year} {session_date}, found {len(hits)} in {root}")
    with open(hits[0], "rb") as fh:                              # FastF1's own cache file, written by FastF1
        info = pickle.load(fh)["data"]
    meeting = info["Meeting"]
    if meeting.get("Name") != event_name:
        raise CornerSourceError(f"the cached session_info is for {meeting.get('Name')!r}, not {event_name!r}")
    circuit = meeting["Circuit"]
    return {"key": int(circuit["Key"]), "short_name": str(circuit["ShortName"])}


def fetch_corner_rows(cache_dir: Path, year: int, circuit_key: int, *, offline: bool = True) -> dict:
    """{rows: [{number, letter, x, y, angle}], rotation, fastf1_version}. With offline=True (default) a response that is not already cached raises."""
    import fastf1  # noqa: PLC0415
    from fastf1.mvapi import get_circuit_info  # noqa: PLC0415

    fastf1.Cache.enable_cache(str(cache_dir))
    if offline:
        fastf1.Cache.offline_mode(True)
    try:
        ci = get_circuit_info(year=year, circuit_key=circuit_key)
    except AttributeError as exc:
        if offline and "decode" in str(exc):
            # FastF1 bug: in offline mode an uncached URL comes back as a 504 "Not Cached" response with content=None, and get_circuit's own debug line calls
            # .decode() on it before it can return None. The behaviour is safe (nothing is fetched); only the message is misleading, so say what actually happened.
            raise CornerSourceError(f"the corner list for circuit {circuit_key} ({year}) is not in the cache; run once with --online to fetch and cache it (a public API, no sign-in)") from exc
        raise CornerSourceError(f"could not read the corner list for circuit {circuit_key} ({year}): {type(exc).__name__}: {exc}") from exc
    except Exception as exc:  # noqa: BLE001 - whatever the transport raises, the caller is told what was being read
        raise CornerSourceError(f"could not read the corner list for circuit {circuit_key} ({year}){' offline' if offline else ''}: {type(exc).__name__}: {exc}") from exc
    if ci is None or ci.corners is None or len(ci.corners) == 0:
        raise CornerSourceError(f"no corner list for circuit {circuit_key} ({year}){' in the cache' if offline else ''}")
    rows = [{"number": int(r.Number), "letter": (str(r.Letter).strip() or None), "x": float(r.X), "y": float(r.Y), "angle": float(r.Angle)} for r in ci.corners.itertuples()]
    return {"rows": rows, "rotation": float(ci.rotation), "fastf1_version": fastf1.__version__}
