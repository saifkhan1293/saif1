"""Product track, milestone 1: a minimal READ-ONLY service over the persisted
result files.

It SERVES the persisted JSON. It does not compute, derive, aggregate or filter
anything the analysis layer did not already produce: a session response is the
persisted file's bytes, returned unchanged. No writes, no auth, no database, no
agent or question endpoint.

Import discipline (same as saif1.agent.tools): this module must never import
fastf1, anthropic or openai - it needs only the standard library, fastapi and
saif1.config (tests/test_api.py runs the import with all three blocked).

The index holds path + metadata only (year, round, event name, session type,
event_date, session_date, location, country, schema_version, winner): each
file is parsed once, the first time it is seen, and its bytes are discarded. A
session is served by reading its file at request time. A newly ingested race
appears without a restart (directory-mtime check, see SessionStore).

`winner` and the other metadata fields are documented, with a real example and
the null case, in docs/api_contract.md.

    uvicorn saif1.api.app:app          (needs the optional `api` extra)
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Iterable, Optional

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware

from saif1.config import DEFAULT_RESULTS_DIR

logger = logging.getLogger(__name__)

# Local frontend development only. Never "*".
LOCAL_DEV_ORIGINS = (
    "http://localhost:3000", "http://127.0.0.1:3000",
    "http://localhost:5173", "http://127.0.0.1:5173",
)


class SessionStore:
    """The persisted sessions: an index of PATH + METADATA only. Each file is
    parsed once (when it first appears) for its metadata and the bytes are
    discarded; a session is served by reading its file at request time, so
    bytes served are always the file's current bytes.

    Refresh: the results directory's mtime is compared on every request (one
    stat call). If it changed - a file was added, removed or renamed, which is
    how ingestion changes it - the directory is rescanned and only files not yet
    indexed are parsed. A file overwritten IN PLACE does not change the
    directory mtime: its bytes are served fresh anyway, its indexed metadata is
    refreshed at the next directory change or restart (ingestion should write
    to a temp file and os.replace it, which does change the directory mtime).
    """

    def __init__(self, results_dir: Path) -> None:
        self._dir = Path(results_dir)
        self._paths: dict[tuple[int, int, str], Path] = {}
        self._meta: dict[tuple[int, int, str], dict] = {}
        self._known: dict[Path, Optional[tuple[int, int, str]]] = {}    # every file seen -> its key (None if not a session)
        self._dir_mtime: Optional[int] = None
        self._lock = threading.Lock()
        self.files_parsed = 0            # cumulative; lets tests prove nothing is re-parsed
        self.refresh(force=True)

    @staticmethod
    def _winner(drivers: list) -> Optional[dict]:
        """{driver, full_name} of the drivers[] row with finish_position == 1,
        or None. Computed here, in Python, from the persisted classification -
        never left to the frontend to derive. None means no row is classified
        1st (e.g. an abandoned race) - not observed in the current corpus, but
        the field stays nullable because a future session could produce one."""
        for d in drivers:
            if isinstance(d, dict) and d.get("finish_position") == 1:
                return {"driver": d.get("driver"), "full_name": d.get("full_name")}
        return None

    @staticmethod
    def _session_lap_count(drivers: list) -> Optional[int]:
        """The session's lap count, or None if it cannot be determined.

        No genuinely session-level lap count is persisted anywhere in the
        schema: race_pace[*].total_laps is per DRIVER (len(that driver's own
        laps)), and every other lap-indexed array is likewise keyed to one
        driver. Indexing race_pace[0] (the previous frontend approach) happens
        to work only because race_pace is ordered like drivers[] (see the
        Ordering guarantees table) and the winner - index 0 - always completes
        the full distance; it silently breaks if race_pace is ever empty, and
        it is coincidence, not a session-level fact, that makes it correct at
        all.

        This instead takes max(drivers[*].laps_completed) - still ultimately a
        per-driver field read across every driver, not a real session-level
        count either, but robust in the ways that matter: it does not depend
        on array order, does not single out one index, and drivers[] is
        always present (every session has a roster) where race_pace could in
        principle be empty. Verified equal to the winning driver's own
        laps_completed on all 107 currently persisted sessions - see
        docs/api_contract.md."""
        laps = [d.get("laps_completed") for d in drivers if isinstance(d, dict) and isinstance(d.get("laps_completed"), int)]
        return max(laps) if laps else None

    @staticmethod
    def _read_meta(path: Path) -> Optional[tuple[tuple[int, int, str], dict]]:
        try:
            doc = json.loads(path.read_bytes())
            session = doc["session"]
            drivers = doc.get("drivers", [])
            key = (int(session["year"]), int(session["round_number"]), str(session["session_type"]))
            meta = {
                "year": key[0], "round_number": key[1], "event_name": session["event_name"], "session_type": key[2],
                "event_date": session.get("event_date"), "session_date": session.get("session_date"),
                "location": session.get("location"), "country": session.get("country"),
                "schema_version": doc.get("schema_version"),
                "winner": SessionStore._winner(drivers),
                "session_lap_count": SessionStore._session_lap_count(drivers),
            }
            return key, meta
        except (ValueError, KeyError, TypeError, OSError):
            logger.warning("Skipping %s: not a persisted SAIF1 session result", path.name)
            return None

    def refresh(self, force: bool = False) -> bool:
        """Rescan if the directory changed since the last scan. True if it rescanned."""
        try:
            mtime = self._dir.stat().st_mtime_ns
        except OSError:
            mtime = None
        if not force and mtime == self._dir_mtime:
            return False
        with self._lock:
            if not force and mtime == self._dir_mtime:
                return False
            on_disk = set(self._dir.glob("*.json")) if self._dir.is_dir() else set()
            for path in on_disk - set(self._known):
                parsed = self._read_meta(path)
                self.files_parsed += 1
                if parsed is not None and parsed[0] in self._paths:
                    logger.warning("Skipping %s: duplicate of an already-indexed session %s", path.name, parsed[0])
                    parsed = None
                self._known[path] = parsed[0] if parsed else None
                if parsed:
                    self._paths[parsed[0]] = path
                    self._meta[parsed[0]] = parsed[1]
            for path in set(self._known) - on_disk:
                key = self._known.pop(path)
                if key is not None and self._paths.get(key) == path:
                    self._paths.pop(key, None)
                    self._meta.pop(key, None)
            self._dir_mtime = mtime
            return True

    def __len__(self) -> int:
        self.refresh()
        return len(self._paths)

    def years(self) -> list[int]:
        self.refresh()
        return sorted({k[0] for k in self._meta})

    def sessions(self, year: int) -> list[dict]:
        self.refresh()
        return [self._meta[k] for k in sorted(self._meta) if k[0] == year]

    def raw(self, year: int, round_number: int, session_type: str) -> Optional[bytes]:
        self.refresh()
        path = self._paths.get((year, round_number, session_type))
        if path is None:
            return None
        try:
            return path.read_bytes()
        except OSError:                      # removed between the index check and the read
            self.refresh(force=True)
            return None


def create_app(results_dir: Path = DEFAULT_RESULTS_DIR, cors_origins: Iterable[str] = LOCAL_DEV_ORIGINS) -> FastAPI:
    store = SessionStore(results_dir)
    app = FastAPI(title="SAIF1 read API", version="0.1.0", description="Read-only access to persisted SAIF1 session results.")
    app.add_middleware(CORSMiddleware, allow_origins=list(cors_origins), allow_methods=["GET"], allow_headers=[], allow_credentials=False)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "sessions": len(store)}

    @app.get("/seasons")
    def seasons() -> dict:
        return {"seasons": store.years()}

    @app.get("/seasons/{year}/sessions")
    def season_sessions(year: int) -> dict:
        sessions = store.sessions(year)
        if not sessions:
            raise HTTPException(status_code=404, detail=f"No persisted sessions for season {year}")
        return {"year": year, "sessions": sessions}

    @app.get("/sessions/{year}/{round_number}/{session_type}")
    def session(year: int, round_number: int, session_type: str) -> Response:
        raw = store.raw(year, round_number, session_type)
        if raw is None:
            raise HTTPException(status_code=404, detail=f"No persisted session {year} round {round_number} {session_type}")
        return Response(content=raw, media_type="application/json")

    return app


app = create_app()
