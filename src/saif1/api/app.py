"""Product track, milestone 1: a minimal READ-ONLY service over the persisted
result files.

It SERVES the persisted JSON. A session response is the persisted file's bytes,
unchanged, with ONE key appended at the end of the object: `conditions` (the
wet-tyre evidence and the few-usable-laps caveats, computed at response time by
saif1.comparison.session_conditions - the same code /compare uses; nothing is
stored and `weather` is never touched). The derived responses - the session-list metadata, the
season standings (saif1.standings) and the two-driver comparison
(saif1.comparison) - are plain aggregations in Python over
fields already persisted; they add no data the analysis layer did not produce. No writes, no auth, no database, no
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
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from saif1.config import DEFAULT_RESULTS_DIR

# Written by scripts/ingest_due_sessions.py (DEFAULT_STATUS_FILENAME there).
# Duplicated as a literal, not imported, because that script imports fastf1
# and this module must not (see the blocked-import test below).
INGEST_STATUS_FILENAME = "_ingest_status.json"
# Written by scripts/run_ingest_local.ps1 at the very start of every scheduled
# attempt (local only, gitignored): proof that a run STARTED, and how far it got.
INGEST_ATTEMPT_FILENAME = "_ingest_attempt.json"
# An attempt that started but has no completed_at is "incomplete"; past this age
# it is flagged never_completed (a long catch-up can legitimately run ~25 min).
ATTEMPT_RUNNING_GRACE_SECONDS = 1800
from saif1.classification import classify_drivers
from saif1.comparison import ComparisonRefused, compare_drivers, session_conditions
from saif1 import minisector_store
from saif1.minisector_store import DEFAULT_PROFILES_DIR, MinisectorFileError
from saif1.corners import corners_block
from saif1.track_map import track_map
from saif1.standings import compute_standings

logger = logging.getLogger(__name__)


def _humanize_age(seconds: float) -> str:
    """"5 days, 3 hours ago"-style text, coarse (two units) on purpose - the
    point is to be glanceable, not precise to the minute."""
    seconds = max(0, int(seconds))
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes = rem // 60
    parts = [(days, "day"), (hours, "hour"), (minutes, "minute")]
    parts = [(n, u) for n, u in parts if n > 0]
    if not parts:
        return "just now"
    n, u = parts[0]
    return f"{n} {u}{'s' if n != 1 else ''} ago"


def _read_last_attempt(results_dir: Path) -> Optional[dict]:
    """The wrapper's attempt marker with derived fields, or None if there is no
    marker (the wrapper has not run since the marker was introduced). The point
    of the marker: the status file only changes when the Python script runs, so
    a run that dies earlier leaves it untouched - and `state: "incomplete"` here
    is the evidence that something started and never finished."""
    try:
        attempt = json.loads((Path(results_dir) / INGEST_ATTEMPT_FILENAME).read_text(encoding="utf-8"))
        started = datetime.fromisoformat(attempt["started_at"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    age_seconds = (datetime.now(timezone.utc) - started).total_seconds()
    completed = bool(attempt.get("completed_at"))
    return {
        **attempt,
        "state": "completed" if completed else "incomplete",
        "age_seconds": age_seconds,
        "age": _humanize_age(age_seconds),
        # started, never finished, and old enough that it cannot just be a run in progress
        "never_completed": (not completed) and age_seconds > ATTEMPT_RUNNING_GRACE_SECONDS,
    }


def read_ingest_status(results_dir: Path) -> Optional[dict]:
    """The last-known outcome of scripts/ingest_due_sessions.py, with derived
    age fields, plus `last_attempt` (the wrapper's start marker, or null) - or
    None if there is no status file for this results_dir. This is a direct file
    read (no SessionStore caching): both files are small, read only when this
    endpoint is called, and must never show a cached age from an earlier request."""
    path = Path(results_dir) / INGEST_STATUS_FILENAME
    try:
        status = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # No status file. If an attempt marker exists, runs HAVE been attempted and
        # never produced a status - exactly the case worth showing, not a 404.
        attempt = _read_last_attempt(results_dir)
        if attempt is None:
            return None
        return {"timestamp": None, "outcome": None, "age_seconds": None, "age": None, "last_attempt": attempt}
    last_attempt = _read_last_attempt(results_dir)
    status = {"awaiting_fetch": [], **status}      # files written before this field existed mean "none waiting"
    try:
        ts = datetime.fromisoformat(status["timestamp"])
    except (KeyError, TypeError, ValueError):
        return {**status, "age_seconds": None, "age": None, "last_attempt": last_attempt}
    age_seconds = (datetime.now(timezone.utc) - ts).total_seconds()
    return {**status, "age_seconds": age_seconds, "age": _humanize_age(age_seconds), "last_attempt": last_attempt}

# Local frontend development only. Never "*".
LOCAL_DEV_ORIGINS = (
    "http://localhost:3000", "http://127.0.0.1:3000",
    "http://localhost:5173", "http://127.0.0.1:5173",
)

# Extra allowed origins for a frontend served from somewhere else on the dev
# network (e.g. the machine's LAN IP): a comma-separated list in this
# environment variable, added to LOCAL_DEV_ORIGINS. Read when the app is
# created - restart the server after changing it. A bare "*" is refused, and
# every entry must be an explicit http(s) origin: this stays an allowlist.
CORS_ORIGINS_ENV = "SAIF1_CORS_ORIGINS"


def extra_origins_from_env(environ=None) -> tuple[str, ...]:
    raw = (environ if environ is not None else os.environ).get(CORS_ORIGINS_ENV, "")
    origins = []
    for item in raw.split(","):
        item = item.strip().rstrip("/")
        if not item:
            continue
        if item == "*" or not item.startswith(("http://", "https://")) or "*" in item:
            raise ValueError(f"{CORS_ORIGINS_ENV}: {item!r} is not an explicit http(s) origin (wildcards are refused)")
        origins.append(item)
    return tuple(origins)


def _with_conditions(raw: bytes) -> bytes:
    """The persisted file's bytes with `"conditions": {...}` inserted as the last key of the top-level object. It is SPLICED in right after the last value, so
    every byte of the file is still there in order (delete the inserted key and what is left is the file, byte for byte). A file that is not a JSON object, or
    that already has a `conditions` key, is served as it is: this never overwrites a stored value."""
    try:
        doc = json.loads(raw)
    except ValueError:
        return raw
    body = raw.rstrip()
    if not isinstance(doc, dict) or "conditions" in doc or not body.endswith(b"}"):
        return raw
    head = body[:-1].rstrip()                       # up to and including the last value
    inserted = (b"" if head.endswith(b"{") else b",") + b'"conditions":' + json.dumps(session_conditions(doc), separators=(",", ":")).encode("utf-8")
    return head + inserted + raw[len(head):]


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
        self._standings_cache: dict[int, tuple[tuple, Optional[dict]]] = {}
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

    def standings(self, year: int) -> Optional[dict]:
        """Season driver standings (saif1.standings), or None if the season has
        no Race or Sprint. Cached per season, keyed on every contributing file's
        (path, mtime, size): unlike the session list, an in-place overwrite by
        a correction pass must show up here, because it can change points."""
        self.refresh()
        paths = [self._paths[k] for k in sorted(self._paths) if k[0] == year and k[2] in ("R", "S")]
        if not paths:
            return None
        try:
            signature = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths)
        except OSError:
            self.refresh(force=True)
            return None
        cached = self._standings_cache.get(year)
        if cached and cached[0] == signature:
            return cached[1]
        docs = []
        for p in paths:
            try:
                docs.append(json.loads(p.read_bytes()))
            except (OSError, ValueError):
                logger.warning("Standings: skipping unreadable %s", p.name)
        result = compute_standings(year, docs)
        self._standings_cache[year] = (signature, result)
        return result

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


def create_app(results_dir: Path = DEFAULT_RESULTS_DIR, cors_origins: Optional[Iterable[str]] = None, profiles_dir: Path = DEFAULT_PROFILES_DIR, corners_dir: Optional[Path] = None) -> FastAPI:
    if cors_origins is None:
        cors_origins = (*LOCAL_DEV_ORIGINS, *extra_origins_from_env())
    store = SessionStore(results_dir)
    app = FastAPI(title="SAIF1 read API", version="0.1.0", description="Read-only access to persisted SAIF1 session results.")
    app.add_middleware(CORSMiddleware, allow_origins=list(cors_origins), allow_methods=["GET"], allow_headers=[], allow_credentials=False)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "sessions": len(store)}

    @app.get("/ingest-status")
    def ingest_status() -> dict:
        status = read_ingest_status(results_dir)
        if status is None:
            raise HTTPException(status_code=404, detail="No ingestion has run against this results directory yet.")
        return status

    @app.get("/seasons")
    def seasons() -> dict:
        return {"seasons": store.years()}

    @app.get("/seasons/{year}/sessions")
    def season_sessions(year: int) -> dict:
        sessions = store.sessions(year)
        if not sessions:
            raise HTTPException(status_code=404, detail=f"No persisted sessions for season {year}")
        return {"year": year, "sessions": sessions}

    @app.get("/seasons/{year}/standings")
    def season_standings(year: int) -> dict:
        standings = store.standings(year)
        if standings is None:
            raise HTTPException(status_code=404, detail=f"No persisted sessions for season {year}")
        return standings

    @app.get("/sessions/{year}/{round_number}/{session_type}")
    def session(year: int, round_number: int, session_type: str) -> Response:
        raw = store.raw(year, round_number, session_type)
        if raw is None:
            raise HTTPException(status_code=404, detail=f"No persisted session {year} round {round_number} {session_type}")
        return Response(content=_with_conditions(raw), media_type="application/json")

    @app.get("/sessions/{year}/{round_number}/{session_type}/classification")
    def classification(year: int, round_number: int, session_type: str) -> dict:
        raw = store.raw(year, round_number, session_type)
        if raw is None:
            raise HTTPException(status_code=404, detail=f"No persisted session {year} round {round_number} {session_type}")
        doc = json.loads(raw)
        return {"session": doc["session"], "drivers": classify_drivers(doc.get("drivers", []))}

    @app.get("/sessions/{year}/{round_number}/{session_type}/compare")
    def compare(request: Request, year: int, round_number: int, session_type: str,
                driver_a: str = Query(..., min_length=2, max_length=4), driver_b: str = Query(..., min_length=2, max_length=4),
                driver_c: Optional[str] = Query(None, min_length=2, max_length=4)) -> dict:
        # Strict about the query string: a fourth driver (driver_d) or any stray
        # parameter is rejected, never silently ignored - the caller must not get
        # a comparison of fewer drivers than they asked for without being told.
        unknown = sorted(set(request.query_params) - {"driver_a", "driver_b", "driver_c"})
        if unknown:
            raise HTTPException(status_code=422, detail=f"unsupported query parameter(s) {unknown}: compare takes driver_a, driver_b and an optional driver_c (at most three drivers)")
        codes = [c.upper() for c in (driver_a, driver_b, driver_c) if c is not None]
        if len(set(codes)) != len(codes):
            raise HTTPException(status_code=422, detail="every requested driver must be a different driver")
        raw = store.raw(year, round_number, session_type)
        try:
            return compare_drivers(json.loads(raw) if raw is not None else None, *codes)
        except ComparisonRefused as refusal:
            raise HTTPException(status_code=404, detail={"status": "no_data", "reason": refusal.reason, "driver": refusal.driver})

    profile_cache: dict = {}

    def profile_document(year: int, round_number: int, session_type: str) -> Optional[dict]:
        """The parsed minisector profile file for a session, or None. Parsed once per (path, mtime): the files are ~0.6 MB."""
        path = minisector_store.index_profiles(profiles_dir).get((year, round_number, session_type))
        if path is None:
            return None
        key = (str(path), path.stat().st_mtime_ns)
        if profile_cache.get("key") != key:
            try:
                profile_cache.update(key=key, doc=minisector_store.load_document(path))
            except (MinisectorFileError, ValueError, OSError) as exc:
                logger.error("minisector profile %s is unreadable: %s", path, exc)
                raise HTTPException(status_code=500, detail={"status": "profile_unreadable", "reason": "the persisted minisector profile for this session is malformed"})
        return profile_cache["doc"]

    @app.get("/sessions/{year}/{round_number}/{session_type}/track-map")
    def track_map_endpoint(request: Request, year: int, round_number: int, session_type: str,
                           driver_a: str = Query(..., min_length=2, max_length=4), driver_b: str = Query(..., min_length=2, max_length=4),
                           driver_c: Optional[str] = Query(None, min_length=2, max_length=4)) -> dict:
        # Same strictness as /compare: a stray parameter or a fourth driver is rejected, never silently ignored.
        unknown = sorted(set(request.query_params) - {"driver_a", "driver_b", "driver_c"})
        if unknown:
            raise HTTPException(status_code=422, detail=f"unsupported query parameter(s) {unknown}: track-map takes driver_a, driver_b and an optional driver_c (at most three drivers)")
        codes = [c.upper() for c in (driver_a, driver_b, driver_c) if c is not None]
        if len(set(codes)) != len(codes):
            raise HTTPException(status_code=422, detail="every requested driver must be a different driver")
        if store.raw(year, round_number, session_type) is None:
            raise HTTPException(status_code=404, detail={"status": "no_data", "reason": "session_not_persisted", "driver": None})
        try:
            doc = profile_document(year, round_number, session_type)
            payload = track_map(doc, *codes)
            # Corner markers are joined here from a separate per-session artifact (data/corners); they never touch the profile or any threshold.
            payload["corners"] = corners_block(doc, corners_dir if corners_dir is not None else Path(profiles_dir).parent / "corners") if payload.get("segments") else None
            return payload
        except ComparisonRefused as refusal:
            raise HTTPException(status_code=404, detail={"status": "no_data", "reason": refusal.reason, "driver": refusal.driver})

    return app


app = create_app()
