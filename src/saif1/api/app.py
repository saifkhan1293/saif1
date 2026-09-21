"""Product track, milestone 1: a minimal READ-ONLY service over the persisted
result files.

It SERVES the persisted JSON. It does not compute, derive, aggregate or filter
anything the analysis layer did not already produce: a session response is the
persisted file's bytes, returned unchanged. No writes, no auth, no database, no
agent or question endpoint.

Import discipline (same as saif1.agent.tools): this module must never import
fastf1, anthropic or openai - it needs only the standard library, fastapi and
saif1.config (tests/test_api.py runs the import with all three blocked).

The index (which sessions exist) is built ONCE, when the app is created: each
file is read once and parsed only far enough to learn its year, round, event name
and session type; the raw bytes are kept and served as-is.

    uvicorn saif1.api.app:app          (needs the optional `api` extra)
"""

from __future__ import annotations

import json
import logging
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
    """The persisted sessions, indexed once. Read-only: nothing here writes."""

    def __init__(self, results_dir: Path) -> None:
        self._bytes: dict[tuple[int, int, str], bytes] = {}
        self._meta: dict[tuple[int, int, str], dict] = {}
        for path in sorted(Path(results_dir).glob("*.json")):
            raw = path.read_bytes()
            try:
                session = json.loads(raw)["session"]
                key = (int(session["year"]), int(session["round_number"]), str(session["session_type"]))
                meta = {"year": key[0], "round_number": key[1], "event_name": session["event_name"], "session_type": key[2]}
            except (ValueError, KeyError, TypeError):
                logger.warning("Skipping %s: not a persisted SAIF1 session result", path.name)
                continue
            if key in self._bytes:
                logger.warning("Skipping %s: duplicate of an already-indexed session %s", path.name, key)
                continue
            self._bytes[key] = raw
            self._meta[key] = meta

    def __len__(self) -> int:
        return len(self._bytes)

    def years(self) -> list[int]:
        return sorted({k[0] for k in self._meta})

    def sessions(self, year: int) -> list[dict]:
        return [self._meta[k] for k in sorted(self._meta) if k[0] == year]

    def raw(self, year: int, round_number: int, session_type: str) -> Optional[bytes]:
        return self._bytes.get((year, round_number, session_type))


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
