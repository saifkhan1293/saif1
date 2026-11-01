"""Scheduled ingestion never contacts F1's live-timing archive.

F1's archive now answers 401 to anyone not signed in, and signing in needs a credential the pipeline must never
hold (see scripts/fetch_session.py). So when a due session's data is NOT in the local FastF1 cache, the loader must
not go and ask the archive anyway: it would get a 401 that looks exactly like the outage, and FastF1 would swallow
the failure and carry on with missing data. This module turns that request into a REFUSAL that is recorded, so the
loader can say precisely what happened - `SessionNotFetched`: the session is waiting for an interactive fetch.

HOW. FastF1 3.8.3 sends every request through two `requests` sessions (`Cache._requests_session` and the cached
`Cache._requests_session_cached`). Cache hits - FastF1's own .ff1pkl files and its HTTP cache - never reach an
adapter; only a request that would go OUT to the network does. A `requests` adapter mounted for a URL prefix is
used for that prefix alone, so mounting a refusing adapter on the live-timing hosts blocks exactly them:

  * https://livetiming.formula1.com/            the archive
  * https://livetiming-mirror.fastf1.dev/       FastF1's fallback mirror (404s on real paths; no use contacting it)

and nothing else. In particular Jolpica/Ergast (api.jolpi.ca), which supplies the lap-1 times every Race needs, and
raw.githubusercontent.com (the event schedule) stay reachable. FastF1's global `offline_mode` would block them too -
which is why it is NOT used. tests/test_livetiming_guard.py proves BOTH directions against FastF1's own request
path: the archive is refused and a different host still gets through.

WHY NOT OFFLINE MODE, AND A TRAP FOR ANYONE WRITING A "LOADS FROM CACHE ONLY" CHECK. Besides blocking Jolpica,
`fastf1.Cache.offline_mode(True)` does NOT raise for data that is missing from the cache: FastF1's load steps swallow
the miss and the data reads back EMPTY (measured on 3.8.3: telemetry asked of a session with none cached gave 0 car
rows and 0 position rows, no error). So "did it load without raising?" passes on a cache that holds nothing at all.
Any offline check must assert the counts are NON-EMPTY (scripts/verify_staged.py does) - which is also why the fetch
tool refuses to create an empty cache.

FastF1 swallows exceptions raised inside its load steps ("soft exceptions"), so the refusal cannot be relied on to
propagate. Every refusal is recorded here; `data.loader.load_session` checks the record after the load and raises
`SessionNotFetched` itself.
"""

from __future__ import annotations

import threading

import requests
from requests.adapters import BaseAdapter

BLOCKED_PREFIXES = (
    "https://livetiming.formula1.com/",
    "https://livetiming-mirror.fastf1.dev/",
)

_lock = threading.Lock()
_refused: list[str] = []


class LivetimingRefused(requests.exceptions.RequestException):
    """A request to the live-timing archive was refused before it left this machine."""


class RefusingAdapter(BaseAdapter):
    """Stands in for a network adapter: records the URL and raises instead of sending anything."""

    def send(self, request, **kwargs):
        with _lock:
            _refused.append(request.url)
        raise LivetimingRefused(
            f"refused: {request.url.split('?')[0]} - the F1 live-timing archive requires a signed-in account, so "
            "ingestion never contacts it. Fetch this session interactively with scripts/fetch_session.py."
        )

    def close(self):
        pass


def reset() -> None:
    """Forget earlier refusals (call before loading a session)."""
    with _lock:
        _refused.clear()


def refused_urls() -> list[str]:
    """The URLs refused since the last reset(), in order (query strings dropped)."""
    with _lock:
        return [u.split("?")[0] for u in _refused]


def mount(session: requests.Session) -> None:
    """Mount the refusing adapter for the live-timing hosts on one `requests` session. Idempotent."""
    adapter = RefusingAdapter()
    for prefix in BLOCKED_PREFIXES:
        session.mount(prefix, adapter)


def block_livetiming() -> None:
    """Refuse live-timing requests on both of FastF1's request sessions. Call after the cache is enabled (enabling it
    creates the cached session); safe to call repeatedly."""
    import fastf1  # noqa: PLC0415 - kept out of module import so the module itself needs no fastf1

    mount(fastf1.Cache._requests_session)
    cached = fastf1.Cache._requests_session_cached
    if cached is not None:
        mount(cached)
