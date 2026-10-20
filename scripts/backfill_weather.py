#!/usr/bin/env python
"""Backfill the session-level `weather` block into already-persisted results.

WHY A BACKFILL AND NOT A RE-INGEST: re-ingesting rewrites every file in full,
so a reviewer cannot tell an intended change from drift. This reads each file,
adds ONE key (`weather`, placed right after `track_conditions`, where a fresh
ingest puts it), sets the two version fields (schema_version 1.4 -> 1.5,
provenance.saif1_methodology_version 1.7.0 -> 1.8.0) and writes it back. Every
other byte is unchanged - including provenance.generated_at and
provenance.ingestion_pass (a backfill is neither pass 1 nor pass 2, and must
never make a session look due again). scripts/verify_weather_backfill.py proves
that, line by line, against git.

The weather comes from the SAME FastF1 feed a fresh ingest uses
(session.weather_data), read from the local FastF1 cache where present, and goes
through the SAME function (saif1.analysis.weather.summarize_weather) with the
SAME session_status the file already holds - so a backfilled file and a freshly
ingested one carry an identical block.

NEVER SILENTLY DROPPED: a feed that loads but is absent/empty yields the block
with `available: false` and an explicit reason. A feed that FAILS TO LOAD (e.g. a
network error) is not that - the file is left untouched, reported, and the run
exits non-zero, so a transient failure cannot be persisted as "no weather".

Idempotent: a file already at schema 1.5 with a `weather` key is skipped. A file
that is not exactly schema 1.4 / methodology 1.7.0 is refused, not guessed at.

Usage (point --cache-dir at an existing FastF1 cache to avoid re-downloading):
    python scripts/backfill_weather.py --cache-dir data/cache --dry-run
    python scripts/backfill_weather.py --cache-dir data/cache
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from saif1.analysis.weather import summarize_weather  # noqa: E402
from saif1.config import DEFAULT_CACHE_DIR, DEFAULT_RESULTS_DIR  # noqa: E402

FROM_SCHEMA, TO_SCHEMA = "1.4", "1.5"
FROM_METHODOLOGY, TO_METHODOLOGY = "1.7.0", "1.8.0"
INSERT_AFTER = "track_conditions"

SampleLoader = Callable[[dict], Optional[list]]


def load_weather_samples(session: dict) -> list:
    """The session's weather feed as plain sample dicts, from FastF1 (cache first).
    Raises on a load failure; returns [] only when the feed loaded but is empty."""
    import fastf1  # noqa: PLC0415 - kept out of module import so tests need no fastf1

    from saif1.persistence import weather_samples_from_frame  # noqa: PLC0415

    ses = fastf1.get_session(int(session["year"]), int(session["round_number"]), session["session_type"])
    ses.load(laps=False, telemetry=False, weather=True, messages=False)
    resolved = str(ses.event["EventName"])
    if resolved != session["event_name"]:
        raise RuntimeError(f"FastF1 resolved {resolved!r} but the file is {session['event_name']!r}; refusing to attach its weather")
    return weather_samples_from_frame(ses.weather_data)


def backfill_doc(doc: dict, samples: Optional[list]) -> dict:
    """A NEW dict: `doc` plus the weather block (after track_conditions) and the two
    version fields. Nothing else is touched. Raises ValueError if `doc` is not
    exactly the shape this backfill upgrades."""
    if doc.get("schema_version") != FROM_SCHEMA or doc.get("provenance", {}).get("saif1_methodology_version") != FROM_METHODOLOGY:
        raise ValueError(f"not schema {FROM_SCHEMA} / methodology {FROM_METHODOLOGY}")
    if "weather" in doc:
        raise ValueError("already has a weather key")
    if INSERT_AFTER not in doc:
        raise ValueError(f"no {INSERT_AFTER} key to place weather after")
    block = summarize_weather(samples, doc.get("session_status"))
    out: dict[str, Any] = {}
    for key, value in doc.items():
        if key == "schema_version":
            out[key] = TO_SCHEMA
        elif key == "provenance":
            out[key] = {**value, "saif1_methodology_version": TO_METHODOLOGY}
        else:
            out[key] = value
        if key == INSERT_AFTER:
            out["weather"] = block
    return out


def write_doc(path: Path, doc: dict) -> None:
    """The same serialisation as persistence.save_result (indent 2, no ASCII
    escaping, strict JSON), written to a temp file and renamed so a crash can
    never leave a half-written result."""
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def run(results_dir: Path, *, dry_run: bool, loader: SampleLoader = load_weather_samples) -> dict:
    summary: dict[str, Any] = {"updated": [], "skipped_already": [], "failed": [], "unavailable": [], "classification": {}}
    for path in sorted(Path(results_dir).glob("[0-9][0-9][0-9][0-9]_*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("schema_version") == TO_SCHEMA and "weather" in doc:
            summary["skipped_already"].append(path.name)
            continue
        try:
            samples = loader(doc["session"])
            new_doc = backfill_doc(doc, samples)
        except Exception as exc:  # noqa: BLE001 - one session failing must not stop the rest; it is reported, never swallowed
            summary["failed"].append((path.name, f"{type(exc).__name__}: {exc}"))
            print(f"FAILED  {path.name}: {type(exc).__name__}: {exc}", flush=True)
            continue
        block = new_doc["weather"]
        summary["classification"][block["classification"]] = summary["classification"].get(block["classification"], 0) + 1
        if not block["available"]:
            summary["unavailable"].append((path.name, block["unavailable_reason"]))
        if not dry_run:
            write_doc(path, new_doc)
        summary["updated"].append(path.name)
        print(f"{'WOULD ADD' if dry_run else 'ADDED'}  {path.name}: {block['classification']}", flush=True)
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    logging.disable(logging.CRITICAL)
    import fastf1  # noqa: PLC0415

    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(args.cache_dir)
    logging.disable(logging.NOTSET)

    summary = run(Path(args.results_dir), dry_run=args.dry_run)
    print(f"\n=== weather backfill {'(dry run) ' if args.dry_run else ''}complete ===")
    print(f"Updated: {len(summary['updated'])}  Already done: {len(summary['skipped_already'])}  Failed: {len(summary['failed'])}")
    print(f"Classification: {summary['classification']}")
    print(f"Weather unavailable: {len(summary['unavailable'])} {summary['unavailable']}")
    for name, err in summary["failed"]:
        print(f"  FAILED {name}: {err}")
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
