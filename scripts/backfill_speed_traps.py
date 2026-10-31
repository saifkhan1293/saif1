#!/usr/bin/env python
"""Backfill the session-level `speed_traps` block into already-persisted results.

WHY A BACKFILL AND NOT A RE-INGEST: re-ingesting rewrites every file in full, so a
reviewer cannot tell an intended change from drift. This reads each file, adds ONE key
(`speed_traps`, placed right after `weather`, where a fresh ingest puts it), sets the
two version fields (schema_version 1.5 -> 1.6, provenance.saif1_methodology_version
1.8.0 -> 1.9.0) and writes it back. Every other byte is unchanged - including
provenance.generated_at and provenance.ingestion_pass (a backfill is neither pass 1 nor
pass 2, and must never make a session look due again).
scripts/verify_speed_trap_backfill.py proves that, line by line, against git.

The block comes from the SAME code a fresh ingest uses: the session is loaded through
saif1.data.loader (which captures FastF1's pre-fill speed-trap feed from the local
cache) and passed to saif1.persistence.build_speed_traps. So a backfilled file and a
freshly ingested one carry an identical block.

TWO CHECKS BEFORE ANYTHING IS WRITTEN, per file:
  1. FastF1 resolved the same event the file is about (name match).
  2. For every driver and both policies, `policy_laps` equals the `usable_laps` already
     persisted in the file's own race_pace - the speed statistics must count exactly the
     laps race pace counts. A mismatch (e.g. a lap-1 fill that differs today) leaves the
     file untouched and is reported.
A session that fails to load, or whose pre-fill feed cannot be captured or does not
behave as a plain forward-fill, is NEVER written as "no speed traps": the file is left
alone, reported, and the run exits non-zero.

Idempotent: a file already at schema 1.6 with a `speed_traps` key is skipped. A file that
is not exactly schema 1.5 / methodology 1.8.0 is refused, not guessed at.

Usage (point --cache-dir at an existing FastF1 cache to avoid re-downloading):
    python scripts/backfill_speed_traps.py --cache-dir data/cache --dry-run
    python scripts/backfill_speed_traps.py --cache-dir data/cache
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

from saif1.config import DEFAULT_CACHE_DIR, DEFAULT_RESULTS_DIR  # noqa: E402

FROM_SCHEMA, TO_SCHEMA = "1.5", "1.6"
FROM_METHODOLOGY, TO_METHODOLOGY = "1.8.0", "1.9.0"
INSERT_AFTER = "weather"
TRAP_KEYS = ("st", "i1", "i2", "fl")

BlockLoader = Callable[[dict, list], dict]


def load_block(session: dict, driver_codes: list) -> dict:
    """The speed_traps block for a persisted session, through the loader (cache first)."""
    from saif1.config import SessionRequest  # noqa: PLC0415 - kept out of module import so tests need no fastf1
    from saif1.data.loader import load_session  # noqa: PLC0415
    from saif1.persistence import build_speed_traps  # noqa: PLC0415

    request = SessionRequest(year=int(session["year"]), round_number=int(session["round_number"]), session_type=session["session_type"])
    # lap-1 times are irrelevant to the speeds; if the Ergast fill fails today the policy-lap
    # cross-check below catches any resulting difference rather than blocking on the network.
    ses = load_session(request, weather=False, messages=True, allow_missing_lap1_times=True)  # messages: the policies need the Deleted flag
    resolved = str(ses.event["EventName"])
    if resolved != session["event_name"]:
        raise RuntimeError(f"FastF1 resolved {resolved!r} but the file is {session['event_name']!r}; refusing to attach its speeds")
    return build_speed_traps(ses, driver_codes)


def check_against_race_pace(doc: dict, block: dict) -> list[str]:
    """Problems if the block does not count exactly the laps race_pace counts; [] is clean."""
    problems = []
    race_pace = doc.get("race_pace", {})
    for policy in block["policies"]:
        persisted = {d["driver"]: d["usable_laps"] for d in race_pace.get(policy["policy"], [])}
        mine = {d["driver"]: d["policy_laps"] for d in policy["drivers"]}
        if mine != persisted:
            diff = sorted(k for k in set(mine) | set(persisted) if mine.get(k) != persisted.get(k))
            problems.append(f"{policy['policy']}: policy_laps differ from race_pace usable_laps for {diff[:5]}")
    return problems


def backfill_doc(doc: dict, block: dict) -> dict:
    """A NEW dict: `doc` plus the speed_traps block (after weather) and the two version
    fields. Nothing else is touched. Raises ValueError if `doc` is not exactly the shape
    this backfill upgrades or the block fails the race_pace cross-check."""
    if doc.get("schema_version") != FROM_SCHEMA or doc.get("provenance", {}).get("saif1_methodology_version") != FROM_METHODOLOGY:
        raise ValueError(f"not schema {FROM_SCHEMA} / methodology {FROM_METHODOLOGY}")
    if "speed_traps" in doc:
        raise ValueError("already has a speed_traps key")
    if INSERT_AFTER not in doc:
        raise ValueError(f"no {INSERT_AFTER} key to place speed_traps after")
    problems = check_against_race_pace(doc, block)
    if problems:
        raise ValueError("; ".join(problems))
    out: dict[str, Any] = {}
    for key, value in doc.items():
        if key == "schema_version":
            out[key] = TO_SCHEMA
        elif key == "provenance":
            out[key] = {**value, "saif1_methodology_version": TO_METHODOLOGY}
        else:
            out[key] = value
        if key == INSERT_AFTER:
            out["speed_traps"] = block
    return out


def write_doc(path: Path, doc: dict) -> None:
    """The same serialisation as persistence.save_result (indent 2, no ASCII escaping,
    strict JSON), written to a temp file and renamed so a crash can never leave a
    half-written result."""
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def run(results_dir: Path, *, dry_run: bool, loader: BlockLoader = load_block) -> dict:
    summary: dict[str, Any] = {
        "updated": [],
        "skipped_already": [],
        "failed": [],
        "regimes": {k: {} for k in TRAP_KEYS},
        "gaps": {k: 0 for k in TRAP_KEYS},
    }
    for path in sorted(Path(results_dir).glob("[0-9][0-9][0-9][0-9]_*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("schema_version") == TO_SCHEMA and "speed_traps" in doc:
            summary["skipped_already"].append(path.name)
            continue
        try:
            codes = [d["driver"] for d in doc["drivers"] if d.get("driver")]
            block = loader(doc["session"], codes)
            new_doc = backfill_doc(doc, block)
        except Exception as exc:  # noqa: BLE001 - one session failing must not stop the rest; it is reported, never swallowed
            summary["failed"].append((path.name, f"{type(exc).__name__}: {exc}"))
            print(f"FAILED  {path.name}: {type(exc).__name__}: {exc}", flush=True)
            continue
        for k, v in block["feed_regime"].items():
            summary["regimes"][k][v["regime"]] = summary["regimes"][k].get(v["regime"], 0) + 1
            summary["gaps"][k] += v["gap_count"] or 0
        if not dry_run:
            write_doc(path, new_doc)
        summary["updated"].append(path.name)
        print(f"{'WOULD ADD' if dry_run else 'ADDED'}  {path.name}: " + " ".join(f"{k}={v['regime']}" for k, v in block["feed_regime"].items()), flush=True)
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    logging.disable(logging.CRITICAL)
    from saif1.data.cache import enable_cache  # noqa: PLC0415

    enable_cache(args.cache_dir)
    logging.disable(logging.NOTSET)

    summary = run(Path(args.results_dir), dry_run=args.dry_run)
    print(f"\n=== speed-trap backfill {'(dry run) ' if args.dry_run else ''}complete ===")
    print(f"Updated: {len(summary['updated'])}  Already done: {len(summary['skipped_already'])}  Failed: {len(summary['failed'])}")
    for k in TRAP_KEYS:
        print(f"  {k}: regimes {summary['regimes'][k]}  values carried forward: {summary['gaps'][k]}")
    for name, err in summary["failed"]:
        print(f"  FAILED {name}: {err}")
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
