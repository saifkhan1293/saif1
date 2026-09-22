#!/usr/bin/env python
"""Automated per-race ingestion: find sessions that are DUE, run the existing
deterministic pipeline (load_session -> build_session_result -> save_result)
on each, and commit nothing that didn't actually change.

WHY TWO PASSES, NOT ONE
Classifications are not final at the flag: post-race penalties,
disqualifications and corrected timing land afterwards. A session is ingested
twice - a first pass and a correction pass about a week later - and
overwrite-in-place (the project's existing regeneration design) means a
correction shows up as a clean git diff. This is a documented, accepted
limitation of a two-pass design: F1 occasionally issues a penalty weeks later,
beyond the second pass's window, and this script does not handle a third
correction. That is a known gap, not something to silently guess around.

DUE-NESS IS TRACKED, NOT INFERRED FROM A TIMESTAMP
A first version of this used a timestamp window ("second pass is due if
generated_at is within 7 days of the session ending"). That breaks exactly in
the scenario a state-based design exists to survive: if first pass is missed
for 40 days (e.g. the winter break, or GitHub disabling an inactive scheduled
workflow after 60 days), the resulting generated_at is far past that window
and second pass would silently never be judged due. Instead, every result this
script writes carries `provenance.ingestion_pass` (1 or 2); due-ness is read
from that field, not computed from elapsed time since a timestamp:

    first pass due  = no result file exists AND the session ended >24h ago
    second pass due = a result file exists AND its ingestion_pass != 2
                       AND the session ended >=7 days ago

A file with no `ingestion_pass` at all (every file persisted before this
script existed, or anything from persist_season.py / a manual run) is treated
exactly like `ingestion_pass: 1` - it still gets a correction pass. Both
conditions self-heal: a run missed on any single day is caught by the next
one, arbitrarily late, because due-ness depends on what is (or isn't) recorded
on disk, not on how much time has passed since a prior run.

SCOPE
Every Race; Sprint only on a sprint-format weekend (FastF1's own
EventFormat / session-name field decides this, never guessed). Qualifying is
out of scope per the product ruling.

HARD GUARDS (in order, before any session is touched)
1. FastF1 version pin: this project's persisted corpus was generated with a
   specific FastF1 release (see FASTF1_PIN below). An open dependency range in
   CI would let a fresh FastF1 release silently change what gets computed,
   unreviewed, in an automated commit. The installed version is checked
   against the pin, and the pin is checked against every existing file's
   recorded fastf1_version. Either mismatch is a loud failure, before anything
   is ingested. A FastF1 upgrade must be a deliberate act: bump FASTF1_PIN,
   regenerate everything, review the diff.
2. Methodology version: every persisted file must already share one
   saif1_methodology_version (the same invariant saif1.aggregation.load_season_index
   enforces for a single season/type - this checks it repo-wide, since
   ingestion can touch multiple years). A mismatch, or a disk state that
   disagrees with the code's current METHODOLOGY_VERSION, is a loud failure.
3. The Ergast lap-1 guard (see saif1.data.loader) is never overridden here -
   allow_missing_lap1_times is always False. A session that fails it is a
   per-session failure, never a silent skip.

NO SECRETS
Ingestion touches no LLM and needs no API key. If a future change to this
script would need one, stop and report rather than adding it.

Usage:
    python scripts/ingest_due_sessions.py --dry-run
    python scripts/ingest_due_sessions.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import fastf1  # noqa: E402
import pandas as pd  # noqa: E402

from saif1.config import DEFAULT_CACHE_DIR, SessionRequest  # noqa: E402
from saif1.data.cache import enable_cache  # noqa: E402
from saif1.data.loader import load_session  # noqa: E402
from saif1.exceptions import SAIF1Error  # noqa: E402
from saif1.persistence import (  # noqa: E402
    DEFAULT_RESULTS_DIR,
    METHODOLOGY_VERSION,
    build_session_result,
    save_result,
)

logger = logging.getLogger("saif1.ingest")

# The FastF1 release that generated the corpus this project ships with, at
# time of writing. Bump this deliberately (regenerate + review), never let CI
# pick up a newer release on its own - see the module docstring, guard 1.
FASTF1_PIN = "3.8.3"

FIRST_PASS_MIN_AGE = timedelta(hours=24)
SECOND_PASS_MIN_AGE = timedelta(days=7)

# FastF1 schedule session names this script ingests, mapped to SAIF1's
# session_type code. Qualifying and practice sessions are out of scope.
_SESSION_NAME_TO_TYPE = {"Race": "R", "Sprint": "S"}


class VersionGuardError(SAIF1Error):
    """Raised when the installed FastF1 (or the corpus on disk) doesn't match
    the pin, or when the persisted corpus disagrees on methodology version -
    every case where this script refuses to touch any file at all."""


@dataclass(frozen=True)
class DueCandidate:
    year: int
    round_number: int
    event_name: str
    session_type: str
    session_date_utc: datetime


def check_fastf1_version(installed_version: str = fastf1.__version__, pin: str = FASTF1_PIN) -> None:
    if installed_version != pin:
        raise VersionGuardError(
            f"Installed FastF1 is {installed_version!r} but this project's corpus was generated with the pinned "
            f"{pin!r}. A FastF1 upgrade must be deliberate: bump FASTF1_PIN in scripts/ingest_due_sessions.py, "
            f"regenerate every persisted file, and review the diff. Nothing was ingested."
        )


def check_corpus_versions(results_dir: Path, pin: str = FASTF1_PIN, expected_methodology: str = METHODOLOGY_VERSION) -> None:
    """Every existing file must already agree with the FastF1 pin and with the
    code's current methodology version. Scans the whole directory (all years
    and session types), since ingestion is not scoped to one season."""
    fastf1_versions: set[str] = set()
    methodology_versions: set[str] = set()
    for path in sorted(Path(results_dir).glob("*.json")):
        try:
            provenance = json.loads(path.read_text(encoding="utf-8"))["provenance"]
        except (KeyError, ValueError):
            continue
        fastf1_versions.add(provenance.get("fastf1_version", "unknown"))
        methodology_versions.add(provenance.get("saif1_methodology_version", "unknown"))

    bad_fastf1 = fastf1_versions - {pin}
    if bad_fastf1:
        raise VersionGuardError(
            f"{results_dir} contains files generated with FastF1 version(s) {sorted(bad_fastf1)}, which do not "
            f"match the pin {pin!r}. Nothing was ingested."
        )
    if len(methodology_versions) > 1:
        raise VersionGuardError(
            f"{results_dir} contains multiple saif1_methodology_version values: {sorted(methodology_versions)}. "
            f"Regenerate the older files before ingesting anything new. Nothing was ingested."
        )
    on_disk = next(iter(methodology_versions), None)
    if on_disk is not None and on_disk != expected_methodology:
        raise VersionGuardError(
            f"{results_dir} is persisted at saif1_methodology_version {on_disk!r} but the installed code is at "
            f"{expected_methodology!r}. A methodology change means regenerating everything, never appending. "
            f"Nothing was ingested."
        )


def extract_due_candidates(schedule) -> list[DueCandidate]:
    """schedule: a FastF1 event-schedule DataFrame (one row per event, columns
    SessionN / SessionNDateUtc for N in 1..5). Returns one candidate per
    Race/Sprint session found - never Qualifying or practice."""
    candidates: list[DueCandidate] = []
    for _, event in schedule.iterrows():
        year = int(pd.Timestamp(event["EventDate"]).year)
        round_number = int(event["RoundNumber"])
        event_name = str(event["EventName"])
        for n in range(1, 6):
            name = event.get(f"Session{n}")
            session_type = _SESSION_NAME_TO_TYPE.get(name) if isinstance(name, str) else None
            if session_type is None:
                continue
            date = event.get(f"Session{n}DateUtc")
            if date is None or pd.isna(date):
                continue
            ts = pd.Timestamp(date).to_pydatetime()
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            candidates.append(DueCandidate(
                year=year, round_number=round_number, event_name=event_name, session_type=session_type, session_date_utc=ts,
            ))
    return candidates


def find_existing_result(results_dir: Path, year: int, round_number: int, session_type: str) -> Optional[Path]:
    matches = sorted(Path(results_dir).glob(f"{year}_{round_number:02d}_*_{session_type}.json"))
    return matches[0] if matches else None


def due_pass(candidate: DueCandidate, results_dir: Path, now: datetime) -> Optional[int]:
    """Which pass (1 or 2) is due for this candidate right now, or None."""
    age = now - candidate.session_date_utc
    existing = find_existing_result(results_dir, candidate.year, candidate.round_number, candidate.session_type)
    if existing is None:
        return 1 if age >= FIRST_PASS_MIN_AGE else None
    try:
        ingestion_pass = json.loads(existing.read_text(encoding="utf-8"))["provenance"].get("ingestion_pass")
    except (KeyError, ValueError):
        ingestion_pass = None
    if ingestion_pass == 2:
        return None
    return 2 if age >= SECOND_PASS_MIN_AGE else None


def _without_generated_at(result: dict) -> dict:
    copy = dict(result)
    copy["provenance"] = {k: v for k, v in result["provenance"].items() if k != "generated_at"}
    return copy


def content_changed(new_result: dict, existing_path: Optional[Path]) -> bool:
    """True if there is nothing on disk yet, or what's on disk differs from
    new_result once generated_at (which always differs) is excluded. This is
    what decides whether save_result runs at all - a pass-number transition
    (1 -> 2) with everything else identical still counts as a real change,
    since it is exactly the bookkeeping a future due-ness check depends on;
    only a byte-for-byte-equivalent (same pass, same content) re-run is a
    true no-op."""
    if existing_path is None:
        return True
    try:
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
    except ValueError:
        return True
    return _without_generated_at(new_result) != _without_generated_at(existing)


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--dry-run", action="store_true", help="Build and diff every due session but never write.")
    parser.add_argument("--years", default=None, help="Comma-separated years to scan (default: current UTC year and the previous one).")
    parser.add_argument("--log-level", default="WARNING")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    saif1_logger = logging.getLogger("saif1")
    saif1_logger.setLevel(args.log_level)
    saif1_logger.addHandler(handler)
    saif1_logger.propagate = False

    results_dir = Path(args.results_dir)
    cache_dir = Path(args.cache_dir)

    try:
        check_fastf1_version()
        check_corpus_versions(results_dir)
    except VersionGuardError as exc:
        print(f"VERSION GUARD FAILED: {exc}", file=sys.stderr)
        return 1

    enable_cache(cache_dir)
    cache_before = _dir_size_bytes(cache_dir)

    now = datetime.now(timezone.utc)
    years = [int(y) for y in args.years.split(",")] if args.years else [now.year - 1, now.year]

    due: list[tuple[DueCandidate, int]] = []
    for year in years:
        try:
            schedule = fastf1.get_event_schedule(year, include_testing=False)
        except Exception as exc:  # noqa: BLE001 - a bad year must not kill the whole run
            print(f"WARNING: could not load the {year} schedule: {exc}", file=sys.stderr)
            continue
        for candidate in extract_due_candidates(schedule):
            pass_number = due_pass(candidate, results_dir, now)
            if pass_number is not None:
                due.append((candidate, pass_number))

    if not due:
        print("Nothing is due.")
        return 0

    succeeded: list[str] = []
    unchanged: list[str] = []
    failed: list[tuple[str, str]] = []

    for candidate, pass_number in sorted(due, key=lambda x: (x[0].year, x[0].round_number, x[0].session_type)):
        label = f"{candidate.year} R{candidate.round_number} {candidate.session_type} ({candidate.event_name}, pass {pass_number})"
        print(f"[{label}] due ...", flush=True)
        request = SessionRequest(year=candidate.year, round_number=candidate.round_number, session_type=candidate.session_type)
        start = time.monotonic()
        try:
            session = load_session(request, allow_missing_lap1_times=False)
            result = build_session_result(session, request)
        except SAIF1Error as exc:
            print(f"    FAILED ({time.monotonic() - start:.1f}s): {exc}", flush=True)
            failed.append((label, str(exc)))
            continue
        except Exception as exc:  # noqa: BLE001 - one bad session must not stop the rest
            print(f"    FAILED ({time.monotonic() - start:.1f}s): unexpected {type(exc).__name__}: {exc}", flush=True)
            failed.append((label, f"{type(exc).__name__}: {exc}"))
            continue

        result["provenance"]["ingestion_pass"] = pass_number
        existing_path = find_existing_result(results_dir, candidate.year, candidate.round_number, candidate.session_type)
        elapsed = time.monotonic() - start
        if not content_changed(result, existing_path):
            print(f"    NO CHANGE ({elapsed:.1f}s)", flush=True)
            unchanged.append(label)
            continue
        if args.dry_run:
            print(f"    WOULD UPDATE ({elapsed:.1f}s) - dry run, nothing written", flush=True)
            succeeded.append(label)
            continue
        path = save_result(result, output_dir=results_dir)
        print(f"    OK ({elapsed:.1f}s): {path.name}", flush=True)
        succeeded.append(label)

    cache_after = _dir_size_bytes(cache_dir)
    print(f"\n=== ingestion complete ===")
    print(f"Due: {len(due)}  Updated: {len(succeeded)}  Unchanged: {len(unchanged)}  Failed: {len(failed)}")
    print(f"Cache directory: {cache_before / 1e6:.1f} MB -> {cache_after / 1e6:.1f} MB (+{(cache_after - cache_before) / 1e6:.1f} MB)")
    if failed:
        print("\nFailures:")
        for label, error in failed:
            print(f"  {label}: {error}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
