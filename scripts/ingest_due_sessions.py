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

Only the current UTC year and the previous one are scanned for due-ness (see
main()'s `years` default). This means 2023 and earlier seasons - anything more
than one year old - never receive a second pass and keep an absent
`ingestion_pass` permanently. That is intentional, not a gap: those seasons are
settled, and this script has no reason to touch them again.

WOULD UPDATE / OK IS LABELLED, NOT A BARE YES/NO
A pass-number transition alone (e.g. `ingestion_pass` absent -> 2, confirming a
second pass found nothing different) and an actual data correction (a
post-race penalty, corrected timing) both mean "something differs", but they
are not the same event, and the whole point of the second pass is to make a
real correction visible. `classify_change()` reports which of the two it is -
"bookkeeping" or "data", with the top-level keys that changed for the latter -
and the run summary counts them separately, so a genuine correction is visible
from the summary line alone rather than buried among routine confirmations.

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

UPSTREAM RATE LIMIT (fastf1.exceptions.RateLimitExceededError)
FastF1 self-imposes "any API: 500 calls/h" across every non-ergast.com host it
talks to - livetiming.formula1.com AND Jolpica (api.jolpi.ca, which does not
match FastF1's separate, stricter ergast.com pattern) share this one budget.
A big catch-up (e.g. the 49-session backlog that first surfaced this) can
exceed it partway through. This is NOT the same kind of failure as a broken
session: it means "try the rest later", not "this session is broken", so it is
handled separately from the per-session try/except:
  - RateLimitExceededError is caught specifically, distinguished from every
    other exception.
  - The run STOPS immediately - it does not keep attempting the remaining due
    sessions, which would otherwise each fail in ~0.2s once the limiter is
    tripped (exactly what happened to 22 sessions in the incident that
    prompted this).
  - The stop is reported with how many sessions remain due.
  - No retry loop is added. State-based due-ness (see above) already makes
    this safe: a session not reached this run is simply still due next run,
    the same way a missed cron run self-heals.
  - A courtesy pacing delay between sessions (DEFAULT_PACE_SECONDS,
    --pace-seconds) spreads the call volume out. It does not raise the total
    budget a catch-up needs and cannot guarantee avoiding the limit for a
    large enough backlog - it only makes a long run degrade gracefully instead
    of racing to the wall and then failing a string of sessions in a fraction
    of a second each.

CONSEQUENCE: A LARGE CATCH-UP IS NEVER A ONE-RUN JOB.
This is a hard, host-independent ceiling - it applies exactly the same on
GitHub Actions, the user's laptop, or anywhere else this script runs, because
it is FastF1's own client-side limiter, not something a specific host imposes.
The 49-session backlog that first surfaced this needs roughly 10-18 calls per
session (~500-880 calls total) against a 500-calls/h budget, so it hits the
ceiling partway through (observed: around session 27) regardless of where it
runs. Expect a backlog that size to take two or three runs spaced about an
hour apart, not one. Steady-state (one or two sessions a week) never comes
close to this.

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
from fastf1.exceptions import RateLimitExceededError  # noqa: E402

from saif1.config import DEFAULT_CACHE_DIR, SessionRequest  # noqa: E402
from saif1.data.cache import enable_cache  # noqa: E402
from saif1.data.loader import load_session  # noqa: E402
from saif1.exceptions import SAIF1Error, SessionNotFetched  # noqa: E402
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

# A courtesy delay between sessions, not a guarantee against the rate limit
# below: FastF1's own limiter is a hard cap on calls within a rolling hour
# (see RateLimitExceededError), and no amount of pacing between OUR sessions
# changes the total call volume a catch-up needs. This only spreads that
# volume out - kinder to a free API, and it means a session that would have
# failed at t+0.2s each (as 22 did in the incident that prompted this) instead
# gets a few seconds of headroom before the wall is hit. --pace-seconds
# overrides it (0 disables it, e.g. for tests).
DEFAULT_PACE_SECONDS = 3.0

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


def _diff_top_level_keys(a: dict, b: dict) -> list[str]:
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def classify_change(new_result: dict, existing_path: Optional[Path]) -> tuple[str, list[str]]:
    """(kind, changed_keys), where kind is one of:
      "none"        - nothing to write (a true no-op re-run).
      "bookkeeping" - the ONLY difference, once generated_at is excluded, is
                      provenance.ingestion_pass (a pass-number transition with
                      identical data - e.g. absent -> 2 the first time a
                      pre-ingestion file is confirmed unchanged by a real
                      second pass). Still written (a future due-ness check
                      depends on it being recorded), but never confused with
                      an actual data correction.
      "data"        - something the session actually contains differs. This is
                      what the second pass exists to catch (post-race
                      penalties, corrected timing) - `changed_keys` names the
                      top-level keys that differ, so a real correction is
                      visible from the summary alone rather than buried among
                      routine bookkeeping updates.

    Collapsing this to a bare bool was the original design; it silently
    equated "ingestion_pass went from absent to 2" with "the classification
    changed" - both printed as WOULD UPDATE. Distinguishing them is required
    precisely because the second pass's whole purpose is to make a correction
    visible as a clean diff; if every routine confirmation also reads
    WOULD UPDATE, a genuine correction is invisible among the routine ones."""
    if existing_path is None:
        return "data", ["<new file>"]
    try:
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
    except ValueError:
        return "data", ["<unparseable existing file>"]

    old = _without_generated_at(existing)
    new = _without_generated_at(new_result)
    if old == new:
        return "none", []

    old_prov = dict(old["provenance"])
    new_prov = dict(new["provenance"])
    old_pass, new_pass = old_prov.pop("ingestion_pass", None), new_prov.pop("ingestion_pass", None)
    old_rest = {k: v for k, v in old.items() if k != "provenance"}
    new_rest = {k: v for k, v in new.items() if k != "provenance"}
    if old_rest == new_rest and old_prov == new_prov and old_pass != new_pass:
        return "bookkeeping", ["ingestion_pass"]

    return "data", _diff_top_level_keys(old, new)


def content_changed(new_result: dict, existing_path: Optional[Path]) -> bool:
    """True if classify_change would write anything at all (kind != "none").
    Kept as a simple predicate for callers that only need the yes/no answer."""
    return classify_change(new_result, existing_path)[0] != "none"


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


DEFAULT_STATUS_FILENAME = "_ingest_status.json"


def write_status_file(
    path: Path, *, outcome: str, sessions: Optional[dict] = None, error_summary: Optional[list] = None,
    data_changed_sessions: Optional[list[str]] = None, fastf1_version: Optional[str] = None,
    methodology_version: Optional[str] = None, awaiting_fetch: Optional[list[str]] = None,
) -> None:
    """The failure-visibility mechanism for a local (non-CI) run: written on
    EVERY invocation of main() - success, per-session failure, rate limit, or
    a version-guard refusal - and committed alongside data/results/ by the
    scheduled task's wrapper. There is no dashboard or red-run signal for a
    local run, so this file IS the signal: staleness is visible directly in
    its timestamp (no alerting needed to notice nothing has run), and it
    survives every failure mode including the machine never waking up at all,
    which a CI status page cannot detect either. Later, the read API can serve
    it so the site can show "data last updated: X" - a transparency feature,
    not a workaround.

    outcome: "ok" | "failed" | "rate_limited" | "awaiting_fetch".

    "awaiting_fetch": nothing failed, but at least one due session's data is not in the local cache, and F1's
    archive (which needs a signed-in account) is never contacted from here. Those sessions are listed in
    `awaiting_fetch` and wait for an interactive scripts/fetch_session.py run. It is deliberately NOT "failed": nothing
    is broken and nothing will fix it by retrying - and it is not "ok" either, so a status that says it cannot be read
    as "all caught up".
    """
    doc = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "outcome": outcome,
        "sessions": sessions or {},
        "error_summary": error_summary or [],
        "data_changed_sessions": data_changed_sessions or [],
        "awaiting_fetch": awaiting_fetch or [],
        "fastf1_version": fastf1_version,
        "methodology_version": methodology_version,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--dry-run", action="store_true", help="Build and diff every due session but never write.")
    parser.add_argument("--years", default=None, help="Comma-separated years to scan (default: current UTC year and the previous one).")
    parser.add_argument("--pace-seconds", type=float, default=DEFAULT_PACE_SECONDS,
                        help="Courtesy delay between sessions (0 disables it). Does not raise the rate-limit budget - see module docstring.")
    parser.add_argument("--status-file", default=None,
                        help=f"Where to write the run-status file (default: <results-dir>/{DEFAULT_STATUS_FILENAME}).")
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
    status_path = Path(args.status_file) if args.status_file else results_dir / DEFAULT_STATUS_FILENAME

    try:
        check_fastf1_version()
        check_corpus_versions(results_dir)
    except VersionGuardError as exc:
        print(f"VERSION GUARD FAILED: {exc}", file=sys.stderr)
        write_status_file(status_path, outcome="failed", error_summary=[{"stage": "version_guard", "error": str(exc)}],
                          fastf1_version=fastf1.__version__, methodology_version=METHODOLOGY_VERSION)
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
        write_status_file(status_path, outcome="ok", sessions={"due": 0, "updated_bookkeeping": 0, "updated_data": 0, "unchanged": 0,
                          "failed": 0, "awaiting_fetch": 0, "still_due": 0}, fastf1_version=fastf1.__version__,
                          methodology_version=METHODOLOGY_VERSION)
        return 0

    bookkeeping_updates: list[str] = []
    data_updates: list[str] = []
    unchanged: list[str] = []
    failed: list[tuple[str, str]] = []
    awaiting: list[str] = []          # due, but not in the local cache: waiting for an interactive fetch
    rate_limited_at: Optional[str] = None
    sorted_due = sorted(due, key=lambda x: (x[0].year, x[0].round_number, x[0].session_type))

    for i, (candidate, pass_number) in enumerate(sorted_due):
        if i > 0 and args.pace_seconds > 0:
            time.sleep(args.pace_seconds)
        label = f"{candidate.year} R{candidate.round_number} {candidate.session_type} ({candidate.event_name}, pass {pass_number})"
        print(f"[{label}] due ...", flush=True)
        request = SessionRequest(year=candidate.year, round_number=candidate.round_number, session_type=candidate.session_type)
        start = time.monotonic()
        try:
            session = load_session(request, allow_missing_lap1_times=False)
            result = build_session_result(session, request)
        except RateLimitExceededError as exc:
            remaining = len(sorted_due) - i
            print(f"    RATE LIMIT HIT ({time.monotonic() - start:.1f}s): {exc}", flush=True)
            print(f"    Stopping cleanly - not a session failure. {remaining} session(s) (incl. this one) remain due and "
                  f"will be picked up on the next run (state-based due-ness self-heals; no retry here).", flush=True)
            rate_limited_at = label
            break
        except SessionNotFetched as exc:
            print(f"    AWAITING FETCH ({time.monotonic() - start:.1f}s): not in the local cache; F1's archive needs a "
                  f"signed-in account and is never contacted from here. Run scripts/fetch_session.py.", flush=True)
            awaiting.append(label)
            continue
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
        kind, changed_keys = classify_change(result, existing_path)
        if kind == "none":
            print(f"    NO CHANGE ({elapsed:.1f}s)", flush=True)
            unchanged.append(label)
            continue
        detail = "bookkeeping only: ingestion_pass" if kind == "bookkeeping" else f"data changed: {', '.join(changed_keys)}"
        bucket = bookkeeping_updates if kind == "bookkeeping" else data_updates
        if args.dry_run:
            print(f"    WOULD UPDATE ({elapsed:.1f}s) - {detail} - dry run, nothing written", flush=True)
            bucket.append(label)
            continue
        path = save_result(result, output_dir=results_dir)
        print(f"    OK ({elapsed:.1f}s): {path.name} - {detail}", flush=True)
        bucket.append(label)

    cache_after = _dir_size_bytes(cache_dir)
    print(f"\n=== ingestion complete ===")
    print(f"Due: {len(due)}  Updated (bookkeeping only): {len(bookkeeping_updates)}  "
          f"Updated (data changed): {len(data_updates)}  Unchanged: {len(unchanged)}  Failed: {len(failed)}  "
          f"Awaiting fetch: {len(awaiting)}")
    if data_updates:
        print("Sessions with an actual data change - review these:")
        for label in data_updates:
            print(f"  {label}")
    print(f"Cache directory: {cache_before / 1e6:.1f} MB -> {cache_after / 1e6:.1f} MB (+{(cache_after - cache_before) / 1e6:.1f} MB)")
    if failed:
        print("\nFailures:")
        for label, error in failed:
            print(f"  {label}: {error}")
    if awaiting:
        print("\nAwaiting an interactive fetch (scripts/fetch_session.py, under the 3.9.x fetch venv):")
        for label in awaiting:
            print(f"  {label}")
    remaining = len(sorted_due) - len(bookkeeping_updates) - len(data_updates) - len(unchanged) - len(failed) - len(awaiting)
    if rate_limited_at:
        print(f"\nRATE LIMITED: stopped at {rate_limited_at!r}. {remaining} session(s) remain due for the next run.")

    sessions_summary = {"due": len(due), "updated_bookkeeping": len(bookkeeping_updates), "updated_data": len(data_updates),
                        "unchanged": len(unchanged), "failed": len(failed), "awaiting_fetch": len(awaiting),
                        "still_due": remaining}
    if rate_limited_at:
        outcome = "rate_limited"
        error_summary = [{"stage": "rate_limit", "stopped_at": rate_limited_at, "remaining_due": remaining}]
    elif failed:
        outcome = "failed"
        error_summary = [{"session": label, "error": error} for label, error in failed]
    elif awaiting:
        outcome = "awaiting_fetch"
        error_summary = []
    else:
        outcome = "ok"
        error_summary = []
    write_status_file(status_path, outcome=outcome, sessions=sessions_summary, error_summary=error_summary,
                      data_changed_sessions=data_updates, fastf1_version=fastf1.__version__, methodology_version=METHODOLOGY_VERSION,
                      awaiting_fetch=awaiting)

    if rate_limited_at:
        return 3          # distinct from 1 (a real per-session failure) - "try again later", not "something is broken"
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
