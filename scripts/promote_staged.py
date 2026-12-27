#!/usr/bin/env python
"""VERIFY and PROMOTE a staging run that is ALREADY on disk - no sign-in, no network, no FastF1 fetch.

scripts/fetch_session.py keeps a staging run when raw telemetry was fetched but not promoted (it is then the only copy)
and prints the run's path. This is the verb for that path:

    <project-venv>\\Scripts\\python.exe scripts\\promote_staged.py data\\staging\\2026_R18_R_20261101T022535Z [--promote-telemetry] [--dry-run]

It runs the same VERIFY and PROMOTE steps as the fetch tool, in the same order, on local bytes only:
  1. the run must carry fetch_report.json (the counts the fetch saw) and a cache/ directory;
  2. VERIFY: the PINNED FastF1 (project venv, 3.8.3) loads the staged session OFFLINE and must read the same counts the
     fetch recorded - and none of the loaded data may be empty (3.8.3 reads missing cached data back as empty, not as an
     error, so an unverified promotion could install silence into the irreplaceable cache). There is no flag that skips it;
  3. PROMOTE with saif1.data.cache_promote, unchanged: never overwrites different bytes, never deletes, protects the
     2024 Chinese GP, all-or-nothing, temp file then os.replace, and a destination that already exists is a refusal
     (identical bytes are skipped). Raw telemetry is promoted only with --promote-telemetry.

Safe to run twice: the second run reports every file identical and writes nothing. The staging run is never deleted or
modified (the verify step only reads it). --dry-run verifies and prints the plan but writes nothing.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fetch_session as fs  # noqa: E402  (pure helpers only: counts comparison, cache + interpreter resolution)
from saif1.data import cache_promote as cp  # noqa: E402
from saif1.exceptions import PromotionRefused  # noqa: E402

RUN_NAME = re.compile(r"^(?P<year>\d{4})_R(?P<round>\d{2})_(?P<session>[A-Za-z0-9]+)_\d{8}T\d{6}Z$")


def parse_run_name(name: str):
    """(year, round, session) from a staging run directory name, or None if it is not one."""
    m = RUN_NAME.match(name)
    return (int(m["year"]), int(m["round"]), m["session"]) if m else None


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _fail(msg: str, code: int = 1) -> int:
    print(f"\nABORTED: {msg}")
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="a staging run directory, e.g. data/staging/2026_R18_R_20261101T022535Z")
    ap.add_argument("--promote-telemetry", action="store_true", help="also copy raw telemetry into the real cache (default: not promoted)")
    ap.add_argument("--telemetry-only", action="store_true",
                    help="promote ONLY the raw telemetry and leave every other staged file alone. For a race whose "
                         "timing F1 has revised since the original ingest: the differing file is left as it is rather "
                         "than aborting the promotion. Needs --promote-telemetry. The telemetry itself is still never "
                         "overwritten if it differs.")
    ap.add_argument("--dry-run", action="store_true", help="verify and print the plan; write nothing")
    ap.add_argument("--cache-dir", default=None, help="the real FastF1 cache (default: SAIF1_CACHE_DIR, else data/cache here, else in the main checkout)")
    args = ap.parse_args(argv)
    if args.telemetry_only and not args.promote_telemetry:
        print("\nABORTED: --telemetry-only needs --promote-telemetry (it narrows what is promoted, it does not promote more)")
        return 2

    run_dir = Path(args.run_dir)
    staged_cache, report_path = run_dir / "cache", run_dir / "fetch_report.json"
    ident = parse_run_name(run_dir.resolve().name)
    if ident is None:
        return _fail(f"{run_dir.name!r} is not a staging run directory (expected <year>_R<round>_<session>_<UTC stamp>)", 2)
    if not staged_cache.is_dir() or not report_path.is_file():
        return _fail(f"{run_dir} has no cache/ or no fetch_report.json; without the recorded counts there is nothing to verify against", 2)
    try:
        fetched = json.loads(report_path.read_text(encoding="utf-8"))["fetched"]
    except (OSError, ValueError, KeyError) as exc:
        return _fail(f"fetch_report.json is unreadable ({type(exc).__name__}); nothing to verify against", 2)
    has_telemetry = "car_rows" in fetched and "position_rows" in fetched
    if args.promote_telemetry and not has_telemetry:
        return _fail("--promote-telemetry, but this run was fetched without telemetry", 2)

    main_root = fs.main_checkout_root(ROOT)
    cache_dir = fs.resolve_cache_dir(args.cache_dir, ROOT, main_root)
    if cache_dir is None or not cache_dir.is_dir():
        looked = cache_dir if cache_dir is not None else f"{ROOT / 'data' / 'cache'} and {(main_root or ROOT) / 'data' / 'cache'}"
        return _fail(f"the real cache was not found (looked at: {looked}); refusing to create an empty one", 2)
    if _inside(cache_dir, staged_cache) or _inside(staged_cache, cache_dir) or cache_dir.resolve() == staged_cache.resolve():
        return _fail("the staging cache and the real cache overlap; refusing", 2)
    verify_python = fs.resolve_verify_python(ROOT, main_root)
    if verify_python is None:
        return _fail("no project interpreter found to VERIFY with (SAIF1_PYTHON, then .venv / venv here and in the main checkout); without verification nothing is promoted", 2)
    year, rnd, session = ident
    print(f"staging run: {run_dir}  ({year} round {rnd} {session}, telemetry fetched: {has_telemetry})\nreal cache:  {cache_dir}\nverifying with: {verify_python}")

    print("\n--- 1. Verify: the PINNED FastF1 reads the staged session offline ---")
    cmd = [str(verify_python), str(ROOT / "scripts" / "verify_staged.py"), "--staging-cache", str(staged_cache),
           "--year", str(year), "--round", str(rnd), "--session", session] + (["--telemetry"] if has_telemetry else [])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    last = (proc.stdout.strip().splitlines() or [""])[-1]
    if proc.returncode != 0 or not last.startswith("{"):
        return _fail(f"the pinned FastF1 could not read the staged session: {last or proc.stderr.strip()[-300:]}\nNothing was promoted.")
    verified = json.loads(last)
    diffs = fs.compare_counts(fetched, verified, has_telemetry)
    print(f"read back by FastF1 {verified.get('fastf1_version')}: {verified}")
    if diffs:
        return _fail("the pinned FastF1 reads something different from what was fetched: " + "; ".join(diffs) + "\nNothing was promoted.")
    print("identical to the fetch report: the pinned FastF1 reads what was staged.")

    print("\n--- 2. Promote ---")
    plan = cp.plan_promotion(staged_cache, cache_dir, include_telemetry=args.promote_telemetry,
                             telemetry_only=args.telemetry_only)
    print(f"plan: {len(plan.to_copy)} new, {len(plan.identical)} already identical, {len(plan.excluded)} not promoted, {len(plan.conflicts)} conflicts")
    for rel in plan.to_copy:
        print(f"  new: {rel}")
    for rel, why in plan.excluded:
        print(f"  not promoted: {rel}  ({why})")
    if not plan.ok:
        return _fail("promotion would damage the cache; NOTHING was written:\n  " + "\n  ".join(f"{rel}: {why}" for rel, why in plan.conflicts))
    if args.dry_run:
        print("\nDRY RUN: nothing written.")
        return 0
    try:
        done = cp.apply_plan(plan, staged_cache, cache_dir)
    except PromotionRefused as exc:
        return _fail(str(exc))
    print(f"promoted {len(done)} file(s) into {cache_dir}" if done else "nothing to promote: every selected file is already in the cache, byte for byte")
    print(f"The staging run is untouched and KEPT: {run_dir}")
    if done:        # the backup advisory means something only when the cache actually changed
        print("Back up data/cache now - it is irreplaceable and still lives only on this machine.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
