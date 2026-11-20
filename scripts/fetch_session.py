#!/usr/bin/env python
"""FETCH one session from F1's live-timing archive into the local FastF1 cache - interactively, safely.

F1's archive now requires a signed-in account (a FREE one is enough, telemetry included - tested once, 2026-11-01).
This tool is the ONLY place a credential is ever used, and it is built so none is ever stored:

  * run it BY HAND in a real terminal, under a FastF1 3.9.x venv that is NOT the project venv (the project stays on
    the pinned 3.8.3, which has no sign-in). It refuses without a TTY - there is deliberately no unattended mode.
  * YOU type the email and password at FastF1's own prompts. F1_USERNAME / F1_PASSWORD are cleared from the
    environment so nothing can come from there; nothing here reads, prints, logs or stores either of them.
  * the sign-in token FastF1 would write to %LOCALAPPDATA% is redirected to a temp directory and deleted in a finally;
    the tool reports whether FastF1's default token file was created (and how to clear it if so).

THE PIPELINE (nothing reaches data/cache until every step has passed):
  1. SIGN IN, then ONE small request for the session: a fixed outcome vocabulary, so "wrong password" is never
     confused with "no entitlement" or "the archive is blocked".
  2. FETCH into a fresh STAGING directory (data/staging/<run>/cache), never the real cache.
  3. LEAK SCAN: the token must appear nowhere in the staged files (any file, including FastF1's sqlite HTTP cache).
  4. VERIFY: the PINNED FastF1 (project venv, 3.8.3) loads the staged session OFFLINE and must see the same driver,
     lap and (if fetched) telemetry-row counts the 3.9.x run saw. Not readable, or different -> abort.
  5. PROMOTE: copy into the real cache with saif1.data.cache_promote - never overwrites different bytes, never deletes,
     skips identical files, protects the 2024 Chinese GP telemetry; ALL OR NOTHING (a conflict aborts before any write).
     Raw telemetry (position/car data, ~90 MB a session) is NOT promoted unless you pass --promote-telemetry; when it was
     fetched but not promoted the staging run is KEPT (it is the only copy) and its path is printed.

    <fetch-venv>\\Scripts\\python.exe scripts\\fetch_session.py --year 2026 --round 18 --session R [--telemetry]

--dry-run does step 1's request WITHOUT signing in (no credential, no token): expect 401 today.
A kept staging run is promoted later, without a new sign-in or download, with scripts/promote_staged.py (same verify, same rules).
Back the cache up after a promotion - it is irreplaceable and still lives only on this machine.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from saif1.data import cache_promote as cp  # noqa: E402
from saif1.exceptions import PromotionRefused  # noqa: E402

DEFAULT_STAGING = ROOT / "data" / "staging"
PROBE_FILE = "SessionInfo.jsonStream"       # the small file FastF1 itself asks for first

# the fixed outcome vocabulary (so the failure kinds are never confused). NETWORK is the one whose remedy is "just retry":
# nothing is wrong with the account or the password, the machine could not reach the sign-in host.
OK, SIGNIN_FAILED, SIGNIN_REFUSED, BLOCKED, OTHER = "OK", "SIGN-IN FAILED", "SIGN-IN REFUSED", "STILL BLOCKED", "UNEXPECTED"
NETWORK = "NETWORK ERROR - RETRY"
_NETWORK_MARKERS = ("getaddrinfo", "name resolution", "name or service not known", "errno 11001", "errno 11002", "failed to resolve",
                    "failed to establish a new connection", "max retries exceeded", "connection refused", "connection reset",
                    "connection aborted", "connection error", "connectionerror", "network is unreachable", "timed out", "timeout")


def classify_signin_error(message: str) -> str:
    """SIGN-IN REFUSED when FastF1 says the account has no subscription; NETWORK ERROR when the sign-in host could not be reached
    (DNS, connection, timeout: retry, nothing is wrong with the account); otherwise SIGN-IN FAILED (credentials or flow)."""
    text = (message or "").lower()
    if "subscription" in text:
        return SIGNIN_REFUSED
    if any(marker in text for marker in _NETWORK_MARKERS):
        return NETWORK
    return SIGNIN_FAILED


def classify_probe(status) -> str:
    """The archive's answer to ONE request made WITH a valid sign-in."""
    if status == 200:
        return OK
    if status in (401, 403):
        return BLOCKED
    return OTHER


def compare_counts(fetched: dict, verified: dict, telemetry: bool) -> list[str]:
    """Differences between what the 3.9.x fetch saw and what the pinned FastF1 read back; [] means identical."""
    keys = ["drivers", "laps", "weather_rows", "race_control_rows"] + (["car_rows", "position_rows"] if telemetry else [])
    return [f"{k}: fetched {fetched.get(k)} but the pinned FastF1 read {verified.get(k)}" for k in keys if fetched.get(k) != verified.get(k)]


def main_checkout_root(root: Path = ROOT) -> Path | None:
    """The MAIN checkout when `root` is a linked git worktree, else `root` itself; None if git cannot say.

    Working from a worktree is the normal case here, and the things this tool needs - the irreplaceable cache and the
    project venv - live in the main checkout, which a worktree does not contain (data/cache is gitignored). git knows
    where the main checkout is: the parent of the repository's common git dir."""
    try:
        out = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=root,
                             capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    common = Path(out.stdout.strip()) if out.returncode == 0 and out.stdout.strip() else None
    return common.parent if common is not None and common.name == ".git" else None


def resolve_cache_dir(explicit=None, root: Path = ROOT, main_root: Path | None = None, environ=None) -> Path | None:
    """The real FastF1 cache: --cache-dir, else SAIF1_CACHE_DIR, else data/cache in this checkout if it exists, else in
    the main checkout if it exists, else None. An explicit path or env var is returned AS GIVEN even if it does not
    exist, so the caller can refuse it: a mistyped override must never silently fall back to a different cache, and an
    empty cache must never be created (3.8.3's offline mode reads missing data back as empty, so verification would
    'pass' against nothing)."""
    environ = os.environ if environ is None else environ
    if explicit:
        return Path(explicit)
    env = (environ.get("SAIF1_CACHE_DIR") or "").strip()
    if env:
        return Path(env).expanduser()
    for base in (root, main_root):
        if base is not None and (Path(base) / "data" / "cache").is_dir():
            return Path(base) / "data" / "cache"
    return None


def resolve_verify_python(root: Path = ROOT, main_root: Path | None = None, environ=None) -> Path | None:
    """The PROJECT venv's interpreter (FastF1 3.8.3): SAIF1_PYTHON (used only if it exists - a mistyped override
    never falls back to another interpreter), else .venv / venv in this checkout, else in the main checkout."""
    environ = os.environ if environ is None else environ
    if environ.get("SAIF1_PYTHON"):
        c = Path(environ["SAIF1_PYTHON"])
        return c if c.exists() else None
    for base in (root, main_root):
        if base is None:
            continue
        for name in (".venv", "venv"):
            c = Path(base) / name / "Scripts" / "python.exe"
            if c.exists():
                return c
    return None


class _TokenWatch(logging.Handler):
    """Counts log records containing the token, WITHOUT keeping or printing them."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.token, self.hits = None, 0

    def emit(self, record):
        try:
            if self.token and self.token in record.getMessage():
                self.hits += 1
        except Exception:  # noqa: BLE001
            pass


def _release_fastf1_cache(fastf1) -> None:
    """Close FastF1's HTTP-cache connection so the staging directory can be deleted."""
    try:
        session = fastf1.Cache._requests_session_cached
        if session is not None:
            session.close()
    except Exception:  # noqa: BLE001 - best effort; the caller reports a directory that could not be removed
        pass


def _fail(msg: str, code: int = 1) -> int:
    print(f"\nABORTED: {msg}")
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--round", type=int, required=True, dest="round_number")
    ap.add_argument("--session", required=True, help="R, S, Q, ...")
    ap.add_argument("--telemetry", action="store_true", help="also fetch position + car data (~18 MB over the wire, ~90 MB on disk)")
    ap.add_argument("--promote-telemetry", action="store_true", help="copy raw telemetry into the real cache (default: not promoted)")
    ap.add_argument("--no-promote", action="store_true", help="stop after VERIFY; leave the staging run for inspection")
    ap.add_argument("--staging-dir", default=str(DEFAULT_STAGING))
    ap.add_argument("--cache-dir", default=None, help="the real FastF1 cache (default: SAIF1_CACHE_DIR, else data/cache here, else in the main checkout)")
    ap.add_argument("--dry-run", action="store_true", help="no sign-in; just show what the archive answers without a token")
    args = ap.parse_args(argv)

    if args.promote_telemetry and not args.telemetry:
        return _fail("--promote-telemetry needs --telemetry", 2)
    if not args.dry_run and not sys.stdin.isatty():
        return _fail("this needs an interactive terminal so YOU can type the password; there is no unattended mode", 2)
    main_root = main_checkout_root(ROOT)
    cache_dir = resolve_cache_dir(args.cache_dir, ROOT, main_root)
    if not args.dry_run and (cache_dir is None or not cache_dir.is_dir()):
        looked = cache_dir if cache_dir is not None else f"{ROOT / 'data' / 'cache'} and {(main_root or ROOT) / 'data' / 'cache'}"
        return _fail(f"the real cache was not found (looked at: {looked}). Mount it, or pass --cache-dir / set SAIF1_CACHE_DIR; "
                     "refusing to create an empty one", 2)
    verify_python = resolve_verify_python(ROOT, main_root)
    if not args.dry_run and verify_python is None:
        return _fail("no project interpreter found to VERIFY with (looked for SAIF1_PYTHON, then .venv / venv in this checkout and in "
                     f"{main_root or 'the main checkout'}); without verification nothing is promoted", 2)
    if not args.dry_run:
        print(f"real cache: {cache_dir}\nverifying with: {verify_python}")

    os.environ.pop("F1_USERNAME", None)
    os.environ.pop("F1_PASSWORD", None)

    import fastf1  # noqa: PLC0415
    import fastf1._api as api  # noqa: PLC0415
    import requests  # noqa: PLC0415

    # The guard comes BEFORE the 3.9-only imports below: under 3.8.3 they raise ImportError (the auth module was renamed f1auth -> f1account in 3.9).
    if not fastf1.__version__.startswith("3.9"):
        return _fail(f"this must run under FastF1 3.9.x (a separate fetch venv), not {fastf1.__version__}; the project venv stays on the pinned 3.8.3", 2)

    from fastf1.exceptions import F1AuthError  # noqa: PLC0415
    from fastf1.internals.f1account import token_manager  # noqa: PLC0415

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(args.staging_dir) / f"{args.year}_R{args.round_number:02d}_{args.session}_{stamp}"
    staged_cache = run_dir / "cache"
    token_dir = Path(tempfile.mkdtemp(prefix="saif1-fetch-token-"))
    default_token = Path(token_manager._token_path)
    default_existed = default_token.exists()
    token_manager._token_path = token_dir / "token.json"
    watch = _TokenWatch()
    logging.getLogger().addHandler(watch)
    logging.getLogger("fastf1").addHandler(watch)
    keep_run = False
    token = None
    try:
        staged_cache.mkdir(parents=True)
        fastf1.Cache.enable_cache(str(staged_cache))
        print(f"fastf1 {fastf1.__version__}  session {args.year} round {args.round_number} {args.session}  staging run: {run_dir}")

        if not args.dry_run:
            print("\n--- 1. Sign in (type your own email and password when asked) ---")
            try:
                tok = token_manager.get(force_renew=True)
            except F1AuthError as exc:
                print(f"\n{classify_signin_error(str(exc))}: {exc}")
                return 1
            token, watch.token = tok.value, tok.value
            life = dt.timedelta(seconds=max(0, tok.expires_at - dt.datetime.now(dt.timezone.utc).timestamp()))
            print(f"SIGN-IN OK   SubscriptionStatus={tok.claims.get('SubscriptionStatus')}  token lifetime={life}")

        session = fastf1.get_session(args.year, args.round_number, args.session)
        headers = dict(api.headers)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        r = requests.get(api.base_url + session.api_path + PROBE_FILE, headers=headers, stream=True, timeout=30)
        status = r.status_code
        r.close()
        outcome = classify_probe(status)
        print(f"\nArchive answer for the session: HTTP {status}  ->  {outcome}")
        if args.dry_run:
            print("\nDRY RUN complete: nothing fetched, nothing staged, nothing promoted.")
            return 0
        if outcome != OK:
            return _fail(f"{outcome} (HTTP {status}) even with a valid sign-in; nothing fetched")

        print("\n--- 2. Fetch into staging (the real cache is not touched) ---")
        session.load(laps=True, telemetry=args.telemetry, weather=True, messages=True)
        fetched = {"drivers": len(session.drivers), "laps": int(len(session.laps)), "weather_rows": int(len(session.weather_data)),
                   "race_control_rows": int(len(session.race_control_messages))}
        if args.telemetry:
            fetched["car_rows"] = int(sum(len(d) for d in session.car_data.values()))
            fetched["position_rows"] = int(sum(len(d) for d in session.pos_data.values()))
        if not fetched["laps"]:
            return _fail("the session loaded with no laps; nothing to promote")
        inv = cp.inventory(staged_cache)
        print(f"fetched: {fetched}\nstaged:  {inv['files']} files, {inv['bytes'] / 1e6:.1f} MB ({inv['telemetry_bytes'] / 1e6:.1f} MB raw telemetry)")
        keep_run = args.telemetry and not args.promote_telemetry
        (run_dir / "fetch_report.json").write_text(json.dumps({"fetched": fetched, "inventory": inv}, indent=2), encoding="utf-8")

        print("\n--- 3. Leak scan: the token must appear nowhere in the staged files or the log ---")
        hits = cp.scan_for_secret(staged_cache, token)
        print(f"token found in staged files: {len(hits)}   in log records: {watch.hits}")
        if hits or watch.hits:
            keep_run = False
            shutil.rmtree(run_dir, ignore_errors=True)       # a staging run holding a credential is deleted, not kept
            return _fail("the sign-in token was found in the staged data or the log. The staging run was deleted. Do not paste this terminal anywhere; tell the engineer.")

        print("\n--- 4. Verify: the PINNED FastF1 reads the staged session offline ---")
        cmd = [str(verify_python), str(ROOT / "scripts" / "verify_staged.py"), "--staging-cache", str(staged_cache),
               "--year", str(args.year), "--round", str(args.round_number), "--session", args.session] + (["--telemetry"] if args.telemetry else [])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        last = (proc.stdout.strip().splitlines() or [""])[-1]
        if proc.returncode != 0 or not last.startswith("{"):
            keep_run = True
            return _fail(f"the pinned FastF1 could not read the staged session: {last or proc.stderr.strip()[-300:]}\n(staging run kept at {run_dir})")
        verified = json.loads(last)
        diffs = compare_counts(fetched, verified, args.telemetry)
        print(f"read back by FastF1 {verified.get('fastf1_version')}: {verified}")
        if diffs:
            keep_run = True
            return _fail("the pinned FastF1 reads something different from what was fetched: " + "; ".join(diffs) + f"\n(staging run kept at {run_dir})")
        print("identical counts: the pinned FastF1 reads what 3.9.x wrote.")

        print("\n--- 5. Promote ---")
        plan = cp.plan_promotion(staged_cache, cache_dir, include_telemetry=args.promote_telemetry)
        print(f"plan: {len(plan.to_copy)} new, {len(plan.identical)} already identical, {len(plan.excluded)} not promoted, {len(plan.conflicts)} conflicts")
        for rel, why in plan.excluded:
            print(f"  not promoted: {rel}  ({why})")
        if not plan.ok:
            keep_run = True
            return _fail("promotion would damage the cache; NOTHING was written:\n  " + "\n  ".join(f"{rel}: {why}" for rel, why in plan.conflicts) + f"\n(staging run kept at {run_dir})")
        if args.no_promote:
            keep_run = True
            print("--no-promote: stopping here. Staging run kept.")
            return 0
        try:
            done = cp.apply_plan(plan, staged_cache, cache_dir)
        except PromotionRefused as exc:
            keep_run = True
            return _fail(f"{exc}\n(staging run kept at {run_dir})")
        print(f"promoted {len(done)} file(s) into {cache_dir}")
        print("\nDONE. Back up data/cache now - it is irreplaceable and still lives only on this machine.")
        if keep_run:
            print(f"Raw telemetry was fetched but NOT promoted; the staging run is KEPT (it is the only copy): {run_dir}")
            print(f"To promote it later (verifies again first, no network): python scripts/promote_staged.py \"{run_dir}\" --promote-telemetry")
        return 0
    finally:
        _release_fastf1_cache(fastf1)      # Windows cannot delete the sqlite HTTP cache while FastF1 holds it open
        shutil.rmtree(token_dir, ignore_errors=True)
        if not keep_run and run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)
            if run_dir.exists():
                print(f"!! could not delete the staging run {run_dir}; delete it by hand")
        print(f"\nfastf1's default token file exists: {default_token.exists()}  ({default_token})")
        if default_token.exists() and not default_existed:
            print("!! this run created it - delete it: python -m fastf1 auth f1tv --clear")


if __name__ == "__main__":
    raise SystemExit(main())
