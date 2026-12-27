#!/usr/bin/env python
"""Derive a session's minisector profile file (data/profiles/*.minisectors.json) from raw telemetry already in the local cache.

OFFLINE ONLY. It reads the FastF1 cache (it never contacts F1's archive - saif1.data.loader blocks it) and refuses a session
whose raw telemetry reads back empty. It never deletes anything.

  python scripts/derive_minisectors.py --year 2026 --round 18 --session R [--cache-dir D] [--profiles-dir D] [--replace]

STEPS: load the session with telemetry -> refuse empty telemetry -> per-lap arrays -> profiles (every lap's 25 durations
must reconcile to its timing: HARD GATE) -> null calibration -> write the file atomically -> RE-READ it and check that it
validates and that calibrating the persisted laps reproduces the persisted calibration exactly. An existing file whose
bytes differ is never overwritten without --replace; an identical one is reported unchanged (running twice is a no-op).

AFTER A VERIFIED DERIVATION the two raw-telemetry pickles (car_data.ff1pkl, position_data.ff1pkl) are no longer needed here.
This tool does NOT delete them and never will: copy the whole cache directory to a backup first (a pickle-only copy is not a
cache), then remove those two files by hand. The digests of everything the profiles were derived from are printed and recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from saif1 import minisector_store as store  # noqa: E402
from saif1.analysis import minisectors as ms  # noqa: E402
from saif1.config import DEFAULT_CACHE_DIR, SessionRequest  # noqa: E402
from saif1.exceptions import SAIF1Error  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_files(cache_dir: Path, api_path: str) -> list[dict]:
    """The session's .ff1pkl files in the cache with their digests, relative to the cache root."""
    root = Path(cache_dir) / api_path.replace("/static/", "").strip("/")
    return [{"path": p.relative_to(cache_dir).as_posix(), "sha256": sha256_file(p)} for p in sorted(root.glob("*.ff1pkl"))]


def _bin_range(b: dict) -> str:
    """How docs/api_contract.md writes a common-lap bin: the last one is open-ended."""
    return f"{b['common_laps_from']}-{b['common_laps_to']}" if b["common_laps_to"] is not None else f"{b['common_laps_from']}+"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--round", type=int, required=True, dest="round_number")
    ap.add_argument("--session", default="R")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--profiles-dir", default=str(store.DEFAULT_PROFILES_DIR))
    ap.add_argument("--replace", action="store_true", help="overwrite an existing file that holds a different derivation")
    args = ap.parse_args(argv)

    import fastf1  # noqa: PLC0415 - only the capture step needs it
    from saif1.data import telemetry_capture as cap  # noqa: PLC0415
    from saif1.data.cache import enable_cache  # noqa: PLC0415
    from saif1.data.loader import load_session  # noqa: PLC0415

    cache_dir = Path(args.cache_dir)
    if not cache_dir.is_dir():
        print(f"ABORTED: the cache {cache_dir} does not exist; refusing to create an empty one")
        return 2
    enable_cache(cache_dir)
    try:
        session = load_session(SessionRequest(year=args.year, round_number=args.round_number, session_type=args.session),
                               laps=True, telemetry=True, weather=False, messages=True, allow_missing_lap1_times=True)   # messages: race control marks the deleted laps
        rows = cap.require_telemetry(session)
        laps, counts = cap.laps_from_session(session)
        cap.require_telemetry_coverage(counts)
        sess = {"year": args.year, "round_number": args.round_number, "session_type": args.session,
                "event_name": str(session.event["EventName"]), "session_date": str(session.date.date())}
        provenance = {"fastf1_version": fastf1.__version__, "source_files": source_files(cache_dir, session.api_path),
                      "telemetry_rows": rows, **counts}
        doc = ms.derive_document(laps, sess, provenance, store.SCHEMA_VERSION)
    except SAIF1Error as exc:
        print(f"ABORTED: {type(exc).__name__}: {exc}")
        return 1
    path, outcome = store.save_document(doc, Path(args.profiles_dir), replace=args.replace)
    again = store.load_document(path)
    recal = ms.calibrate(ms.profiles_from_document(again))
    if json.dumps(recal, sort_keys=True) != json.dumps(again["calibration"], sort_keys=True):
        print(f"ABORTED: calibrating the persisted laps does not reproduce the persisted calibration ({path}); do not trust this file")
        return 1
    report(doc, path, outcome)
    return 0


def report(doc: dict, path, outcome: str) -> None:
    """What a finished derivation prints. A separate function because it reads keys of the calibration block:
    when that schema moves, a test over the persisted profile files catches this, instead of a 29-minute
    derivation ending in a traceback with its documentation step never reached."""
    v = doc["verification"]
    print(f"{outcome}: {path}\n  laps derived {v['laps_derived']} of {v['laps_candidates']} candidates, excluded {v['excluded']}, "
          f"reconciliation max |error| {v['reconcile_max_abs_s_persisted_bytes']:.2e} s from the persisted bytes ({v['reconcile_max_abs_s_before_rounding']:.2e} s before rounding)\n  re-read: validates, and the calibration reproduces exactly")
    for kind in ("pair", "triple"):
        kb = doc["calibration"][kind]
        t = kb["tables"][kb["primary_solver"]]       # five tables are persisted per kind; the API reads the one primary_solver names, so report that one
        print(f"  {kind}: " + ("not feasible (too few drivers with enough laps)" if not t["feasible"] else
              f"thresholds T(10)={t['table']['10']:.3f}s .. T({t['kmax']})={t['table'][str(t['kmax'])]:.3f}s, "
              f"common-mode factor {kb['common_mode_factor']:.3f} (solver {kb['primary_solver']})"))
    print("  derived from (sha256):")
    for f in doc["provenance"]["source_files"]:
        print(f"    {f['sha256']}  {f['path']}")
    print("\n  numbers that must now appear in docs/api_contract.md (a test requires every bin of EVERY instrument of every profile file; commit them with this file):")
    for kind, noun in (("pair", "pairs"), ("triple", "triples")):
        kb = doc["calibration"][kind]
        cross = kb["cross_check_validation"]
        order = [k for k in kb["tables"] if k in cross] + [k for k in cross if k not in kb["tables"]]   # the tables order is the contract's order; anything new lands at the end rather than vanishing
        for label, source in [(f"{kb['primary_solver']} (primary)", kb["validation"])] + [(f"{k} cross-check", cross[k]) for k in order]:
            cells = [f"(none with {_bin_range(b)} laps)" if not b[noun]
                     else f"{100 * b['lap_difference_estimate']:.1f}% / {100 * b['bootstrap_estimate']:.1f}%"
                     for b in source["bins"]]
            print(f"    {kind} {label}: " + ", ".join(cells))
    print("\nThe raw telemetry pickles (car_data / position_data) can now be removed BY HAND - after copying the WHOLE cache directory "
          "to a backup (a pickle-only copy does not load). This tool deletes nothing.")


if __name__ == "__main__":
    raise SystemExit(main())
