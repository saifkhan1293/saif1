#!/usr/bin/env python
"""VERIFY step of the fetch pipeline: can the PINNED FastF1 read a staged session, entirely offline?

Run under the PROJECT venv (FastF1 3.8.3) by scripts/fetch_session.py after a 3.9.x fetch has written a staging
cache. It loads the staged session from that directory in FastF1's OFFLINE mode (a cache miss is an error, never a
network request - so nothing is fetched, no credential is needed or used) and prints ONE JSON line of counts that the
fetch tool compares with what the 3.9.x run saw. If the pinned version cannot read what the newer one wrote -
or reads something different - nothing is promoted.

    python scripts/verify_staged.py --staging-cache DIR --year 2026 --round 18 --session R [--telemetry]
Exit 0 and one JSON line on success; exit 1 and the reason on failure.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--staging-cache", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--round", type=int, required=True, dest="round_number")
    ap.add_argument("--session", required=True)
    ap.add_argument("--telemetry", action="store_true")
    args = ap.parse_args(argv)

    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    import fastf1  # noqa: PLC0415

    try:
        fastf1.Cache.enable_cache(args.staging_cache)
        fastf1.Cache.offline_mode(True)          # a cache miss raises; nothing can be fetched
        session = fastf1.get_session(args.year, args.round_number, args.session)
        session.load(laps=True, telemetry=args.telemetry, weather=True, messages=True)
        out = {
            "fastf1_version": fastf1.__version__,
            "event": str(session.event["EventName"]),
            "drivers": len(session.drivers),
            "laps": int(len(session.laps)),
            "weather_rows": int(len(session.weather_data)),
            "race_control_rows": int(len(session.race_control_messages)),
        }
        if args.telemetry:
            out["car_rows"] = int(sum(len(df) for df in session.car_data.values()))
            out["position_rows"] = int(sum(len(df) for df in session.pos_data.values()))
        # FastF1's offline mode does NOT raise for data that is missing from the cache: its load steps swallow the
        # miss and leave the data empty (measured: a session with no cached telemetry reads back as 0 rows, no error).
        # So emptiness is checked here and is a failure, not a quiet "0".
        empty = [k for k in ("laps", "drivers") + (("car_rows", "position_rows") if args.telemetry else ()) if not out.get(k)]
        if empty:
            print(f"VERIFY FAILED: the staged cache reads back EMPTY for {empty} (not in the staged cache, or unreadable by this FastF1)")
            return 1
    except Exception as exc:  # noqa: BLE001 - the reason is the whole point of this script
        print(f"VERIFY FAILED: {type(exc).__name__}: {str(exc)[:300]}")
        return 1
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
