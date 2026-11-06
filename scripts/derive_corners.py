#!/usr/bin/env python
"""Derive a session's corner-marker artifact (data/corners/*.corners.json) from its persisted minisector profile and the cached third-party corner list.

OFFLINE ONLY by default: it reads the profile (data/profiles), the circuit key from the session_info FastF1 cached, and the MultiViewer response from FastF1's HTTP
cache with offline mode on - it makes no request, needs no F1 account and no telemetry, and touches no profile, calibration or threshold.

  python scripts/derive_corners.py --year 2024 --round 5 --session R [--cache-dir D] [--profiles-dir D] [--corners-dir D] [--replace] [--online]

--online lets a corner list that is NOT cached be read from api.multiviewer.app (a public API, no authentication) and cached; it is never the default.
It REFUSES (writes nothing) if the projected corners are not in track order or any corner projects further than the residual bound from the outline.
An existing file whose bytes differ is never overwritten without --replace; an identical one is reported unchanged.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from saif1 import corners as cn  # noqa: E402
from saif1 import minisector_store as store  # noqa: E402
from saif1.config import DEFAULT_CACHE_DIR  # noqa: E402
from saif1.data import corner_capture as cap  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--round", type=int, required=True, dest="round_number")
    ap.add_argument("--session", default="R")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--profiles-dir", default=str(store.DEFAULT_PROFILES_DIR))
    ap.add_argument("--corners-dir", default=str(cn.DEFAULT_CORNERS_DIR))
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--online", action="store_true", help="allow reading an UNCACHED corner list from the public MultiViewer API (default: offline)")
    args = ap.parse_args(argv)

    cache_dir = Path(args.cache_dir)
    if not cache_dir.is_dir():
        print(f"ABORTED: the cache {cache_dir} does not exist; refusing to create an empty one")
        return 2
    doc = store.find_document(args.year, args.round_number, args.session, Path(args.profiles_dir))
    if doc is None:
        print(f"ABORTED: no minisector profile for {args.year} round {args.round_number} {args.session} in {args.profiles_dir}")
        return 2
    try:
        circuit = cap.circuit_from_session_info(cache_dir, args.year, doc["session"]["session_date"], doc["session"]["event_name"])
        src = cap.fetch_corner_rows(cache_dir, args.year, circuit["key"], offline=not args.online)
        art = cn.build_artifact(doc, circuit_key=circuit["key"], circuit_short_name=circuit["short_name"], source_rows=src["rows"],
                                rotation=src["rotation"], fastf1_version=src["fastf1_version"])
        path, outcome = cn.save_artifact(art, Path(args.corners_dir), replace=args.replace)
    except (cap.CornerSourceError, cn.CornerError) as exc:
        print(f"ABORTED: {type(exc).__name__}: {exc}")
        return 1
    if cn.rederive(cn.load_artifact(path), doc) != art:
        print(f"ABORTED: re-deriving {path} from itself and the profile does not reproduce it")
        return 1
    v = art["verification"]
    print(f"{outcome}: {path}\n  circuit {circuit['short_name']} (key {circuit['key']}), {v['corners']} corners, strictly in track order\n"
          f"  residual median {v['residual_median_m']} m, max {v['residual_max_m']} m (bound {v['residual_bound_m']} m)\n"
          f"  outline rebuilt {v['outline_length_m_rebuilt']} m, stored {v['outline_length_m_stored']} m; segments holding a corner {v['segments_with_a_corner']} of 25; "
          f"corners within 0.05 of a segment edge {v['corners_within_0_05_of_a_segment_edge']}\n  re-derives from itself and the profile with no cache")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
