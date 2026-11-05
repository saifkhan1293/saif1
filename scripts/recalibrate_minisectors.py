#!/usr/bin/env python
"""Recompute the CALIBRATION of existing minisector profile files from the laps already persisted in them - no telemetry, no
cache, no network. Used when the calibration method changes (here: method 1.0.0 -> 1.1.0, schema 1.0 -> 1.1: the validation
instrument was replaced and the common-mode factor dropped) while the per-lap profiles, geometry, provenance and
verification are unchanged.

  python scripts/recalibrate_minisectors.py data/profiles/*.minisectors.json [--dry-run]

Calibration is a function of the persisted laps alone, so the result is identical to what a fresh derivation from the raw
telemetry would write (a test asserts it). The raw telemetry is not read and nothing is deleted. An already-current file is
reported unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from saif1 import minisector_store as store  # noqa: E402
from saif1.analysis import minisectors as ms  # noqa: E402

ACCEPTED_SCHEMAS = ("1.0", "1.1", "1.2", "1.3", store.SCHEMA_VERSION)


def recalibrated(doc: dict) -> dict:
    """The document with its calibration recomputed from its own laps, and the versions brought up to date."""
    if doc.get("schema_version") not in ACCEPTED_SCHEMAS:
        raise store.MinisectorFileError(f"schema_version {doc.get('schema_version')!r} is not one of {ACCEPTED_SCHEMAS}")
    out = dict(doc)
    out["schema_version"] = store.SCHEMA_VERSION
    out["minisector_method_version"] = ms.MINISECTOR_METHOD_VERSION
    store.validate_document(out)                                                    # the laps must reconcile before anything is recalibrated
    out["calibration"] = ms.calibrate(ms.profiles_from_document(out))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    status = 0
    for name in args.files:
        path = Path(name)
        try:
            doc = recalibrated(json.loads(path.read_text(encoding="utf-8")))
        except (store.MinisectorFileError, OSError, ValueError) as exc:
            print(f"REFUSED {path}: {exc}")
            status = 1
            continue
        if args.dry_run:
            print(f"dry run: {path} would be recalibrated")
            continue
        if store.profile_filename(doc["session"]) != path.name:
            print(f"REFUSED {path}: the file name does not match its own session ({store.profile_filename(doc['session'])}); nothing written")
            status = 1
            continue
        out_path, outcome = store.save_document(doc, path.parent, replace=True)
        again = store.load_document(out_path)
        if json.dumps(ms.calibrate(ms.profiles_from_document(again)), sort_keys=True) != json.dumps(again["calibration"], sort_keys=True):
            print(f"ABORTED {path}: recalibrating the written file does not reproduce its calibration")
            return 1
        print(f"{outcome}: {path}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
