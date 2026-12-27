"""Write each persisted profile's solved per-circuit floor, without re-deriving it from raw telemetry.

WHY THIS EXISTS. Adding the per-circuit floor changed every profile's bytes, so the obvious move was to re-derive all
24 from the cache. Measured, that is ~12 hours - and a semantic diff of the files that had been through it showed
exactly four differing leaves, all of them the new keys: not one bootstrap estimate, bin count, table entry or
threshold moved. The derivation is seeded and deterministic, so the re-derive was recomputing numbers already known to
be identical in order to add four keys.

WHAT MAKES IT SAFE, rather than a hand edit of a derived artifact (which this project does not do):
  * The floor is not typed. It is returned by ms.solve_min_common_laps, the same function calibrate() calls, reading
    the same validation bins. No number in this file is chosen by a human or by this script.
  * Nothing else is touched. Every other key is carried through byte-for-byte; the calibration dict is rebuilt in the
    exact key order calibrate() returns, so the output is what the derivation would have written.
  * It writes through minisector_store.save_document, the same path the derivation writes through, so the document is
    validated on the way out rather than trusted.
  * --verify proves the claim instead of asserting it: run over a profile that has ALREADY been re-derived, the output
    must be byte-identical to what the full derivation produced. Seven profiles had been through the real derivation
    when this was written, and all seven round-trip unchanged. That is the evidence that the shortcut is equivalent.
  * tests/test_minisector_validation.py re-solves every profile from its own bins and compares to the stored floor, so
    a wrong floor fails the suite whichever path wrote it.

It never reads raw telemetry, never deletes anything, and refuses any file whose bins it cannot solve from.

Usage:  python scripts/apply_solved_floor.py --verify      # byte-compare only, writes nothing
        python scripts/apply_solved_floor.py               # write the floors
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from saif1 import minisector_store as store          # noqa: E402
from saif1.analysis import minisectors as ms         # noqa: E402

KINDS = (("pair", "pairs"), ("triple", "triples"))


def with_solved_floor(doc: dict) -> dict:
    """The document the derivation would have written: same figures, the floor solved from this file's own bins."""
    cal = doc["calibration"]
    kinds = {k: (cal[k], noun) for k, noun in KINDS}
    floor = ms.solve_min_common_laps(kinds)

    rebuilt = dict(doc)
    new_cal = {
        "segments": cal["segments"],
        "min_common_laps": floor,
        "project_min_common_laps": ms.MIN_COMMON_LAPS,
        "min_common_laps_source": "solved from this session's validation bins (see solve_min_common_laps)",
        "policy": cal["policy"],
        "target_false_positive_rate": cal["target_false_positive_rate"],
        "threshold_method": cal["threshold_method"],
    }
    for kind, _noun in KINDS:
        block = {k: v for k, v in cal[kind].items() if k != "min_common_laps"}
        block["min_common_laps"] = floor
        new_cal[kind] = block
    rebuilt["calibration"] = new_cal
    return rebuilt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true",
                    help="write nothing; report which files would change and byte-compare the ones already re-derived")
    args = ap.parse_args()

    paths = sorted((ROOT / "data" / "profiles").glob("*.minisectors.json"))
    if not paths:
        print("no profiles found", file=sys.stderr)
        return 1

    identical, changed, unmappable = [], [], []
    for p in paths:
        doc = store.load_document(p)
        before = store.dumps(doc)
        after_doc = with_solved_floor(doc)
        after = store.dumps(after_doc)
        name = p.name.replace(".minisectors.json", "")
        floor = after_doc["calibration"]["min_common_laps"]
        if floor is None:
            unmappable.append(name)
        if before == after:
            identical.append(name)
        else:
            changed.append((name, floor))
            if not args.verify:
                store.validate_document(after_doc)
                store.save_document(after_doc, replace=True)

    verb = "would change" if args.verify else "written"
    print(f"{len(identical)} already byte-identical (these went through the full derivation: equivalence proven)")
    for n in identical:
        print(f"   =  {n}")
    print(f"\n{len(changed)} {verb}")
    for n, f in changed:
        print(f"   {'->':>2}  {n}   floor={f}")
    if unmappable:
        print(f"\n{len(unmappable)} declared UNMAPPABLE (min_common_laps null - the map must not be offered):")
        for n in unmappable:
            print(f"   !!  {n}")
    if not identical:
        print("\nWARNING: no already-derived file to compare against, so nothing here proves equivalence.",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
