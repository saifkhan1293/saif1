#!/usr/bin/env python
"""Prove a weather backfill changed NOTHING except the new `weather` block and the
two version lines - checked line by line against a git ref, not trusted.

For every result file changed relative to --base (default HEAD), this compares the
base text with the working text (line endings normalised) and requires that every
difference is exactly one of:
  - an INSERT of one contiguous block that begins `  "weather": {` and is a
    complete, balanced JSON member (the new block), or
  - a one-line REPLACE of the schema_version line `1.4` -> `1.5`, or
  - a one-line REPLACE of the methodology line `1.7.0` -> `1.8.0`.
Anything else (a changed generated_at, ingestion_pass, a number, a reordered key,
a trailing-whitespace difference) fails the file. It also confirms, per file, that
the parsed JSON minus `weather` and minus those two fields equals the base - an
independent, structural check - and that the file is schema 1.5 / methodology 1.8.0.

    python scripts/verify_weather_backfill.py --base HEAD
Exit 0 only if every changed file passes AND at least one file changed.
"""

from __future__ import annotations

import argparse
import difflib
import json
import subprocess
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_OLD = '  "schema_version": "1.4",'
SCHEMA_NEW = '  "schema_version": "1.5",'
METH_OLD = '    "saif1_methodology_version": "1.7.0",'
METH_NEW = '    "saif1_methodology_version": "1.8.0",'


def _lines(text: str) -> list[str]:
    return text.replace("\r\n", "\n").split("\n")


def _balanced_member(block: list[str]) -> bool:
    """The inserted lines form one complete `"weather": {...},` member."""
    if not block or not block[0].startswith('  "weather": {') or block[-1] != "  },":
        return False
    try:
        json.loads("{" + "\n".join(block).rstrip(",") + "}")
    except ValueError:
        return False
    return True


def verify_texts(old_text: str, new_text: str) -> list[str]:
    """Problems found comparing a base file with its backfilled version; [] means clean."""
    old, new = _lines(old_text), _lines(new_text)
    problems: list[str] = []
    weather_inserts = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        a, b = old[i1:i2], new[j1:j2]
        if tag == "insert" and _balanced_member(b):
            weather_inserts += 1
        elif tag == "replace" and (a, b) in (([SCHEMA_OLD], [SCHEMA_NEW]), ([METH_OLD], [METH_NEW])):
            pass
        else:
            problems.append(f"unexpected {tag}: -{a[:3]} +{b[:3]}")
    if weather_inserts != 1:
        problems.append(f"expected exactly one weather block insert, found {weather_inserts}")
    try:
        od, nd = json.loads(old_text), json.loads(new_text)
        nd_w = dict(nd)
        nd_w.pop("weather", None)
        nd_w["schema_version"] = od["schema_version"]
        nd_w["provenance"] = {**nd["provenance"], "saif1_methodology_version": od["provenance"]["saif1_methodology_version"]}
        if nd_w != od:
            problems.append("parsed JSON differs beyond weather + the two version fields")
        if list(nd).index("weather") != list(nd).index("track_conditions") + 1:
            problems.append("weather is not directly after track_conditions")
        if nd["schema_version"] != "1.5" or nd["provenance"]["saif1_methodology_version"] != "1.8.0":
            problems.append("versions are not 1.5 / 1.8.0")
        for keep in ("generated_at", "ingestion_pass"):
            if nd["provenance"].get(keep) != od["provenance"].get(keep):
                problems.append(f"provenance.{keep} changed")
    except (ValueError, KeyError) as exc:
        problems.append(f"unparseable: {exc}")
    return problems


def changed_result_files(base: str) -> list[str]:
    out = subprocess.run(["git", "diff", "--name-only", base, "--", "data/results"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [p for p in out.splitlines() if Path(p).name[:4].isdigit()]


def base_text(base: str, rel: str) -> Optional[str]:
    r = subprocess.run(["git", "show", f"{base}:{rel}"], cwd=ROOT, capture_output=True)
    return r.stdout.decode("utf-8") if r.returncode == 0 else None


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="HEAD")
    args = ap.parse_args(argv)
    files = changed_result_files(args.base)
    bad = 0
    for rel in files:
        old = base_text(args.base, rel)
        problems = ["file is new, not a backfill of an existing one"] if old is None else verify_texts(old, (ROOT / rel).read_text(encoding="utf-8"))
        if problems:
            bad += 1
            print(f"FAIL {rel}: {problems[:3]}")
    print(f"{len(files)} changed result file(s) checked against {args.base}: {len(files) - bad} clean, {bad} failed")
    return 0 if files and not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
