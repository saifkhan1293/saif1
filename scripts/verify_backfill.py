#!/usr/bin/env python
"""Prove a backfill changed NOTHING except one new top-level block and the two version
lines - checked line by line against a git ref, not trusted. One verifier for every
additive backfill (weather 1.5, speed traps 1.6, and the next), parametrised by a SPEC:
the new key, the key it is placed after, and the old -> new schema and methodology.

For every result file changed relative to --base (default HEAD), this compares the base text
with the working text (line endings normalised) and requires that every difference is exactly
one of:
  - an INSERT of one contiguous block that begins `  "<key>": {` and is a complete, balanced
    JSON member (the new block), or
  - a one-line REPLACE of the schema_version line, old -> new, or
  - a one-line REPLACE of the methodology line, old -> new.
Anything else (a changed generated_at, ingestion_pass, a number, a reordered key, a
trailing-whitespace difference) fails the file. It also confirms, per file, that the parsed
JSON minus the new key and minus those two fields equals the base - an independent,
structural check - that the new key sits directly after its anchor key, and that the file
is at the new versions.

    python scripts/verify_backfill.py --base main            # spec chosen from the corpus's schema
    python scripts/verify_backfill.py --base HEAD --kind weather
Exit 0 only if every changed file passes AND at least one file changed.
"""

from __future__ import annotations

import argparse
import difflib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Spec:
    key: str                 # the new top-level key
    after: str               # the key it is placed directly after
    schema: tuple            # (old, new)
    methodology: tuple       # (old, new)


SPECS = {
    "weather": Spec("weather", "track_conditions", ("1.4", "1.5"), ("1.7.0", "1.8.0")),
    "speed_traps": Spec("speed_traps", "weather", ("1.5", "1.6"), ("1.8.0", "1.9.0")),
}


def spec_for_corpus() -> Spec:
    """The spec whose NEW schema is the one the working corpus is at, so the verifier always
    describes the most recent backfill rather than being pinned to an old one."""
    first = sorted((ROOT / "data" / "results").glob("[0-9][0-9][0-9][0-9]_*.json"))[0]
    schema = json.loads(first.read_text(encoding="utf-8")).get("schema_version")
    for spec in SPECS.values():
        if spec.schema[1] == schema:
            return spec
    raise SystemExit(f"no verifier spec for corpus schema {schema!r}; add one to SPECS")


def _lines(text: str) -> list[str]:
    return text.replace("\r\n", "\n").split("\n")


def _schema_line(v: str) -> str:
    return f'  "schema_version": "{v}",'


def _meth_line(v: str) -> str:
    return f'    "saif1_methodology_version": "{v}",'


def _balanced_member(block: list[str], key: str) -> bool:
    """The inserted lines form one complete `"<key>": {...},` member."""
    if not block or not block[0].startswith(f'  "{key}": {{') or block[-1] != "  },":
        return False
    try:
        json.loads("{" + "\n".join(block).rstrip(",") + "}")
    except ValueError:
        return False
    return True


def verify_texts(old_text: str, new_text: str, spec: Spec) -> list[str]:
    """Problems found comparing a base file with its backfilled version; [] means clean."""
    old, new = _lines(old_text), _lines(new_text)
    allowed = (([_schema_line(spec.schema[0])], [_schema_line(spec.schema[1])]),
               ([_meth_line(spec.methodology[0])], [_meth_line(spec.methodology[1])]))
    problems: list[str] = []
    inserts = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        a, b = old[i1:i2], new[j1:j2]
        if tag == "insert" and _balanced_member(b, spec.key):
            inserts += 1
        elif tag == "replace" and (a, b) in allowed:
            pass
        else:
            problems.append(f"unexpected {tag}: -{a[:3]} +{b[:3]}")
    if inserts != 1:
        problems.append(f"expected exactly one {spec.key} block insert, found {inserts}")
    try:
        od, nd = json.loads(old_text), json.loads(new_text)
        nd_w = dict(nd)
        nd_w.pop(spec.key, None)
        nd_w["schema_version"] = od["schema_version"]
        nd_w["provenance"] = {**nd["provenance"], "saif1_methodology_version": od["provenance"]["saif1_methodology_version"]}
        if nd_w != od:
            problems.append(f"parsed JSON differs beyond {spec.key} + the two version fields")
        if list(nd).index(spec.key) != list(nd).index(spec.after) + 1:
            problems.append(f"{spec.key} is not directly after {spec.after}")
        if nd["schema_version"] != spec.schema[1] or nd["provenance"]["saif1_methodology_version"] != spec.methodology[1]:
            problems.append(f"versions are not {spec.schema[1]} / {spec.methodology[1]}")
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
    ap.add_argument("--kind", choices=sorted(SPECS), default=None, help="default: chosen from the corpus's schema")
    args = ap.parse_args(argv)
    spec = SPECS[args.kind] if args.kind else spec_for_corpus()
    files = changed_result_files(args.base)
    bad = 0
    for rel in files:
        old = base_text(args.base, rel)
        problems = ["file is new, not a backfill of an existing one"] if old is None else verify_texts(old, (ROOT / rel).read_text(encoding="utf-8"), spec)
        if problems:
            bad += 1
            print(f"FAIL {rel}: {problems[:3]}")
    print(f"{len(files)} changed result file(s) checked against {args.base} [{spec.key}]: {len(files) - bad} clean, {bad} failed")
    return 0 if files and not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
