#!/usr/bin/env python
"""Thin wrapper kept for the existing name: the speed_traps backfill verifier. The logic lives in
scripts/verify_backfill.py (one verifier for every additive backfill)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import verify_backfill as _vb  # noqa: E402

SPEC = _vb.SPECS["speed_traps"]


def verify_texts(old_text: str, new_text: str) -> list[str]:
    return _vb.verify_texts(old_text, new_text, SPEC)


def main(argv=None) -> int:
    return _vb.main(["--kind", "speed_traps", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())
