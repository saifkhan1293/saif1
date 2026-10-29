#!/usr/bin/env python
"""Is the working _ingest_status.json an IDENTICAL REPEAT of a failure that is already committed?

Used by scripts/run_ingest_local.ps1 to avoid committing the same failure every day. The status file's
timestamp changes on every run, so without this a run that fails the same way daily adds a commit a day
to a public repository's history - permanent noise that says nothing new.

    exit 0   suppress the commit: the file on disk differs from HEAD's copy ONLY by its timestamp, and
             that committed copy is itself a non-ok outcome (failed / rate_limited).
    exit 1   commit it (anything else: a first occurrence, a different error, a different session or
             counts, a recovery to "ok", no committed copy, or ANY doubt).

DELIBERATE CHOICES
  - Only NON-OK outcomes are suppressed. An identical "ok" run (nothing due) is a heartbeat: its committed
    timestamp is how a reader of the repository tells "nothing to do" from "ingestion has died". Suppressing
    failures loses nothing - the committed copy already says "failed".
  - It fails OPEN. Unreadable / missing / odd input exits 1 (commit), never 0: visibility beats quiet.
  - The file on disk is NEVER touched here. It keeps updating every run (age and last_attempt stay
    truthful through GET /ingest-status); only the COMMIT is skipped.
  - Standard library only, so it runs under any interpreter and is importable by tests.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Optional

STATUS_PATH = "data/results/_ingest_status.json"
VOLATILE = ("timestamp",)          # the only field allowed to differ for a repeat


def signature(doc: dict) -> dict:
    """Everything that says WHAT happened, without WHEN."""
    return {k: v for k, v in doc.items() if k not in VOLATILE}


def is_identical_failure_repeat(committed: Optional[dict], working: Optional[dict]) -> bool:
    """True only when both documents are non-ok and identical apart from the timestamp."""
    if not isinstance(committed, dict) or not isinstance(working, dict):
        return False
    if committed.get("outcome") in (None, "ok") or working.get("outcome") in (None, "ok"):
        return False
    return signature(committed) == signature(working)


def _load_committed(repo: Path) -> Optional[dict]:
    r = subprocess.run(["git", "show", f"HEAD:{STATUS_PATH}"], cwd=repo, capture_output=True)
    if r.returncode != 0:
        return None
    try:
        return json.loads(r.stdout.decode("utf-8-sig"))
    except ValueError:
        return None


def main(argv: Optional[list[str]] = None) -> int:
    repo = Path(argv[0] if argv else ".").resolve()
    try:
        working = json.loads((repo / STATUS_PATH).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        print("status file unreadable - commit it")
        return 1
    committed = _load_committed(repo)
    if is_identical_failure_repeat(committed, working):
        print(f"identical repeat of the committed {working.get('outcome')!r} status - not committing")
        return 0
    print("not an identical repeat of a committed failure - commit it")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
