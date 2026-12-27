"""The ONLY way anything enters the real FastF1 cache: stage -> verify -> promote.

WHY THIS EXISTS. The cache (data/cache) holds the raw timing data for every ingested session, and F1's
archive no longer serves it to anyone without a login - so the cache is IRREPLACEABLE, and a fetch under a
newer FastF1 must never be able to damage it. A fetch therefore writes into a separate STAGING directory;
the staged session is then verified (by the pinned FastF1, offline) and only then copied in, by this module,
under rules that make damage impossible by construction:

  * it NEVER overwrites a file whose bytes differ, and NEVER deletes anything. A conflict aborts the whole
    promotion BEFORE the first byte is written (plan first, then copy) - not a warning that carries on.
  * a destination that already holds identical bytes is skipped (re-running is safe).
  * RAW TELEMETRY (position_data / car_data) is not promoted unless explicitly asked: it is ~91 MB a session
    on disk, and the derived result is a few KB (see the retention proposal).
  * FastF1's HTTP cache (an sqlite file) is never promoted - it is a request cache, not session data.
  * PROTECTED directories take no write at all. The 2024 Chinese GP holds the only raw telemetry in the
    cache and the only evidence base the track-dominance derivation was developed on; no fetch, retention
    rule or promotion may touch it.

Standard library only, so the fetch tool (which runs under a different FastF1 than the project) and the
tests can both import it.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from saif1.exceptions import PromotionRefused

DATA_SUFFIX = ".ff1pkl"
TELEMETRY_FILES = ("position_data.ff1pkl", "car_data.ff1pkl")

# Relative to the cache root, posix separators. Nothing under these is ever written, replaced or deleted.
PROTECTED_DIRS = ("2024/2024-04-21_Chinese_Grand_Prix",)


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def staged_files(staging: Path) -> list[str]:
    """Relative posix paths of every session-data file (*.ff1pkl) under `staging`, sorted."""
    root = Path(staging)
    return sorted(p.relative_to(root).as_posix() for p in root.rglob(f"*{DATA_SUFFIX}") if p.is_file())


def is_protected(rel: str, protected: tuple = PROTECTED_DIRS) -> bool:
    rel = rel.replace("\\", "/")
    return any(rel == d or rel.startswith(d.rstrip("/") + "/") for d in protected)


@dataclass
class Plan:
    to_copy: list[str] = field(default_factory=list)       # new files: the destination does not exist
    identical: list[str] = field(default_factory=list)     # the destination already holds these exact bytes
    excluded: list[tuple] = field(default_factory=list)    # (rel, reason): deliberately not promoted
    conflicts: list[tuple] = field(default_factory=list)   # (rel, reason): would overwrite, or touch a protected dir

    @property
    def ok(self) -> bool:
        return not self.conflicts


def plan_promotion(staging: Path, cache: Path, *, include_telemetry: bool = False, telemetry_only: bool = False,
                   protected: tuple = PROTECTED_DIRS) -> Plan:
    """What promoting `staging` into `cache` would do. Reads only; writes nothing.

    `telemetry_only` narrows the plan to the raw telemetry files and EXCLUDES every other staged file, rather
    than weakening any rule about the files it does promote: those are still refused if the cache holds
    different bytes, still refused under a protected directory, and still all-or-nothing.

    Why it exists (2026-12-25): F1's archive revises a session's timing after the fact. Re-fetching a race for
    its telemetry therefore arrives with `_extended_timing_data.ff1pkl` that differs from the copy the
    persisted analysis in data/results/ was computed from - measured on Australia 2026: 4 rows of 1004 with
    sector times up to 159 ms apart, and one extra LapTime. Promoting that would silently put the cache and
    the analysis out of step, so the planner is right to refuse it. But the telemetry beside it is exactly
    what a track map needs and usually does not exist in the cache at all. This flag takes that and leaves
    the timing alone, instead of forcing a choice between an aborted promotion and an unintended rewrite.
    """
    if telemetry_only and not include_telemetry:
        raise ValueError("telemetry_only needs include_telemetry: it narrows what is promoted, it does not promote more")
    staging, cache = Path(staging), Path(cache)
    plan = Plan()
    for rel in staged_files(staging):
        name = rel.rsplit("/", 1)[-1]
        if name in TELEMETRY_FILES and not include_telemetry:
            plan.excluded.append((rel, "raw telemetry (promote with include_telemetry=True)"))
            continue
        if telemetry_only and name not in TELEMETRY_FILES:
            plan.excluded.append((rel, "telemetry_only: left as it is in the cache"))
            continue
        dest = cache / rel
        if dest.exists():
            if file_digest(dest) == file_digest(staging / rel):
                plan.identical.append(rel)
            elif is_protected(rel, protected):
                plan.conflicts.append((rel, "protected: holds different bytes and nothing under it may change"))
            else:
                plan.conflicts.append((rel, "differs: the cache already holds different bytes for this file"))
        elif is_protected(rel, protected):
            plan.conflicts.append((rel, "protected: nothing may be added under this directory"))
        else:
            plan.to_copy.append(rel)
    return plan


def apply_plan(plan: Plan, staging: Path, cache: Path) -> list[str]:
    """Copy the plan's new files into the cache. Raises PromotionRefused BEFORE writing anything if the plan
    has a conflict; never overwrites (a destination that appeared since planning aborts too); never deletes.
    Each file is copied to a temporary name, verified by digest, then renamed into place."""
    staging, cache = Path(staging), Path(cache)
    if plan.conflicts:
        raise PromotionRefused("; ".join(f"{rel}: {why}" for rel, why in plan.conflicts))
    for rel in plan.to_copy:
        if (cache / rel).exists():
            raise PromotionRefused(f"{rel}: appeared in the cache after planning; refusing to overwrite it")
    done = []
    for rel in plan.to_copy:
        src, dest = staging / rel, cache / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".promoting")
        shutil.copyfile(src, tmp)
        if file_digest(tmp) != file_digest(src):
            tmp.unlink(missing_ok=True)
            raise PromotionRefused(f"{rel}: the copy does not match the staged file; nothing was put in place")
        if dest.exists():                       # last-moment race guard: os.replace would overwrite silently
            tmp.unlink(missing_ok=True)
            raise PromotionRefused(f"{rel}: appeared in the cache during promotion; refusing to overwrite it")
        os.replace(tmp, dest)
        done.append(rel)
    return done


def scan_for_secret(root: Path, secret: str) -> list[str]:
    """Relative paths under `root` (any file, including FastF1's sqlite HTTP cache) whose bytes contain `secret`.
    Used to prove a staged fetch never captured the sign-in token. Reads only."""
    if not secret:
        return []
    needle = secret.encode("utf-8")
    hits = []
    for p in Path(root).rglob("*"):
        if p.is_file():
            try:
                if needle in p.read_bytes():
                    hits.append(p.relative_to(root).as_posix())
            except OSError:
                hits.append(p.relative_to(root).as_posix() + " (unreadable)")
    return sorted(hits)


def inventory(root: Path) -> dict:
    """File count and bytes for the session-data files under `root`, plus the raw-telemetry share."""
    files = [Path(root) / rel for rel in staged_files(root)]
    tele = [p for p in files if p.name in TELEMETRY_FILES]
    return {"files": len(files), "bytes": sum(p.stat().st_size for p in files),
            "telemetry_files": len(tele), "telemetry_bytes": sum(p.stat().st_size for p in tele)}
