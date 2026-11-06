"""The persisted minisector profile file: one JSON document per session with raw telemetry, beside (not inside) the session
result. Pure standard library - no FastF1, no pandas, no numpy - so the API and the tests read it cheaply.

WHY A SIDECAR. The session result JSON is read whole by the API on every request and indexed by directory scan; 25 durations
for every lap would bloat it and a `*.json` neighbour would collide with the store's index. This file has its own
`schema_version` and `minisector_method_version`, independent of the results schema.

WHY IT IS TRACKED IN GIT. Raw telemetry (about 90 MB a session) is discarded by hand after a verified derivation, so this
file is then the only surviving evidence; a file that cannot be regenerated is not evidence, so the derivation is
byte-identical when repeated (no timestamps, no random draws that are not seeded) and a test asserts it.

SHAPE (all arrays are plain lists; durations in seconds to 1e-7, full-throttle time to 1e-4):

  schema_version, minisector_method_version
  session            year, round_number, session_type, event_name, session_date
  provenance         fastf1_version, source_files [{path, sha256}] (the cache files the profiles were derived from),
                     telemetry_rows {car_rows, position_rows}, laps_timed, laps_without_telemetry
  geometry           segments (25), reference {driver, lap, lap_time_s}, outline_length_m,
                     segment_paths [{index, length_m, path [[x, y]...]}]            (X/Y in FastF1's 1/10 m units)
  laps               [{driver, lap, lap_time_s, policies, stint, compound, tyre_life, track_status,
                       durations_s [25], full_throttle_s [25]}]                   (every usable lap, lap 1 excluded)
  calibration        see analysis/minisectors.py: per kind (pair, triple) the window-threshold table, the fitted extension,
                     the common-mode factor, the bootstrap interval, the null draws behind it and the validation
  throttle           threshold, sensitivity to the threshold, lap-to-lap p95
  verification       reconcile_max_abs_s_before_rounding (unrounded computation), reconcile_max_abs_s_persisted_bytes (recomputable from the
                     durations_s in this file; the gate), laps_derived, laps_candidates, excluded {reason: n}
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Optional

from saif1.config import PROJECT_ROOT, slugify

SCHEMA_VERSION = "1.5"
DEFAULT_PROFILES_DIR = PROJECT_ROOT / "data" / "profiles"
SEGMENTS = 25
DURATION_DECIMALS = 7
THROTTLE_DECIMALS = 4
STORED_RECONCILE_TOLERANCE_S = 2e-6        # 25 durations each rounded to 1e-7 can drift by up to 1.25e-6 from the lap time
_FILENAME = re.compile(r"^(?P<year>\d{4})_(?P<round>\d{2})_.+_(?P<type>[A-Za-z0-9]+)\.minisectors\.json$")
REQUIRED_KEYS = ("schema_version", "minisector_method_version", "session", "provenance", "geometry", "laps", "calibration", "throttle", "verification")


class MinisectorFileError(ValueError):
    """The profile file is malformed or internally inconsistent."""


def profile_filename(session: dict) -> str:
    return f"{session['year']}_{session['round_number']:02d}_{slugify(session['event_name'])}_{session['session_type']}.minisectors.json"


def dumps(doc: dict) -> str:
    """The canonical text: compact, key order as built, ASCII, NaN refused. Byte-stable for the same document."""
    return json.dumps(doc, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n"


def validate_document(doc: dict) -> None:
    """Raise MinisectorFileError unless the document has the full shape and every lap reconciles to its lap time."""
    missing = [k for k in REQUIRED_KEYS if k not in doc]
    if missing:
        raise MinisectorFileError(f"missing key(s) {missing}")
    if doc["schema_version"] != SCHEMA_VERSION:
        raise MinisectorFileError(f"schema_version {doc['schema_version']!r} is not {SCHEMA_VERSION!r}")
    if doc["geometry"].get("segments") != SEGMENTS or len(doc["geometry"].get("segment_paths", [])) != SEGMENTS:
        raise MinisectorFileError(f"geometry must hold exactly {SEGMENTS} segments")
    ver = doc["verification"]
    for k in ("reconcile_max_abs_s_before_rounding", "reconcile_max_abs_s_persisted_bytes"):
        if not isinstance(ver.get(k), (int, float)) or not math.isfinite(ver[k]):
            raise MinisectorFileError(f"verification.{k} is missing")
    recomputed = max((abs(sum(lap["durations_s"]) - lap["lap_time_s"]) for lap in doc["laps"]), default=0.0)
    if abs(ver["reconcile_max_abs_s_persisted_bytes"] - recomputed) > 1e-12:
        raise MinisectorFileError(f"verification.reconcile_max_abs_s_persisted_bytes {ver['reconcile_max_abs_s_persisted_bytes']} is not what the file's own durations give ({recomputed})")
    seen = set()
    for lap in doc["laps"]:
        key = (lap["driver"], lap["lap"])
        if key in seen:
            raise MinisectorFileError(f"duplicate lap {key}")
        seen.add(key)
        for name in ("durations_s", "full_throttle_s"):
            arr = lap[name]
            if len(arr) != SEGMENTS or not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in arr):
                raise MinisectorFileError(f"{key}: {name} must be {SEGMENTS} finite non-negative numbers")
        if abs(sum(lap["durations_s"]) - lap["lap_time_s"]) > STORED_RECONCILE_TOLERANCE_S:
            raise MinisectorFileError(f"{key}: the stored durations sum to {sum(lap['durations_s'])}, not the lap time {lap['lap_time_s']}")
        if any(f > d for f, d in zip(lap["full_throttle_s"], lap["durations_s"])):
            raise MinisectorFileError(f"{key}: more full-throttle time than segment time")


def save_document(doc: dict, profiles_dir: Path = DEFAULT_PROFILES_DIR, *, replace: bool = False) -> tuple[Path, str]:
    """Write the document atomically (temp file, then os.replace). Returns (path, "written" | "unchanged"). NEVER silently
    replaces a file whose bytes differ: that raises FileExistsError unless `replace` is True (a derivation change)."""
    validate_document(doc)
    profiles_dir = Path(profiles_dir)
    profiles_dir.mkdir(parents=True, exist_ok=True)
    path = profiles_dir / profile_filename(doc["session"])
    text = dumps(doc)
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return path, "unchanged"
        if not replace:
            raise FileExistsError(f"{path} already holds a different derivation; pass replace=True (--replace) to overwrite it")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return path, "written"


def load_document(path: Path) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_document(doc)
    return doc


def index_profiles(profiles_dir: Path = DEFAULT_PROFILES_DIR) -> dict[tuple[int, int, str], Path]:
    """(year, round, session type) -> path for every profile file in the directory."""
    out: dict[tuple[int, int, str], Path] = {}
    if Path(profiles_dir).is_dir():
        for p in sorted(Path(profiles_dir).glob("*.minisectors.json")):
            m = _FILENAME.match(p.name)
            if m:
                out[(int(m["year"]), int(m["round"]), m["type"])] = p
    return out


def find_document(year: int, round_number: int, session_type: str, profiles_dir: Path = DEFAULT_PROFILES_DIR) -> Optional[dict]:
    path = index_profiles(profiles_dir).get((year, round_number, session_type))
    if path is None:
        return None
    return load_document(path)
