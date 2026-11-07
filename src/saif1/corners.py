"""Corner markers for the track map: WHERE the circuit's numbered corners sit on a persisted minisector outline.

Pure Python, standard library only (the same discipline as track_map.py and comparison.py): nothing here imports FastF1, pandas or numpy. The only
FastF1-touching step is data/corner_capture.py, which reads the third-party corner list and hands plain rows to build_artifact().

WHAT THIS IS. A corner is a POSITION on the outline, never a name for a segment. Each corner is projected (point-to-polyline, nearest foot) onto the outline rebuilt
from a profile's geometry.segment_paths, and carries: number, letter (nullable), lap_fraction (where to draw the marker), segment_index and fraction_along_segment
(for grouping and hit-testing only; a corner within a few percent of a segment edge is attributed to a segment by a coin flip, so a client must not use it as a label)
x and y (the projection foot, in the frame of geometry.segment_paths, 1/10 m, so a client draws the marker with the same transform it applies to the paths and does no geometry of its own) and projection_residual_m (the metres from the third-party point to the nearest point on our outline: a disclosure field; it discriminates ~30x between circuits).

WHAT THIS IS NOT. There are no corner names (the source has no name field; any name would be typed by us, an invented fact in the data layer). The numbering is
third-party and hand-made (FastF1's own docstring: "manually created and is not highly accurate but sufficient for visualization"; sourced from MultiViewer), not
official FIA data, and DISCLOSURE says so in those words. Distance along the lap is NEVER used to join: our outline is a chord polyline through position samples of
one reference lap, so its arclength is 1.3-2.1% short of the true track length and the shortfall is worst at corners.

THE GATE IS ORDERING. On every circuit the projected lap_fraction must be strictly increasing in corner number; a wrong circuit key, a frame mismatch or a bad
projection scrambles that at once. A residual above RESIDUAL_BOUND_M (about two track widths) also refuses: that is a frame mismatch, not a rough coordinate.
Ordering and the bound are checked on the PERSISTED (rounded) values. Nothing here touches a profile file, the calibration or a threshold.

ARTIFACT. data/corners/<year>_<round>_<slug>_<type>.corners.json, one per profile (segment indices are per session: the outline comes from that session's
fastest representative lap). It is derived offline from the profile's geometry and the cached third-party response, and carries the raw corner rows it was derived
from, so it re-derives from itself plus the profile with no cache and no network. It records a digest of the geometry it was projected on; the API serves it
only while the profile's geometry still has that digest.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import statistics
from pathlib import Path
from typing import Optional

from saif1.minisector_store import DEFAULT_PROFILES_DIR, profile_filename

SCHEMA_VERSION = "1.1"
CORNERS_METHOD_VERSION = "1.0.0"
DEFAULT_CORNERS_DIR = DEFAULT_PROFILES_DIR.parent / "corners"
RESIDUAL_BOUND_M = 25.0                      # about two track widths: above this the frame is wrong, not the coordinate rough
DECIMETRES_PER_METRE = 10.0                  # FastF1 X/Y are 1/10 m
LENGTH_TOLERANCE_M = 0.1                      # stored outline_length_m is rounded to 0.1 m from the unrounded outline; the path coordinates are rounded to 0.1 dm (measured gap 0.02-0.06 m)
BOUNDARY_MARGIN = 0.05                       # fraction of a segment; corners this close to an edge are a coin flip for hit-testing
SOURCE_NAME = "MultiViewer (api.multiviewer.app), read through FastF1's mvapi"
DISCLOSURE = ("Corner numbers come from MultiViewer's hand-made circuit data as read by FastF1, whose own documentation says it was \"manually created and is not "
              "highly accurate but sufficient for visualization\". They are third-party and hand-numbered, not official FIA data, and not derived by us. Each marker is "
              "placed by projecting that point onto this circuit's measured outline; projection_residual_m says how far the point sat from it. There are no corner names.")
REQUIRED_KEYS = ("schema_version", "corners_method_version", "circuit", "year", "profile", "source", "source_corners", "corners", "verification")
_FILENAME = re.compile(r"^(?P<year>\d{4})_(?P<round>\d{2})_(?P<slug>.+)_(?P<type>[A-Z0-9]+)\.corners\.json$")


class CornerError(ValueError):
    """The corner list cannot be placed on this outline (a refusal, never a silent best effort)."""


def geometry_digest(segment_paths: list[dict]) -> str:
    """sha256 of the canonical JSON of the profile's segment paths: what the corners were projected on."""
    text = json.dumps(segment_paths, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def rebuild_outline(segment_paths: list[dict]) -> dict:
    """The outline from a profile's geometry.segment_paths, in decimetres as stored.

    Consecutive segment paths SHARE a joint (each repeats the previous one's last point); it is kept once. Returns {points, s_m (cumulative metres per point),
    length_m, joints (index into points where each segment starts, plus the final index)}. Raises CornerError if the joints do not coincide."""
    points: list[tuple[float, float]] = []
    joints: list[int] = []
    for i, seg in enumerate(segment_paths):
        path = [(float(x), float(y)) for x, y in seg["path"]]
        if len(path) < 2:
            raise CornerError(f"segment {i} has fewer than 2 points")
        if points:
            if math.hypot(points[-1][0] - path[0][0], points[-1][1] - path[0][1]) > 1e-6:
                raise CornerError(f"segment {i} does not start where segment {i - 1} ended")
            joints.append(len(points) - 1)                    # the shared joint is already the previous segment's last point
            path = path[1:]
        else:
            joints.append(0)
        points.extend(path)
    joints.append(len(points) - 1)
    s = [0.0]
    for a, b in zip(points, points[1:]):
        s.append(s[-1] + math.hypot(b[0] - a[0], b[1] - a[1]) / DECIMETRES_PER_METRE)
    return {"points": points, "s_m": s, "length_m": s[-1], "joints": joints}


def project_point(p: tuple[float, float], outline: dict) -> dict:
    """Nearest point of the polyline to p (decimetres): {s_m, residual_m, x, y} (x, y = the foot, in the same decimetre frame as the path). Ties go to the smaller arclength."""
    pts, s = outline["points"], outline["s_m"]
    best = None
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        dx, dy = pts[i + 1][0] - ax, pts[i + 1][1] - ay
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
        fx, fy = ax + t * dx, ay + t * dy
        d = math.hypot(p[0] - fx, p[1] - fy) / DECIMETRES_PER_METRE
        if best is None or d < best[0] - 1e-12:
            best = (d, s[i] + t * (s[i + 1] - s[i]), fx, fy)
    return {"s_m": best[1], "residual_m": best[0], "x": best[2], "y": best[3]}


def _locate(s_m: float, outline: dict) -> tuple[int, float]:
    """(segment index, fraction along that segment) for an arclength; a point on a joint belongs to the later segment."""
    bounds = [outline["s_m"][j] for j in outline["joints"]]
    for i in range(len(bounds) - 2, -1, -1):
        if s_m >= bounds[i] - 1e-9:
            width = bounds[i + 1] - bounds[i]
            return i, (0.0 if width <= 0 else min(1.0, max(0.0, (s_m - bounds[i]) / width)))
    return 0, 0.0


def place_corners(source_rows: list[dict], segment_paths: list[dict]) -> tuple[list[dict], dict]:
    """Project the source rows onto the outline. Returns (corners, verification). Raises CornerError on a duplicate number, a non-increasing order or a residual
    above the bound - judged on the rounded values that are persisted."""
    outline = rebuild_outline(segment_paths)
    L = outline["length_m"]
    numbers = [r["number"] for r in source_rows]
    if len(set(numbers)) != len(numbers):
        raise CornerError(f"corner numbers are not unique: {sorted(numbers)}")
    corners = []
    for r in sorted(source_rows, key=lambda r: r["number"]):
        pr = project_point((r["x"], r["y"]), outline)
        seg, frac = _locate(pr["s_m"], outline)
        corners.append({"number": r["number"], "letter": r["letter"] or None, "segment_index": seg, "fraction_along_segment": round(frac, 4),
                        "lap_fraction": round(pr["s_m"] / L, 6), "projection_residual_m": round(pr["residual_m"], 3),
                        "x": round(pr["x"], 3), "y": round(pr["y"], 3)})
    fr = [c["lap_fraction"] for c in corners]
    bad = [(corners[i]["number"], corners[i + 1]["number"]) for i in range(len(fr) - 1) if not fr[i] < fr[i + 1]]
    if bad:
        raise CornerError(f"the projected corners are not in track order (corner pairs {bad}); the circuit key or the frame is wrong")
    worst = max((c["projection_residual_m"] for c in corners), default=0.0)
    if worst > RESIDUAL_BOUND_M:
        raise CornerError(f"a corner projects {worst} m from the outline (bound {RESIDUAL_BOUND_M} m); the frame does not match")
    res = [c["projection_residual_m"] for c in corners]
    near = sum(1 for c in corners if min(c["fraction_along_segment"], 1.0 - c["fraction_along_segment"]) < BOUNDARY_MARGIN)
    ver = {"ordering_strictly_increasing": True, "corners": len(corners), "residual_median_m": round(statistics.median(res), 3) if res else None,
           "residual_max_m": worst if res else None, "residual_bound_m": RESIDUAL_BOUND_M, "outline_length_m_rebuilt": round(L, 4), "outline_points_after_joint_dedup": len(outline["points"]),
           "segments_with_a_corner": len({c["segment_index"] for c in corners}), "corners_within_0_05_of_a_segment_edge": near}
    return corners, ver


def build_artifact(profile_doc: dict, *, circuit_key: int, circuit_short_name: str, source_rows: list[dict], rotation: float, fastf1_version: str) -> dict:
    """The corner artifact for one profile. `source_rows` are [{number, letter, x, y, angle}] exactly as the third party gave them (X/Y in 1/10 m)."""
    geom = profile_doc["geometry"]
    corners, ver = place_corners(source_rows, geom["segment_paths"])
    stored = float(geom["outline_length_m"])
    if abs(ver["outline_length_m_rebuilt"] - stored) > LENGTH_TOLERANCE_M:
        raise CornerError(f"the outline rebuilt from the segment paths is {ver['outline_length_m_rebuilt']} m but the profile stores {stored} m (tolerance {LENGTH_TOLERANCE_M} m)")
    ver["outline_length_m_stored"] = stored
    s = profile_doc["session"]
    rows = [{"number": int(r["number"]), "letter": (r["letter"] or None), "x": float(r["x"]), "y": float(r["y"]), "angle": float(r["angle"])} for r in sorted(source_rows, key=lambda r: r["number"])]
    return {"schema_version": SCHEMA_VERSION, "corners_method_version": CORNERS_METHOD_VERSION,
            "circuit": {"key": int(circuit_key), "short_name": circuit_short_name}, "year": int(s["year"]),
            "profile": {"year": s["year"], "round_number": s["round_number"], "session_type": s["session_type"], "event_name": s["event_name"],
                        "geometry_sha256": geometry_digest(geom["segment_paths"])},
            "source": {"name": SOURCE_NAME, "fastf1_version": fastf1_version, "rotation": float(rotation), "units": "X/Y in 1/10 m",
                       "rows_sha256": hashlib.sha256(json.dumps(rows, separators=(",", ":"), sort_keys=True).encode("ascii")).hexdigest(),
                       "has_names": False, "disclosure": DISCLOSURE},
            "source_corners": rows, "corners": corners, "verification": ver}


def rederive(artifact: dict, profile_doc: dict) -> dict:
    """The artifact again from itself (its recorded source rows) and the profile: no cache, no network. A change means a defect or a changed outline."""
    return build_artifact(profile_doc, circuit_key=artifact["circuit"]["key"], circuit_short_name=artifact["circuit"]["short_name"],
                          source_rows=artifact["source_corners"], rotation=artifact["source"]["rotation"], fastf1_version=artifact["source"]["fastf1_version"])


def dumps(doc: dict) -> str:
    return json.dumps(doc, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n"


def corners_filename(session: dict) -> str:
    return profile_filename(session).replace(".minisectors.json", ".corners.json")


def validate_artifact(doc: dict) -> None:
    missing = [k for k in REQUIRED_KEYS if k not in doc]
    if missing:
        raise CornerError(f"missing key(s) {missing}")
    if doc["schema_version"] != SCHEMA_VERSION:
        raise CornerError(f"schema_version {doc['schema_version']!r} is not {SCHEMA_VERSION!r}")
    fr = [c["lap_fraction"] for c in doc["corners"]]
    if any(not a < b for a, b in zip(fr, fr[1:])) or [c["number"] for c in doc["corners"]] != sorted(c["number"] for c in doc["corners"]):
        raise CornerError("the persisted corners are not in strictly increasing track order")
    if any(c["projection_residual_m"] > RESIDUAL_BOUND_M or not 0.0 <= c["lap_fraction"] <= 1.0 or not 0 <= c["segment_index"] < 25 for c in doc["corners"]):
        raise CornerError("a persisted corner is outside the allowed range")
    if any(not all(isinstance(c.get(k), (int, float)) and math.isfinite(c[k]) for k in ("x", "y")) for c in doc["corners"]):
        raise CornerError("a persisted corner has no finite x/y projection foot")
    if doc["source"].get("has_names") is not False or any("name" in c for c in doc["corners"]):
        raise CornerError("corner names are not allowed in the data layer")


def save_artifact(doc: dict, corners_dir: Path = DEFAULT_CORNERS_DIR, *, replace: bool = False) -> tuple[Path, str]:
    """Atomic write. Returns (path, "written" | "unchanged"); different bytes are never replaced without `replace`."""
    validate_artifact(doc)
    corners_dir = Path(corners_dir)
    corners_dir.mkdir(parents=True, exist_ok=True)
    path = corners_dir / corners_filename(doc["profile"])
    text = dumps(doc)
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return path, "unchanged"
        if not replace:
            raise FileExistsError(f"{path} already holds a different derivation; pass replace=True to overwrite it")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return path, "written"


def load_artifact(path: Path) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_artifact(doc)
    return doc


def index_artifacts(corners_dir: Path = DEFAULT_CORNERS_DIR) -> dict[tuple[int, int, str], Path]:
    out: dict[tuple[int, int, str], Path] = {}
    if Path(corners_dir).is_dir():
        for p in sorted(Path(corners_dir).glob("*.corners.json")):
            m = _FILENAME.match(p.name)
            if m:
                out[(int(m["year"]), int(m["round"]), m["type"])] = p
    return out


def corners_block(profile_doc: Optional[dict], corners_dir: Path = DEFAULT_CORNERS_DIR) -> dict:
    """The `corners` block of a track-map response: available with the markers and the disclosure, or unavailable with a reason. Never raises for a missing or
    stale artifact (the map is complete without corners); an unreadable one is reported as such."""
    if profile_doc is None:
        return {"available": False, "reason": "no_profile"}
    s = profile_doc["session"]
    path = index_artifacts(corners_dir).get((s["year"], s["round_number"], s["session_type"]))
    if path is None:
        return {"available": False, "reason": "corners_not_derived"}
    try:
        doc = load_artifact(path)
    except (CornerError, ValueError, OSError, KeyError):
        return {"available": False, "reason": "corners_unreadable"}
    if doc["profile"]["geometry_sha256"] != geometry_digest(profile_doc["geometry"]["segment_paths"]):
        return {"available": False, "reason": "outline_changed_since_corners_were_derived"}
    return {"available": True, "reason": None, "circuit_key": doc["circuit"]["key"], "source": doc["source"]["name"], "disclosure": doc["source"]["disclosure"],
            "has_names": False, "residual_median_m": doc["verification"]["residual_median_m"], "residual_max_m": doc["verification"]["residual_max_m"],
            "position_note": ("A corner is a position: draw the marker at (x, y), the projection foot on the outline in the same frame as segment_paths (so it sits on the drawn line); lap_fraction is for ordering. segment_index is for grouping and hit-testing only; a corner close to a "
                              "segment edge belongs to either neighbour, so it is not a name for a segment."),
            "items": [dict(c) for c in doc["corners"]]}
