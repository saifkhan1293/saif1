"""Corner markers: placing the third-party numbered corners on a persisted outline (src/saif1/corners.py).

The correctness gate is ORDERING (projected lap_fraction strictly increasing in corner number), not residual. The arclength of the rebuilt outline cannot detect a
duplicated joint (a repeated point adds a zero-length edge), so the point COUNT is asserted too.
"""

from __future__ import annotations

import glob
import json
import math
import shutil
from pathlib import Path

import pytest

from saif1 import corners as cn
from saif1 import minisector_store as store

ROOT = Path(__file__).resolve().parents[1]
PROFILES = sorted(glob.glob(str(ROOT / "data" / "profiles" / "*.minisectors.json")))
CORNER_FILES = sorted(glob.glob(str(ROOT / "data" / "corners" / "*.corners.json")))


def ring_geometry(n_seg=25, radius_dm=3000.0, per_seg=6):
    """A closed ring (1/10 m units) cut into n_seg segments that SHARE their joints, like a real profile's segment_paths. Returns (segment_paths, outline_length_m)."""
    total = n_seg * per_seg
    pts = [(radius_dm * math.cos(2 * math.pi * i / total), radius_dm * math.sin(2 * math.pi * i / total)) for i in range(total + 1)]
    paths, length = [], 0.0
    for s in range(n_seg):
        seg = pts[s * per_seg: (s + 1) * per_seg + 1]
        seg_len = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(seg, seg[1:])) / 10.0
        paths.append({"index": s, "length_m": round(seg_len, 1), "path": [[round(x, 1), round(y, 1)] for x, y in seg]})
        length += seg_len
    return paths, round(length, 1), pts


def profile(paths, length, **session):
    return {"session": {"year": 2031, "round_number": 4, "session_type": "R", "event_name": "Test Grand Prix", "session_date": "2031-05-01", **session},
            "geometry": {"segments": 25, "outline_length_m": length, "segment_paths": paths}}


def rows_on(pts, picks, offset_dm=0.0):
    """Source rows at ring point indices `picks`, pushed outward by offset_dm (a known perpendicular residual)."""
    out = []
    for n, i in enumerate(picks, start=1):
        x, y = pts[i]
        r = math.hypot(x, y)
        out.append({"number": n, "letter": None, "x": x + offset_dm * x / r, "y": y + offset_dm * y / r, "angle": 0.0})
    return out


def test_rebuilding_the_outline_keeps_each_shared_joint_once_and_reproduces_the_arclength():
    paths, length, pts = ring_geometry()
    o = cn.rebuild_outline(paths)
    assert len(o["points"]) == sum(len(p["path"]) for p in paths) - 24 == 25 * 6 + 1                     # a duplicated joint would leave 174 points
    assert abs(o["length_m"] - length) <= cn.LENGTH_TOLERANCE_M
    assert len(o["joints"]) == 26 and o["joints"][0] == 0 and o["joints"][-1] == len(o["points"]) - 1


def test_segments_that_do_not_share_a_joint_are_refused():
    paths, _, _ = ring_geometry()
    paths[3]["path"][0][0] += 50.0
    with pytest.raises(cn.CornerError, match="does not start where"):
        cn.rebuild_outline(paths)


def test_a_point_off_the_outline_projects_to_its_foot_with_the_residual_in_metres():
    paths, length, pts = ring_geometry()
    o = cn.rebuild_outline(paths)
    pr = cn.project_point((pts[10][0] * (1 + 30.0 / 3000.0), pts[10][1] * (1 + 30.0 / 3000.0)), o)              # 30 dm = 3 m outward from a vertex
    assert abs(pr["residual_m"] - 3.0) < 0.01 and abs(pr["s_m"] - o["s_m"][10]) < 0.01          # the stored path points are rounded to 0.1 dm


def test_corners_are_placed_in_order_with_lap_fraction_segment_and_residual():
    paths, length, pts = ring_geometry()
    corners, ver = cn.place_corners(rows_on(pts, [3, 40, 75, 120], offset_dm=20.0), paths)
    assert [c["number"] for c in corners] == [1, 2, 3, 4]
    assert [c["segment_index"] for c in corners] == [0, 6, 12, 20]                                              # 6 points per segment
    assert all(abs(c["projection_residual_m"] - 2.0) < 0.01 for c in corners)
    assert abs(corners[1]["lap_fraction"] - 40 / 150) < 1e-4 and ver["ordering_strictly_increasing"] and ver["residual_max_m"] < 2.01


def test_a_corner_on_a_joint_belongs_to_the_later_segment_and_a_late_corner_to_the_last_segment():
    paths, _, pts = ring_geometry()
    corners, _ = cn.place_corners(rows_on(pts, [6, 149]), paths)
    c0 = corners[0]                                                       # the joint itself, to within the 0.1 dm rounding of the stored points
    assert (c0["segment_index"], c0["fraction_along_segment"]) in ((1, 0.0),) or (c0["segment_index"] == 0 and c0["fraction_along_segment"] > 0.999) or (c0["segment_index"] == 1 and c0["fraction_along_segment"] < 0.001)
    assert corners[1]["segment_index"] == 24 and abs(corners[1]["fraction_along_segment"] - 5 / 6) < 0.001
    # on a CLOSED outline the finish line is both s=0 and s=L; a point exactly there projects to s=0 (ties go to the smaller arclength)
    assert cn.place_corners(rows_on(pts, [150]), paths)[0][0]["lap_fraction"] == 0.0


def test_scrambled_numbering_is_refused_because_ordering_is_the_gate():
    paths, _, pts = ring_geometry()
    rows = rows_on(pts, [3, 40, 75, 120])
    rows[0]["number"], rows[1]["number"] = rows[1]["number"], rows[0]["number"]
    with pytest.raises(cn.CornerError, match="not in track order"):
        cn.place_corners(rows, paths)
    rows = rows_on(pts, [3, 40, 75, 120])
    rows[2]["number"] = 2
    with pytest.raises(cn.CornerError, match="not unique"):
        cn.place_corners(rows, paths)


def test_a_frame_mismatch_is_refused_by_the_residual_bound():
    paths, _, pts = ring_geometry()
    with pytest.raises(cn.CornerError, match="bound"):
        cn.place_corners(rows_on(pts, [3, 40, 75], offset_dm=10 * (cn.RESIDUAL_BOUND_M + 5)), paths)


def test_the_ordering_gate_is_judged_on_the_persisted_rounded_values():
    paths, _, pts = ring_geometry()
    rows = rows_on(pts, [40, 40], offset_dm=0.0)                                                                # two corners on the same point: equal, not increasing
    with pytest.raises(cn.CornerError, match="not in track order"):
        cn.place_corners(rows, paths)


def test_a_letter_is_nullable_and_round_trips_and_a_name_is_refused(tmp_path):
    paths, length, pts = ring_geometry()
    rows = rows_on(pts, [3, 40, 75])
    rows[1]["letter"] = "A"
    art = cn.build_artifact(profile(paths, length), circuit_key=7, circuit_short_name="Ring", source_rows=rows, rotation=0.0, fastf1_version="x")
    path, outcome = cn.save_artifact(art, tmp_path)
    assert outcome == "written" and [c["letter"] for c in cn.load_artifact(path)["corners"]] == [None, "A", None]
    assert cn.save_artifact(art, tmp_path)[1] == "unchanged"
    other = json.loads(json.dumps(art))
    other["corners"][0]["projection_residual_m"] = 0.001
    with pytest.raises(FileExistsError):
        cn.save_artifact(other, tmp_path)
    named = json.loads(json.dumps(art))
    named["corners"][0]["name"] = "The Hairpin"
    with pytest.raises(cn.CornerError, match="names"):
        cn.validate_artifact(named)


def test_the_artifact_rederives_from_itself_and_the_profile_with_no_cache():
    paths, length, pts = ring_geometry()
    prof = profile(paths, length)
    art = cn.build_artifact(prof, circuit_key=7, circuit_short_name="Ring", source_rows=rows_on(pts, [3, 40, 75, 120], 20.0), rotation=12.5, fastf1_version="x")
    assert cn.rederive(art, prof) == art and art["source"]["has_names"] is False and "not highly accurate" in art["source"]["disclosure"]


def test_the_block_is_served_only_while_the_outline_it_was_projected_on_is_unchanged(tmp_path):
    paths, length, pts = ring_geometry()
    prof = profile(paths, length)
    assert cn.corners_block(prof, tmp_path) == {"available": False, "reason": "corners_not_derived"}
    assert cn.corners_block(None, tmp_path) == {"available": False, "reason": "no_profile"}
    art = cn.build_artifact(prof, circuit_key=7, circuit_short_name="Ring", source_rows=rows_on(pts, [3, 40, 75], 20.0), rotation=0.0, fastf1_version="x")
    path, _ = cn.save_artifact(art, tmp_path)
    block = cn.corners_block(prof, tmp_path)
    assert block["available"] and len(block["items"]) == 3 and block["has_names"] is False and "third-party" in block["disclosure"] and "not a name for the minisector" in block["position_note"]
    note = block["position_note"]                                          # reader-facing prose: no payload vocabulary, no instruction to an implementer
    assert not any(w in note for w in ("segment_index", "lap_fraction", "fraction_along", "projection_residual", "(x", "draw ", "hit-test"))
    assert all(set(c) == {"number", "letter", "segment_index", "fraction_along_segment", "lap_fraction", "projection_residual_m", "x", "y"} for c in block["items"])
    moved = json.loads(json.dumps(prof))
    moved["geometry"]["segment_paths"][0]["path"][1][0] += 1.0
    assert cn.corners_block(moved, tmp_path)["reason"] == "outline_changed_since_corners_were_derived"
    path.write_text("{not json", encoding="utf-8")
    assert cn.corners_block(prof, tmp_path)["reason"] == "corners_unreadable"


def test_the_module_imports_neither_fastf1_nor_pandas_nor_numpy():
    import ast
    tree = ast.parse((ROOT / "src" / "saif1" / "corners.py").read_text(encoding="utf-8"))
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not names & {"fastf1", "pandas", "numpy", "requests"}, names


# ---- the four held circuits ----

def _pairs():
    if not CORNER_FILES or not PROFILES:
        pytest.skip("no persisted corner artifacts")
    by_name = {Path(p).name.replace(".minisectors.json", ""): p for p in PROFILES}
    out = []
    for c in CORNER_FILES:
        stem = Path(c).name.replace(".corners.json", "")
        out.append((stem, json.loads(Path(c).read_text(encoding="utf-8")), store.load_document(Path(by_name[stem]))))
    return out


MEASURED = {"2024_05_chinese-grand-prix_R": (16, 5.165, 8.246), "2025_08_monaco-grand-prix_R": (19, 0.198, 4.592),
            "2026_18_united-states-grand-prix_R": (20, 0.146, 1.143), "2026_19_mexico-city-grand-prix_R": (17, 0.060, 0.178)}


def test_all_four_held_circuits_have_an_artifact():
    assert {s for s, _, _ in _pairs()} == set(MEASURED)


def test_projected_corners_are_strictly_in_track_order_on_every_held_circuit():
    for stem, art, _ in _pairs():
        fr = [c["lap_fraction"] for c in art["corners"]]
        assert [c["number"] for c in art["corners"]] == list(range(1, len(fr) + 1)), stem
        assert all(a < b for a, b in zip(fr, fr[1:])), stem


def test_the_rebuilt_outline_matches_the_stored_length_and_has_no_duplicated_joint_on_every_held_circuit():
    for stem, _, prof in _pairs():
        paths = prof["geometry"]["segment_paths"]
        o = cn.rebuild_outline(paths)
        assert abs(o["length_m"] - prof["geometry"]["outline_length_m"]) <= cn.LENGTH_TOLERANCE_M, stem
        assert len(o["points"]) == sum(len(p["path"]) for p in paths) - 24, stem


def test_measured_residuals_per_circuit_and_the_bound():
    for stem, art, _ in _pairs():
        n, med, mx = MEASURED[stem]
        v = art["verification"]
        assert v["corners"] == n == len(art["corners"]) and abs(v["residual_median_m"] - med) < 0.002 and abs(v["residual_max_m"] - mx) < 0.002, stem
        assert v["residual_max_m"] < cn.RESIDUAL_BOUND_M, stem


def test_every_artifact_rederives_byte_identically_from_itself_and_its_profile_with_no_cache():
    for stem, art, prof in _pairs():
        assert cn.dumps(cn.rederive(art, prof)) == (ROOT / "data" / "corners" / f"{stem}.corners.json").read_text(encoding="utf-8").replace("\r\n", "\n"), stem
        assert art["profile"]["geometry_sha256"] == cn.geometry_digest(prof["geometry"]["segment_paths"]), stem


def test_no_corner_has_a_name_and_the_disclosure_calls_the_numbering_third_party_and_hand_made():
    for stem, art, _ in _pairs():
        assert all("name" not in c for c in art["corners"]) and all("name" not in r for r in art["source_corners"]), stem
        d = art["source"]["disclosure"]
        assert "third-party" in d and "hand-numbered" in d and "not official FIA data" in d and "no corner names" in d, stem


def test_the_profile_files_were_not_touched_by_this_feature():
    for _, _, prof in _pairs():
        assert prof["schema_version"] == store.SCHEMA_VERSION == "1.5" and prof["minisector_method_version"] == "1.4.0"


def test_every_value_copied_from_the_code_into_an_artifact_still_equals_the_code():
    """Each of these is written into the artifact at derive time and the API serves the STORED copy, so editing the code alone changes nothing a reader sees.
    The byte-identical re-derivation above already fails on any of them; this names the field and the remedy."""
    for stem, art, _ in _pairs():
        stored = {"schema_version": art["schema_version"], "corners_method_version": art["corners_method_version"], "source.name": art["source"]["name"],
                  "source.disclosure": art["source"]["disclosure"], "verification.residual_bound_m": art["verification"]["residual_bound_m"]}
        code = {"schema_version": cn.SCHEMA_VERSION, "corners_method_version": cn.CORNERS_METHOD_VERSION, "source.name": cn.SOURCE_NAME,
                "source.disclosure": cn.DISCLOSURE, "verification.residual_bound_m": cn.RESIDUAL_BOUND_M}
        drifted = sorted(k for k in code if stored[k] != code[k])
        assert not drifted, f"{stem}: {drifted} differ from saif1.corners; re-derive with scripts/derive_corners.py --replace"


# ---- the offline derivation ----

def _cache():
    from saif1.config import resolve_cache_dir          # resolved at call time: another test reloads saif1.config, which would leave DEFAULT_CACHE_DIR stale
    c = Path(resolve_cache_dir())
    if not (c / "fastf1_http_cache.sqlite").exists():
        pytest.skip("the FastF1 cache is not present here")
    return c


def test_the_source_rows_come_from_the_cache_with_the_network_off_and_match_the_artifacts():
    """Runs the real capture in FastF1's offline mode: a cached response is read with no request; the digest must equal the one the artifact recorded."""
    import hashlib
    from saif1.data import corner_capture as cap
    cache = _cache()
    for stem, art, prof in _pairs():
        circuit = cap.circuit_from_session_info(cache, prof["session"]["year"], prof["session"]["session_date"], prof["session"]["event_name"])
        assert circuit["key"] == art["circuit"]["key"], stem
        src = cap.fetch_corner_rows(cache, prof["session"]["year"], circuit["key"], offline=True)
        rows = [{"number": r["number"], "letter": r["letter"], "x": r["x"], "y": r["y"], "angle": r["angle"]} for r in sorted(src["rows"], key=lambda r: r["number"])]
        assert hashlib.sha256(json.dumps(rows, separators=(",", ":"), sort_keys=True).encode("ascii")).hexdigest() == art["source"]["rows_sha256"], stem


def test_an_uncached_circuit_fails_offline_instead_of_reaching_the_network():
    from saif1.data import corner_capture as cap
    cache = _cache()
    with pytest.raises(cap.CornerSourceError, match="not in the cache; run once with --online") as e:
        cap.fetch_corner_rows(cache, 2031, 987654, offline=True)
    assert "decode" not in str(e.value) and "NoneType" not in str(e.value)       # FastF1's internal AttributeError is explained, not shown


def test_the_derive_script_runs_offline_and_writes_nothing_when_the_order_is_wrong(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("derive_corners", ROOT / "scripts" / "derive_corners.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cache = _cache()
    out = tmp_path / "corners"
    assert mod.main(["--year", "2026", "--round", "19", "--session", "R", "--cache-dir", str(cache), "--corners-dir", str(out)]) == 0
    written = sorted(out.glob("*.corners.json"))
    assert len(written) == 1 and json.loads(written[0].read_text(encoding="utf-8")) == json.loads((ROOT / "data" / "corners" / written[0].name).read_text(encoding="utf-8"))
    from saif1.data import corner_capture as cap
    real = cap.fetch_corner_rows

    def scrambled(*a, **k):
        r = real(*a, **k)
        r["rows"][0]["number"], r["rows"][1]["number"] = r["rows"][1]["number"], r["rows"][0]["number"]
        return r

    monkeypatch.setattr(cap, "fetch_corner_rows", scrambled)
    empty = tmp_path / "none"
    assert mod.main(["--year", "2026", "--round", "19", "--session", "R", "--cache-dir", str(cache), "--corners-dir", str(empty)]) == 1
    assert not empty.exists() or not list(empty.glob("*"))


# ---- the API join ----

def test_the_api_joins_the_artifact_and_leaves_the_rest_of_the_payload_alone(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from saif1.api.app import create_app
    from saif1.config import DEFAULT_RESULTS_DIR
    from tests.test_track_map import make_doc, race
    real = Path(DEFAULT_RESULTS_DIR) / "2026_18_united-states-grand-prix_R.json"
    other = Path(DEFAULT_RESULTS_DIR) / "2026_17_singapore-grand-prix_R.json"
    if not real.exists() or not other.exists():
        pytest.skip("the persisted results used as a stand-in session are not present")
    results, profiles = tmp_path / "data" / "results", tmp_path / "data" / "profiles"
    results.mkdir(parents=True)
    shutil.copy(real, results / real.name)
    shutil.copy(other, results / other.name)
    paths, length, pts = ring_geometry()
    doc = make_doc(race(["AAA", "BBB"], 30))
    doc["session"].update(year=2026, round_number=18, session_type="R", event_name="United States Grand Prix")
    doc["geometry"].update(segment_paths=paths, outline_length_m=length)
    store.save_document(doc, profiles)
    url = "/sessions/2026/18/R/track-map"
    with TestClient(create_app(results, profiles_dir=profiles)) as c:
        without = c.get(url, params={"driver_a": "AAA", "driver_b": "BBB"}).json()
        assert without["corners"] == {"available": False, "reason": "corners_not_derived"}
        art = cn.build_artifact(doc, circuit_key=9, circuit_short_name="Ring", source_rows=rows_on(pts, [3, 40, 75], 20.0), rotation=0.0, fastf1_version="x")
        cn.save_artifact(art, tmp_path / "data" / "corners")
        withc = c.get(url, params={"driver_a": "AAA", "driver_b": "BBB"}).json()
        assert withc["corners"]["available"] and [i["number"] for i in withc["corners"]["items"]] == [1, 2, 3]
        assert {k: v for k, v in withc.items() if k != "corners"} == {k: v for k, v in without.items() if k != "corners"}


def test_every_wrong_circuit_pairing_of_the_four_held_circuits_is_refused():
    """The ordering gate has teeth: each circuit's corners on each OTHER circuit's outline (12 pairings) is refused, not placed."""
    data = _pairs()
    for stem_a, art, _ in data:
        for stem_b, _, prof in data:
            if stem_a != stem_b:
                with pytest.raises(cn.CornerError):
                    cn.place_corners(art["source_corners"], prof["geometry"]["segment_paths"])


def _dist_to_polyline_m(x, y, outline):
    best = float("inf")
    pts = outline["points"]
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
        best = min(best, math.hypot(x - (ax + t * dx), y - (ay + t * dy)) / 10.0)
    return best


def test_the_emitted_foot_lies_on_the_outline_and_is_the_residual_away_from_the_source_point_synthetic():
    paths, length, pts = ring_geometry()
    rows = rows_on(pts, [3, 40, 75, 120], offset_dm=20.0)
    corners, _ = cn.place_corners(rows, paths)
    o = cn.rebuild_outline(paths)
    for c, r in zip(corners, rows):
        assert _dist_to_polyline_m(c["x"], c["y"], o) < 0.001                                                    # the FOOT is on the polyline (not the residual)
        assert abs(math.hypot(r["x"] - c["x"], r["y"] - c["y"]) / 10.0 - c["projection_residual_m"]) < 0.001      # and the residual is the source-to-foot distance


def test_the_emitted_foot_lies_on_the_outline_within_a_millimetre_on_every_held_circuit():
    for stem, art, prof in _pairs():
        o = cn.rebuild_outline(prof["geometry"]["segment_paths"])
        src = {r["number"]: r for r in art["source_corners"]}
        for c in art["corners"]:
            assert _dist_to_polyline_m(c["x"], c["y"], o) < 0.001, (stem, c["number"])
            r = src[c["number"]]
            assert abs(math.hypot(r["x"] - c["x"], r["y"] - c["y"]) / 10.0 - c["projection_residual_m"]) < 0.001, (stem, c["number"])


def test_a_persisted_corner_without_a_foot_is_refused():
    paths, length, pts = ring_geometry()
    art = cn.build_artifact(profile(paths, length), circuit_key=7, circuit_short_name="Ring", source_rows=rows_on(pts, [3, 40]), rotation=0.0, fastf1_version="x")
    assert art["schema_version"] == "1.1"
    del art["corners"][0]["x"]
    with pytest.raises(cn.CornerError, match="x/y"):
        cn.validate_artifact(art)


def test_no_reader_facing_string_carries_a_snake_case_token(tmp_path):
    """Every PYTHON-composed prose string in the corners module (the disclosure and the position note, as shipped and as stored in each artifact) carries no
    snake_case identifier, because a JSON key in prose is a leak into text a person could read. This guards what Python composes, whether or not a client
    currently shows it (the frontend now shows a short attribution it composes itself, from the served `source`). Text a client composes is outside this test
    (it is TypeScript) and is guarded by the client's own tests."""
    import re
    snake = re.compile(r"\b[a-z]+(?:_[a-z0-9]+)+\b")
    assert snake.search("projection_residual_m says") and not snake.search("the distance from the original point")   # the detector is not vacuous
    strings = {"DISCLOSURE": cn.DISCLOSURE}
    for p in sorted((ROOT / "data" / "corners").glob("*.corners.json")):
        strings[p.name] = json.loads(p.read_text(encoding="utf-8"))["source"]["disclosure"]
    src = (ROOT / "src" / "saif1" / "corners.py").read_text(encoding="utf-8")
    import ast
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "DISCLOSURE" for t in node.targets):
            continue
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value in ("position_note", "disclosure") and isinstance(v, (ast.Constant, ast.Tuple, ast.JoinedStr, ast.BinOp)):
                    strings[f"dict:{k.value}@{node.lineno}"] = "".join(c.value for c in ast.walk(v) if isinstance(c, ast.Constant) and isinstance(c.value, str))
    assert len(strings) >= 6
    offenders = {k: snake.findall(v) for k, v in strings.items() if snake.search(v)}
    assert not offenders, offenders
