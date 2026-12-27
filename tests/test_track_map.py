"""track_map.py and minisector_store.py on hand-built profile documents (no telemetry, no FastF1)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from saif1 import minisector_store as store
from saif1 import track_map as tm
from saif1.analysis import minisectors as ms
from saif1.comparison import ComparisonRefused

REP = ["all_usable_laps", "representative_race_pace", "green_flag_pace"]


def _table(thr, kmax, solver, role):
    return {"solver": solver, "role": role, "feasible": True, "kmax": kmax, "table": {str(k): thr for k in range(10, kmax + 1)},
            "extension": {"form": "sqrt(a/k + c)", "a": 0.0, "c": thr * thr, "fitted_over": [10, kmax], "max_relative_error": 0.0}}


def calibration(thr=0.05, kmax=30, factor=1.0, iid_offset=-0.01):
    """A hand-built calibration: five tables, each naming its solver; the run-bootstrap table is primary. The others are deliberately DIFFERENT."""
    def kind():
        runb = _table(thr, kmax, "run_bootstrap", "primary")
        runb.update(populations=12, min_population_laps=30, draws=100, world="test world")
        aligned = _table(thr + iid_offset / 2, kmax, "run_aligned", "cross_check")
        aligned.update(length_distribution={"runs": 50, "median": 8, "size_weighted_mean": 14.0, "p10": 3, "p90": 25, "scale": 1.0},
                       length_scale_sensitivity={"scales": [0.5, 1.0, 2.0], "at_k": {}})
        block = _table(thr - iid_offset, kmax, "block_bootstrap", "cross_check")
        block.update(block_selection={"L": 8, "L_acf": 6, "L_run": 8, "cap": 15, "cap_binding": False, "tension": None, "rule": "test rule"}, sensitivity={"block_lengths": [1, 4, 8, 12, 16], "at_k": {}})
        window = _table(thr + 2 * iid_offset, kmax, "window_null", "cross_check")
        window.update(null_drivers_by_k={str(k): 12 for k in range(10, kmax + 1)}, null_values_by_k={str(k): 3000 for k in range(10, kmax + 1)}, bootstrap_95_at_kmax=[thr * 0.9, thr * 1.1])
        return {"primary_solver": "run_bootstrap", "common_mode_factor": factor,
                "tables": {"run_bootstrap": runb, "run_aligned": aligned, "block_bootstrap": block, "iid": _table(thr + iid_offset, kmax, "iid", "cross_check"), "window_null": window},
                "serial_correlation": {"median": 0.1, "excess": 0.13, "p10": -0.1, "p90": 0.3, "values": 100},
                "validation": {"solver": "run_bootstrap", "bins": []},
                "cross_check_validation": {n: {"bins": []} for n in ("run_aligned", "block_bootstrap", "iid", "window_null")}}
    return {"segments": 25, "min_common_laps": 10, "policy": "representative_race_pace", "target_false_positive_rate": 0.05, "threshold_method": "run_bootstrap",
            "pair": kind(), "triple": kind()}


def lap(driver, number, durations, compound="MEDIUM", policies=REP):
    d = [round(x, 7) for x in durations]
    return {"driver": driver, "lap": number, "lap_time_s": round(sum(d), 7), "policies": list(policies), "stint": 1, "compound": compound, "tyre_life": float(number),
            "track_status": "1", "durations_s": d, "full_throttle_s": [round(x * 0.4, 4) for x in d]}


def make_doc(laps, thr=0.05, **cal):
    return {"schema_version": store.SCHEMA_VERSION, "minisector_method_version": ms.MINISECTOR_METHOD_VERSION,
            "session": {"year": 2099, "round_number": 7, "session_type": "R", "event_name": "Test Grand Prix", "session_date": "2099-05-01"},
            "provenance": {"fastf1_version": "test", "source_files": []},
            "geometry": {"segments": 25, "reference": {"driver": "AAA", "lap": 2, "lap_time_s": 100.0}, "outline_length_m": 3000.0,
                         "segment_paths": [{"index": i, "length_m": 120.0, "path": [[i * 10.0, 0.0], [i * 10.0 + 10.0, 5.0]]} for i in range(25)]},
            "laps": laps, "calibration": calibration(thr, **cal),
            "throttle": {"threshold_percent": 98.0, "unit": "share of lap time", "policy": "representative_race_pace",
                         "levels": {lvl: {"median_share": 0.4, "driver_median_min": 0.3, "driver_median_max": 0.5, "lap_to_lap_p95": 0.05} for lvl in ("90", "95", "98", "99")}},
            "verification": {"reconcile_max_abs_s_before_rounding": 1e-14, "reconcile_max_abs_s_persisted_bytes": max((abs(sum(l["durations_s"]) - l["lap_time_s"]) for l in laps), default=0.0), "laps_derived": len(laps), "laps_candidates": len(laps), "excluded": {}}}


def base_durations(rng, offset=0.0):
    return list(3.0 + offset + 0.02 * rng.standard_normal(25))


def race(drivers, n_laps, seed=0, offsets=None):
    rng = np.random.default_rng(seed)
    offsets = offsets or {}
    out = []
    for d in drivers:
        for n in range(2, n_laps + 2):
            dur = base_durations(rng)
            for seg, extra in offsets.get(d, {}).items():
                dur[seg] += extra
            out.append(lap(d, n, dur))
    return out


def walk(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk(v)


# ------------------------------------------------------------------------------------------------------------------ pairs
def test_a_planted_difference_is_counted_and_the_common_lap_count_sits_with_every_figure():
    doc = make_doc(race(["AAA", "BBB"], 30, offsets={"BBB": {3: 0.3, 4: 0.3, 5: 0.3}}))
    out = tm.track_map(doc, "AAA", "BBB")
    assert out["available"] and out["kind"] == "pair" and len(out["segments"]) == 25
    assert out["headline"]["distinguishable_segments"] == 3 and out["headline"]["of_segments"] == 25
    assert out["headline"]["common_laps"] == 30 == out["common_laps"]["count"] == out["pairs"][0]["common_laps"]
    flagged = [s["index"] for s in out["segments"] if s["distinguishable"]]
    assert flagged == [3, 4, 5] and all(out["segments"][i]["less_time_driver"] == "AAA" for i in flagged)
    assert out["headline"]["direction"]["less_time_driver"] == "AAA" and out["headline"]["signs_agree"]


def test_intensity_scale_is_zero_when_not_distinguishable_and_rises_from_a_quarter_to_one():
    assert tm._intensity(0.04, 0.05) == 0.0 and tm._intensity(0.05, 0.05) == 0.0
    assert tm._intensity(0.0501, 0.05) == pytest.approx(0.25, abs=0.01)
    assert tm._intensity(0.05 + 0.15, 0.05) == 1.0 and tm._intensity(5.0, 0.05) == 1.0
    assert tm._intensity(0.125, 0.05) == pytest.approx(0.25 + 0.75 * 0.5, abs=0.001)
    doc = make_doc(race(["AAA", "BBB"], 20, offsets={"BBB": {10: 0.5}}))
    seg = tm.track_map(doc, "AAA", "BBB")["segments"]
    assert seg[10]["intensity"] == 1.0 and all(s["intensity"] == 0.0 for s in seg if not s["distinguishable"])


def test_when_the_two_measures_disagree_on_sign_the_headline_asserts_no_direction_at_all():
    rng = np.random.default_rng(1)
    laps = []
    for n in range(2, 13):                                   # 11 common laps
        a = [x - 0.05 for x in base_durations(rng)]          # A is a little quicker in every segment ...
        a[(n * 7) % 25] += 3.0                               # ... but has one big slow segment, a different one each lap
        laps += [lap("AAA", n, a), lap("BBB", n, base_durations(rng))]
    out = tm.track_map(make_doc(laps), "AAA", "BBB")
    head = out["headline"]
    assert head["signs_agree"] is False and head["direction"] is None and out["pairs"][0]["direction"] is None
    assert "opposite directions" in head["sentence"] and "does not say who was ahead" in head["sentence"]
    assert head["summed_segment_difference"]["magnitude_s"] > 0 and head["median_lap_time_difference"]["magnitude_s"] > 0
    assert len(out["segments"]) == 25                        # the segments are still compared
    blob = json.dumps(head)
    assert "less_time_driver" not in blob and "faster" not in blob


def test_the_headline_is_labelled_a_summed_segment_difference_never_a_lap_time_difference():
    out = tm.track_map(make_doc(race(["AAA", "BBB"], 20)), "AAA", "BBB")
    head = out["headline"]
    assert head["summed_segment_difference"]["label"] == "summed segment difference over the median lap"
    assert head["median_lap_time_difference"]["label"] == "median of the per-lap lap-time differences"
    assert "difference_between_the_two_s" in head and "lap_time_difference" not in head


def test_fewer_than_ten_common_laps_is_not_computable_with_the_count_and_a_reason():
    laps = race(["AAA"], 30) + [lap("BBB", n, base_durations(np.random.default_rng(n))) for n in range(2, 8)]      # 6 laps for BBB
    out = tm.track_map(make_doc(laps), "AAA", "BBB")
    line = out["pairs"][0]
    assert line["computable"] is False and line["not_computable_reason"] == "fewer_than_10_common_laps" and line["common_laps"] == 6
    assert out["headline"]["distinguishable_segments"] is None and out["headline"]["common_laps"] == 6 and out["segments"] == []
    assert "6 laps in common" in line["sentence"]


def test_a_low_lap_pair_carries_a_note_and_a_long_one_does_not():
    short = tm.track_map(make_doc(race(["AAA", "BBB"], 14)), "AAA", "BBB")
    long = tm.track_map(make_doc(race(["AAA", "BBB"], 30)), "AAA", "BBB")
    assert any("Only 14 laps" in n for n in short["notes"]) and not any("Only" in n for n in long["notes"])


def test_only_representative_laps_are_compared_and_compounds_are_carried():
    laps = race(["AAA", "BBB"], 20)
    laps += [lap("AAA", 50, [9.0] * 25, policies=["all_usable_laps"]), lap("BBB", 50, [9.0] * 25, policies=["all_usable_laps"])]      # a safety-car lap
    laps = [dict(l, compound="HARD") if l["driver"] == "BBB" else l for l in laps]
    out = tm.track_map(make_doc(laps), "AAA", "BBB")
    assert out["common_laps"]["count"] == 20 and 50 not in out["common_laps"]["laps"]
    assert out["common_laps"]["compounds"] == {"AAA": {"MEDIUM": 20}, "BBB": {"HARD": 20}}


def test_the_threshold_used_is_the_one_for_the_pairs_own_common_lap_count_and_is_disclosed():
    doc = make_doc(race(["AAA", "BBB"], 25))
    doc["calibration"]["pair"]["tables"]["run_bootstrap"]["table"] = {str(k): 0.1 - 0.001 * k for k in range(10, 31)}
    doc["calibration"]["pair"]["common_mode_factor"] = 0.9          # a stale factor in the file must NOT be applied
    out = tm.track_map(doc, "AAA", "BBB")
    assert out["pairs"][0]["threshold_s"] == pytest.approx(round(0.1 - 0.025, 4)) == out["headline"]["threshold_s"]
    summary = out["calibration"]["pair"]
    assert summary["primary_solver"] == "run_bootstrap" and summary["served_table"]["solver"] == "run_bootstrap" and summary["served_table"]["populations"] == 12
    assert summary["serial_correlation"]["excess"] == 0.13 and set(summary["cross_checks"]) == {"run_aligned", "block_bootstrap", "iid", "window_null"}
    assert summary["block"]["L"] == 8 and summary["run_aligned"]["length_distribution"]["scale"] == 1.0


def test_the_api_reads_the_primary_table_and_follows_primary_solver_not_a_table_name_guess():
    """Five tables differ; the threshold served must be the one primary_solver names - flip it and the served threshold flips."""
    doc = make_doc(race(["AAA", "BBB"], 25))
    pair = doc["calibration"]["pair"]
    served = tm.track_map(doc, "AAA", "BBB")["pairs"][0]["threshold_s"]
    assert served == pytest.approx(pair["tables"]["run_bootstrap"]["table"]["25"], abs=1e-4)
    for solver in ("run_aligned", "block_bootstrap", "iid", "window_null"):
        pair["primary_solver"] = solver
        assert tm.track_map(doc, "AAA", "BBB")["pairs"][0]["threshold_s"] == pytest.approx(pair["tables"][solver]["table"]["25"], abs=1e-4)
    pair["primary_solver"] = "run_bootstrap"
    pair["tables"]["run_bootstrap"]["feasible"] = False
    assert tm.track_map(doc, "AAA", "BBB")["pairs"][0]["computable"] is False           # no feasible primary: not computable, never a silent fallback to another table


def test_threshold_for_k_in_track_map_matches_the_analysis_module():
    kb = {"primary_solver": "run_bootstrap", "tables": {"run_bootstrap": {"feasible": True, "kmax": 20, "table": {str(k): 0.1 - 0.001 * k for k in range(10, 21)}, "extension": {"a": 0.02, "c": 0.002}}}}
    for k in (9, 10, 15, 20, 21, 40, 90):
        a, b = tm.threshold_for_k(kb, k), ms.threshold_for_k(kb, k)
        assert (a is None and b is None) or a == pytest.approx(b)
    assert tm.threshold_for_k({"primary_solver": "run_bootstrap"}, 15) is None and tm.threshold_for_k({"primary_solver": "x", "tables": {"run_bootstrap": {"feasible": True}}}, 15) is None


def test_nothing_unavailable_is_dressed_up_and_the_vocabulary_matches_the_speed_block():
    out = tm.track_map(None, "AAA", "BBB")
    assert out["available"] is False and out["unavailable_reason"] == "minisectors_not_persisted" and out["segments"] == [] and out["headline"] is None


def test_refusals_name_the_first_driver_at_fault_and_caller_errors_are_value_errors():
    laps = race(["AAA", "BBB"], 20) + [lap("CCC", 9, [3.0] * 25, policies=["all_usable_laps"])]
    doc = make_doc(laps)
    with pytest.raises(ComparisonRefused) as e:
        tm.track_map(doc, "AAA", "ZZZ")
    assert (e.value.reason, e.value.driver) == ("driver_not_in_session", "ZZZ")
    with pytest.raises(ComparisonRefused) as e:
        tm.track_map(doc, "AAA", "CCC")
    assert (e.value.reason, e.value.driver) == ("driver_did_not_run", "CCC")
    for bad in (("AAA",), ("AAA", "AAA"), ("AAA", "BBB", "CCC", "DDD")):
        with pytest.raises(ValueError):
            tm.track_map(doc, *bad)


def test_no_share_percentage_winner_or_ranking_anywhere_in_the_payload():
    doc = make_doc(race(["AAA", "BBB", "CCC"], 25, offsets={"BBB": {2: 0.4}}))
    for drivers in (("AAA", "BBB"), ("AAA", "BBB", "CCC")):
        out = tm.track_map(doc, *drivers)
        keys = {k.lower() for k in walk(out)}
        bad = [k for k in keys if any(w in k for w in ("percent", "pct", "won", "winner", "rank", "faster", "slower")) and k != "threshold_percent"]
        assert bad == []
        assert [k for k in keys if "share" in k and k not in ("full_throttle_share", "per_driver_whole_lap_share", "lap_to_lap_p95_share", "median_share")] == []
        text = json.dumps({k: v for k, v in out.items() if k != "framing"}).lower()      # the framing sentence itself says "not who was faster"
        assert "faster" not in text and "slower" not in text and "winner" not in text


def test_the_same_document_and_drivers_give_the_same_response():
    doc = make_doc(race(["AAA", "BBB", "CCC"], 25, offsets={"BBB": {2: 0.4}}))
    assert json.dumps(tm.track_map(doc, "AAA", "CCC", "BBB"), sort_keys=True) == json.dumps(tm.track_map(doc, "AAA", "CCC", "BBB"), sort_keys=True)


# ---------------------------------------------------------------------------------------------------------------- triples
def test_a_triple_reports_the_fastest_against_second_per_segment_and_each_pair_with_its_own_lap_count():
    laps = race(["AAA", "BBB"], 30, offsets={"BBB": {6: 0.3}}) + [lap("CCC", n, base_durations(np.random.default_rng(100 + n), 0.2 if True else 0)) for n in range(12, 24)]
    out = tm.track_map(make_doc(laps), "AAA", "BBB", "CCC")
    assert out["kind"] == "triple" and out["headline"]["common_laps"] == 12 == out["common_laps"]["count"]
    assert {(p["first"], p["second"]): p["common_laps"] for p in out["pairs"]} == {("AAA", "BBB"): 30, ("AAA", "CCC"): 12, ("BBB", "CCC"): 12}
    seg6 = out["segments"][6]
    assert seg6["distinguishable"] and seg6["less_time_driver"] in ("AAA", "BBB", "CCC") and seg6["gap_to_second_s"] > 0
    assert out["headline"]["distinguishable_segments"] == sum(s["distinguishable"] for s in out["segments"])
    assert "summed_segment_difference" not in out["headline"]            # a triple has no single net difference; its pairs do


def test_a_triple_with_too_few_common_laps_says_so_and_still_lists_the_pairs():
    laps = race(["AAA", "BBB"], 30) + [lap("CCC", n, base_durations(np.random.default_rng(n))) for n in range(2, 8)]
    out = tm.track_map(make_doc(laps), "AAA", "BBB", "CCC")
    assert out["headline"]["computable"] is False and out["headline"]["common_laps"] == 6 and len(out["pairs"]) == 3 and out["segments"] == []


# -------------------------------------------------------------------------------------------------------------------- store
def test_the_store_writes_atomically_reports_unchanged_and_never_replaces_different_bytes(tmp_path):
    doc = make_doc(race(["AAA", "BBB"], 12))
    path, outcome = store.save_document(doc, tmp_path)
    assert outcome == "written" and path.name == "2099_07_test-grand-prix_R.minisectors.json" and not list(tmp_path.glob("*.tmp"))
    assert store.save_document(doc, tmp_path)[1] == "unchanged"
    changed = make_doc(race(["AAA", "BBB"], 13))
    with pytest.raises(FileExistsError):
        store.save_document(changed, tmp_path)
    assert store.load_document(path)["verification"]["laps_derived"] == len(doc["laps"])
    assert store.save_document(changed, tmp_path, replace=True)[1] == "written"


def test_the_store_indexes_and_finds_a_session_by_year_round_and_type(tmp_path):
    store.save_document(make_doc(race(["AAA", "BBB"], 12)), tmp_path)
    assert list(store.index_profiles(tmp_path)) == [(2099, 7, "R")]
    assert store.find_document(2099, 7, "R", tmp_path)["session"]["event_name"] == "Test Grand Prix"
    assert store.find_document(2099, 8, "R", tmp_path) is None and store.find_document(2099, 7, "R", tmp_path / "missing") is None


@pytest.mark.parametrize("breakage", ["missing_key", "wrong_schema", "short_array", "nan", "does_not_reconcile", "duplicate", "bad_geometry", "throttle_over_time"])
def test_the_store_refuses_a_malformed_or_inconsistent_document(breakage):
    doc = make_doc(race(["AAA", "BBB"], 12))
    if breakage == "missing_key":
        del doc["calibration"]
    elif breakage == "wrong_schema":
        doc["schema_version"] = "0.9"
    elif breakage == "short_array":
        doc["laps"][0]["durations_s"].pop()
    elif breakage == "nan":
        doc["laps"][0]["durations_s"][3] = float("nan")
    elif breakage == "does_not_reconcile":
        doc["laps"][0]["lap_time_s"] += 0.01
    elif breakage == "duplicate":
        doc["laps"].append(dict(doc["laps"][0]))
    elif breakage == "bad_geometry":
        doc["geometry"]["segment_paths"].pop()
    else:
        doc["laps"][0]["full_throttle_s"][0] = doc["laps"][0]["durations_s"][0] + 1.0
    with pytest.raises(store.MinisectorFileError):
        store.validate_document(doc)


def test_the_store_module_needs_no_numpy_fastf1_or_pandas():
    from pathlib import Path
    for name in ("minisector_store.py", "track_map.py"):
        src = (Path(__file__).resolve().parents[1] / "src" / "saif1" / name).read_text(encoding="utf-8")
        for banned in ("import numpy", "from numpy", "import fastf1", "from fastf1", "import pandas", "from pandas"):
            assert banned not in src, (name, banned)


# --- the per-circuit floor, as the MAP reads it -----------------------------------------------------------------
# The solver writes a floor into every profile; until this existed, track_map ignored it and used the project constant,
# so a circuit that earns NO floor (calibration.min_common_laps is null) was still served a full map. Hungary 2026 is
# such a circuit and it was on disk, pushed, with nothing downstream reading the field that refuses it.

def _with_floor(doc, floor, *, kinds=True, top=True):
    """Set the declared floor, or remove the key entirely with floor='absent' (a profile derived before floors existed)."""
    cal = doc["calibration"]
    for target, on in ((cal, top), (cal["pair"], kinds), (cal["triple"], kinds)):
        if not on:
            continue
        if floor == "absent":
            target.pop("min_common_laps", None)
        else:
            target["min_common_laps"] = floor
    return doc


def test_a_circuit_that_earns_no_floor_is_offered_no_map_at_all():
    """Not "not computable for this pair" - unavailable for the session. More laps would not fix it: no lap count works."""
    doc = _with_floor(make_doc(race(["AAA", "BBB"], 40)), None)
    out = tm.track_map(doc, "AAA", "BBB")
    assert out["available"] is False
    assert out["unavailable_reason"] == tm.NO_FLOOR == "calibration_supports_no_floor"
    assert out["segments"] == [] and out["pairs"] == [] and out["headline"] is None
    assert out["session"]["event_name"] == "Test Grand Prix"            # the session is still named: it IS persisted
    # and the same for three drivers, which has its own code path
    out3 = tm.track_map(_with_floor(make_doc(race(["AAA", "BBB", "CCC"], 40)), None), "AAA", "BBB", "CCC")
    assert out3["available"] is False and out3["unavailable_reason"] == tm.NO_FLOOR


def test_a_floor_above_the_project_constant_is_honoured_and_named_in_the_reason():
    """A circuit whose own bins support only 20 must refuse 19 - and say 20, not the hardcoded 10 it used to say."""
    served = tm.track_map(_with_floor(make_doc(race(["AAA", "BBB"], 20)), 20), "AAA", "BBB")
    assert served["available"] is True and served["pairs"][0]["computable"] is True
    refused = tm.track_map(_with_floor(make_doc(race(["AAA", "BBB"], 19)), 20), "AAA", "BBB")
    line = refused["pairs"][0]
    assert line["computable"] is False
    assert line["not_computable_reason"] == "fewer_than_20_common_laps", line
    assert "at least 20 are needed" in line["sentence"] and "10" not in line["sentence"].split("at least")[1]


def test_a_profile_derived_before_floors_existed_still_reads_as_the_project_floor():
    """A MISSING key means the old project-wide floor; a key set to None means no floor at all. Collapsing the two would
    serve a map for exactly the circuit that must not have one."""
    doc = _with_floor(make_doc(race(["AAA", "BBB"], 30)), "absent")
    assert "min_common_laps" not in doc["calibration"]["pair"]
    out = tm.track_map(doc, "AAA", "BBB")
    assert out["available"] is True and out["pairs"][0]["computable"] is True
    assert tm.floor_for(doc["calibration"]["pair"]) == tm.MIN_COMMON_LAPS == 10


def test_every_persisted_profile_is_served_exactly_as_its_own_floor_declares():
    """The code and the data must agree about which circuits have a map. Reads the real files: a circuit with a null
    floor must come back unavailable, and one with a floor must come back available."""
    import glob
    from pathlib import Path

    files = sorted(glob.glob(str(Path(__file__).resolve().parents[1] / "data" / "profiles" / "*.minisectors.json")))
    if not files:
        pytest.skip("no persisted profile files")
    served, refused, drawn = 0, 0, 0
    for path in files:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        # The two drivers with the most laps, so the pair usually HAS enough common laps. Picking alphabetically does
        # not: ALB and ALO shared 9 laps at Canada 2026 and 1 at Mexico City, which is a correct refusal of the pair
        # and says nothing about whether the session is offered a map.
        counts = {}
        for lap in doc["laps"]:
            counts[lap["driver"]] = counts.get(lap["driver"], 0) + 1
        drivers = [d for d, _n in sorted(counts.items(), key=lambda kv: -kv[1])[:2]]
        out = tm.track_map(doc, *drivers)
        if doc["calibration"]["min_common_laps"] is None:
            assert out["available"] is False and out["unavailable_reason"] == tm.NO_FLOOR, path
            assert out["segments"] == [] and out["pairs"] == [] and out["headline"] is None, path
            refused += 1
        else:
            assert out["available"] is True and out["unavailable_reason"] is None, path
            assert out["pairs"] and out["pairs"][0]["common_laps"] is not None, path
            if out["pairs"][0]["computable"]:
                assert len(out["segments"]) == tm.SEGMENTS, path      # a served, computable pair draws the whole track
                drawn += 1
            served += 1
    assert served >= 20, served
    assert drawn >= 20, f"only {drawn} of {served} served circuits drew a map for their two busiest drivers"
    assert refused == 1, f"expected Hungary 2026 alone to be refused, got {refused}"
