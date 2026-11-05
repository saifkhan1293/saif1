"""analysis/minisectors.py on a synthetic circuit: alignment, the hard reconciliation gate, the null calibration and its determinism."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from saif1.analysis import minisectors as ms
from saif1.analysis import quality
from saif1.exceptions import MinisectorReconciliationError
from tests.minisector_synth import DRIVERS, SMALL_DRIVERS, A, B, make_lap, make_race

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def race():
    return make_race(DRIVERS, n_laps=40, seed=3)


@pytest.fixture(scope="module")
def small_race():
    return make_race(SMALL_DRIVERS, n_laps=34, seed=3)


@pytest.fixture(scope="module")
def small_derived(small_race):
    return ms.derive_profiles(small_race)


@pytest.fixture(scope="module")
def calibrated(small_derived):
    """ONE calibration of the small synthetic session, shared (calibrating is the slow step)."""
    return ms.calibrate(small_derived["profiles"])


@pytest.fixture(scope="module")
def derived(race):
    return ms.derive_profiles(race)


def test_policy_constants_match_the_quality_module():
    assert ms.SEVERE_TRACK_STATUS_CODES == quality.SEVERE_TRACK_STATUS_CODES
    assert ms.NON_GREEN_TRACK_STATUS_CODES == quality.NON_GREEN_TRACK_STATUS_CODES


def test_lap_policies_follow_the_named_policies():
    base = dict(driver="X", lap=5, pit_in=False, pit_out=False, accurate=True, deleted=False, track_status="1")
    assert ms.lap_policies(base) == [ms.POLICY_ALL, ms.POLICY_REPRESENTATIVE, ms.POLICY_GREEN]
    assert ms.lap_policies({**base, "track_status": "12"}) == [ms.POLICY_ALL, ms.POLICY_REPRESENTATIVE]      # yellow: kept, not green
    assert ms.lap_policies({**base, "track_status": "14"}) == [ms.POLICY_ALL]                                  # safety car
    assert ms.lap_policies({**base, "lap": 1}) == []                                                          # lap 1 is never used
    for key in ("pit_in", "pit_out", "deleted"):
        assert ms.lap_policies({**base, key: True}) == []
    assert ms.lap_policies({**base, "accurate": False}) == []


def test_the_analysis_module_imports_neither_fastf1_nor_pandas():
    src = (ROOT / "src" / "saif1" / "analysis" / "minisectors.py").read_text(encoding="utf-8")
    for banned in ("import fastf1", "from fastf1", "import pandas", "from pandas"):
        assert banned not in src


def test_every_derived_lap_has_25_finite_durations_that_sum_to_its_lap_time(derived):
    assert derived["profiles"] and derived["reconcile_max_abs_s"] < 1e-9
    for p in derived["profiles"]:
        assert len(p["durations"]) == ms.SEGMENTS and np.all(np.isfinite(p["durations"])) and np.all(p["durations"] > 0)
        assert abs(p["durations"].sum() - p["lap_time_s"]) < 1e-9
        assert np.all(p["full_throttle"]["full_throttle_s"] <= p["durations"] + 1e-12)


def test_lap_one_pit_laps_and_unusable_laps_are_not_derived():
    rng = np.random.default_rng(0)
    laps = [make_lap("A", i, rng) for i in range(1, 30)] + [make_lap("B", 7, rng, pit_in=True), make_lap("B", 8, rng, deleted=True), make_lap("B", 9, rng, accurate=False)]
    out = ms.derive_profiles(laps)
    assert {(p["driver"], p["lap"]) for p in out["profiles"]} == {("A", i) for i in range(2, 30)}


def test_a_lap_whose_timing_disagrees_with_its_telemetry_is_excluded_and_counted(race):
    laps = [dict(lap) for lap in race]
    laps[5]["lap_time_s"] += 0.5
    out = ms.derive_profiles(laps)
    assert out["excluded"] == {"telemetry_span_differs_from_lap_time": 1}
    assert (laps[5]["driver"], laps[5]["lap"]) not in {(p["driver"], p["lap"]) for p in out["profiles"]}


def test_too_many_unreconciled_laps_refuse_the_session(race):
    laps = [dict(lap, lap_time_s=lap["lap_time_s"] + 0.5) if i % 5 == 0 else lap for i, lap in enumerate(race)]
    with pytest.raises(MinisectorReconciliationError):
        ms.derive_profiles(laps)


def test_a_planted_slowdown_lands_in_the_segments_it_was_planted_in_and_the_sum_reconciles():
    drivers = {"FAST": {"pace": 1.0, "own_noise": 0.0}, "SLOW": {"pace": 1.0, "own_noise": 0.0, "slow_zone": (0.25, 0.5), "slow_extra": 0.6}}
    laps = make_race(drivers, n_laps=24, seed=5, common_sd=0.0)
    out = ms.derive_profiles(laps)
    m = ms.driver_matrices(out["profiles"])
    delta = np.median(m["SLOW"], axis=0) - np.median(m["FAST"], axis=0)
    assert delta.sum() == pytest.approx(0.6, abs=0.03)                           # the segments account for the whole lap-time difference
    theta = np.linspace(0, 2 * np.pi, 20001)
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(A * np.cos(theta)), np.diff(B * np.sin(theta))))])
    s /= s[-1]
    lo, hi = np.interp([np.pi / 2, np.pi], theta, s)                             # theta fractions 0.25..0.5 as arclength fractions
    centres = (np.arange(ms.SEGMENTS) + 0.5) / ms.SEGMENTS
    inside, outside = (centres > lo + 0.03) & (centres < hi - 0.03), (centres < lo - 0.03) | (centres > hi + 0.03)
    assert delta[inside].min() > 0.02 and np.abs(delta[outside]).max() < 0.02


def test_segment_paths_cover_the_outline_with_25_segments(derived):
    paths = ms.segment_paths(derived["outline"])
    assert [p["index"] for p in paths] == list(range(25)) and all(len(p["path"]) >= 2 for p in paths)
    assert sum(p["length_m"] for p in paths) == pytest.approx(derived["outline"].length_m, rel=0.01)


def test_thresholds_are_deterministic_and_have_no_random_draws(derived):
    m = ms.driver_matrices(derived["profiles"])
    first, second = ms.window_thresholds(m, "pair"), ms.window_thresholds(m, "pair")
    assert first == second and first["feasible"]
    assert ms.window_thresholds(m, "triple") == ms.window_thresholds(m, "triple")


def test_the_null_flags_about_five_percent_at_its_own_lap_count(derived):
    m = ms.driver_matrices(derived["profiles"])
    block = ms.window_thresholds(m, "pair")
    for k in (10, block["kmax"]):
        thr = block["table"][str(k)]
        vals = np.concatenate([np.concatenate(ms._window_stats(mat, k, "pair")) for mat in m.values() if len(mat) >= 2 * k])
        assert (vals > thr).mean() == pytest.approx(0.05, abs=0.01)


def test_triples_get_their_own_threshold_not_the_pairs(derived):
    m = ms.driver_matrices(derived["profiles"])
    pair, triple = ms.window_thresholds(m, "pair"), ms.window_thresholds(m, "triple")
    assert triple["feasible"] and triple["kmax"] < pair["kmax"]        # three sets need more laps per window
    assert triple["table"]["10"] != pair["table"]["10"]


def test_a_session_with_too_few_laps_has_no_calibration():
    rng = np.random.default_rng(0)
    laps = [make_lap(f"D{d}", i, rng) for d in range(10) for i in range(1, 12)]            # 10 laps a driver: not enough for k=10 windows
    out = ms.calibrate(ms.derive_profiles(laps)["profiles"])
    assert out["pair"]["tables"]["block_bootstrap"]["feasible"] is False and ms.threshold_for_k(out["pair"], 10) is None


def test_fit_extension_recovers_the_curve_and_falls_back_when_it_cannot():
    table = {k: float(np.sqrt(0.08 / k + 0.001)) for k in range(10, 25)}
    ext = ms.fit_extension(table)
    assert ext["a"] == pytest.approx(0.08, rel=1e-6) and ext["c"] == pytest.approx(0.001, rel=1e-6)
    assert ms.fit_extension({10: 0.1, 11: 0.1}) is None
    assert ms.fit_extension({k: 0.05 + 0.001 * k for k in range(10, 20)}) is None      # a rising table has no 1/k fit


def _kind_block(primary="block_bootstrap"):
    table = lambda off: {"feasible": True, "kmax": 20, "table": {str(k): off - 0.001 * k for k in range(10, 21)}, "extension": {"a": 0.02, "c": 0.002}}
    return {"primary_solver": primary, "common_mode_factor": 0.9,                      # a stale factor must not be applied
            "tables": {"block_bootstrap": table(0.10), "iid": table(0.08), "run_bootstrap": table(0.09), "window_null": table(0.07)}}


def test_threshold_for_k_reads_the_named_primary_table_with_floor_and_extension_and_no_factor():
    kb = _kind_block()
    assert ms.threshold_for_k(kb, 9) is None
    assert ms.threshold_for_k(kb, 12) == pytest.approx(0.088)
    far = ms.threshold_for_k(kb, 60)
    assert far == pytest.approx(min(0.08, (0.02 / 60 + 0.002) ** 0.5)) and far <= ms.threshold_for_k(kb, 20)
    dead = _kind_block()
    dead["tables"]["block_bootstrap"] = {"solver": "block_bootstrap", "feasible": False}
    assert ms.threshold_for_k(dead, 15) is None


def test_the_primary_is_whatever_primary_solver_names_and_each_table_is_reachable_by_its_solver_name():
    kb = _kind_block("iid")
    assert ms.threshold_for_k(kb, 12) == pytest.approx(0.068)                       # the iid table, because the file says so
    assert ms.table_threshold_for_k(kb, "block_bootstrap", 12) == pytest.approx(0.088)
    assert ms.table_threshold_for_k(kb, "run_bootstrap", 12) == pytest.approx(0.078)
    assert ms.window_threshold_for_k(kb, 12) == pytest.approx(0.058) and ms.table_threshold_for_k(kb, "nope", 12) is None


def test_common_mode_factor_is_below_one_when_laps_share_a_disturbance_and_near_one_when_not():
    shared = ms.common_mode_factor(ms.laps_by_driver(ms.derive_profiles(make_race(DRIVERS, n_laps=40, seed=2, common_sd=0.03))["profiles"]))
    alone = ms.common_mode_factor(ms.laps_by_driver(ms.derive_profiles(make_race(DRIVERS, n_laps=40, seed=2, common_sd=0.0))["profiles"]))
    assert shared["factor"] < alone["factor"] - 0.1 and 0.9 < alone["factor"] < 1.15


def test_the_document_is_byte_identical_when_derived_twice_and_the_calibration_reproduces_from_the_file(small_race):
    from saif1 import minisector_store as store
    session = {"year": 2099, "round_number": 1, "session_type": "R", "event_name": "Synthetic Grand Prix", "session_date": "2099-01-01"}
    one = ms.derive_document(small_race, session, {"fastf1_version": "x"}, store.SCHEMA_VERSION)
    two = ms.derive_document(small_race, session, {"fastf1_version": "x"}, store.SCHEMA_VERSION)
    assert store.dumps(one) == store.dumps(two)
    again = json.loads(store.dumps(one))
    store.validate_document(again)
    recal = ms.calibrate(ms.profiles_from_document(again))
    assert json.dumps(recal, sort_keys=True) == json.dumps(again["calibration"], sort_keys=True)


def test_throttle_summary_documents_the_threshold_sensitivity(derived):
    t = ms.throttle_summary(derived["profiles"])
    assert t["threshold_percent"] == 98.0 and set(t["levels"]) == {"90", "95", "98", "99"}
    assert 0 < t["levels"]["98"]["median_share"] <= 1
    assert t["levels"]["90"]["median_share"] >= t["levels"]["98"]["median_share"] >= t["levels"]["99"]["median_share"] - 1e-9


def test_calibration_names_its_primary_and_keeps_every_cross_check_with_its_own_rates(calibrated):
    assert calibrated["threshold_method"] == "block_bootstrap"
    for kind, noun in (("pair", "pairs"), ("triple", "triples")):
        kb = calibrated[kind]
        assert kb["primary_solver"] == "block_bootstrap" and kb["common_mode_factor"] == 1.0
        assert set(kb["tables"]) == {"block_bootstrap", "iid", "run_bootstrap", "window_null"}
        assert {name: tb["solver"] for name, tb in kb["tables"].items()} == {name: name for name in kb["tables"]}          # every table says which solver made it
        assert kb["tables"]["block_bootstrap"]["role"] == "primary" and all(kb["tables"][n]["role"] == "cross_check" for n in ("iid", "run_bootstrap", "window_null"))
        v = kb["validation"]
        assert [b["common_laps_from"] for b in v["bins"]] == [10, 20, 40]
        assert any(b["lap_difference_estimate"] is not None and b["bootstrap_estimate"] is not None and b[noun] > 0 for b in v["bins"])
        assert v["target"] == 0.05 and "exchangeable" in v["assumes"] and "not a confidence interval" in v["reading_guide"]
        assert set(kb["cross_check_validation"]) == {"iid", "run_bootstrap", "window_null"}
    assert "beyond_kmax" in calibrated["pair"]["cross_check_validation"]["window_null"] and "beyond_kmax" not in calibrated["pair"]["validation"]
    assert calibrated["pair"]["common_mode_diagnostic"]["applied"] is False


def test_the_block_table_documents_how_its_block_length_was_chosen(calibrated):
    sel = calibrated["pair"]["tables"]["block_bootstrap"]["block_selection"]
    assert sel["L"] == min(max(sel["L_acf"], sel["L_run"]), sel["cap"]) and sel["cap_binding"] == (max(sel["L_acf"], sel["L_run"]) > sel["cap"])
    assert len(sel["acf"]["median"]) == len(sel["acf"]["excess"]) == 12 and "politis_white" in sel and "rule" in sel
    sens = calibrated["pair"]["tables"]["block_bootstrap"]["sensitivity"]
    assert 1 in sens["block_lengths"] and sel["L"] in sens["block_lengths"]
    for row in sens["at_k"].values():
        assert row["ratio_to_chosen"][str(sel["L"])] == pytest.approx(1.0)


def test_block_thresholds_are_deterministic_and_never_below_the_iid_ones_by_much(small_derived):
    from saif1.analysis import minisector_validation as mv
    per = ms.laps_by_driver(small_derived["profiles"])
    stints = ms.stints_by_driver(small_derived["profiles"])
    pops = mv.populations_with_runs(per, stints, "pair")
    one = mv.scheme_table(per, stints, "pair", "block_bootstrap", 6, pops_runs=pops)
    two = mv.scheme_table(per, stints, "pair", "block_bootstrap", 6, pops_runs=pops)
    assert one == two and one["feasible"] and one["solver"] == "block_bootstrap" and one["block_length"] == 6
    t = [one["table"][str(k)] for k in range(10, one["kmax"] + 1)]
    assert t[0] > t[-1] and one["extension"]["a"] > 0


def test_the_block_threshold_hits_its_target_on_fresh_draws_in_its_own_world(small_derived):
    """Held-out check of the solve itself (NOT evidence about real pairs; the independent instruments and the worlds are for that)."""
    from saif1.analysis import minisector_validation as mv
    per = ms.laps_by_driver(small_derived["profiles"])
    stints = ms.stints_by_driver(small_derived["profiles"])
    pops = mv.populations_with_runs(per, stints, "pair")
    table = mv.scheme_table(per, stints, "pair", "block_bootstrap", 6, pops_runs=pops)["table"]
    rng = np.random.default_rng(12345)
    for k in (10, 20, 30):
        thr = table[str(k)]
        rate = np.mean([(mv._stat_from_idx("pair", p, mv._indices_c(len(p), k, rng, 300, 6)) > thr).mean() for p, _ in pops])
        assert rate == pytest.approx(0.05, abs=0.012), (k, rate)


def test_circular_block_indices_wrap_truncate_and_never_exceed_the_series():
    from saif1.analysis import minisector_validation as mv
    rng = np.random.default_rng(1)
    idx = mv._indices_c(30, 25, rng, 500, 8)
    assert idx.shape == (500, 25) and idx.min() >= 0 and idx.max() < 30
    steps = np.diff(idx, axis=1) % 30
    assert (steps[:, [i for i in range(24) if (i + 1) % 8 != 0]] == 1).all()                    # consecutive laps inside every block, wrapping at the end
    assert (idx[:, 25 - 1] >= 0).all() and (mv._indices_c(30, 5, rng, 50, 12).shape == (50, 5))      # L is never longer than k
    flat = mv._indices_c(30, 25, rng, 500, 8, circular=False)
    assert flat.max() < 30 and (np.diff(flat, axis=1)[:, [i for i in range(24) if (i + 1) % 8 != 0]] == 1).all()   # non-circular: no wrap


def test_run_resampling_copies_whole_runs_and_covers_k():
    from saif1.analysis import minisector_validation as mv
    rid = np.repeat(np.arange(4), [5, 9, 6, 10])
    starts = {0: 0, 1: 5, 2: 14, 3: 20}
    ends = {0: 4, 1: 13, 2: 19, 3: 29}
    idx = mv._run_indices(rid, 20, np.random.default_rng(2), 200)
    assert idx.shape == (200, 20) and idx.min() >= 0 and idx.max() < 30
    for row in idx[:50]:
        first = rid[row[0]]
        assert row[0] == starts[first]                                                         # a draw begins at the start of a run
        pos, ok = 0, True
        while pos < 20:
            run = rid[row[pos]]
            span = min(ends[run] - row[pos] + 1, 20 - pos)
            ok &= bool((row[pos:pos + span] == np.arange(row[pos], row[pos] + span)).all())
            pos += span
        assert ok


def test_politis_white_is_larger_for_a_more_correlated_series():
    from saif1.analysis import minisector_validation as mv
    rng = np.random.default_rng(3)
    def ar(phi, n=200):
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = phi * x[t - 1] + rng.standard_normal()
        return x
    low = np.median([mv.politis_white(ar(0.0)) for _ in range(20)])
    high = np.median([mv.politis_white(ar(0.7)) for _ in range(20)])
    assert high > low >= 1.0 and mv.politis_white(np.ones(40)) is None


def test_solving_on_raw_residuals_never_gives_a_lower_threshold_than_on_symmetrised_ones_when_the_data_are_skewed():
    from saif1.analysis import minisector_validation as mv
    rng = np.random.default_rng(4)
    pops = []
    for _ in range(10):
        D = 0.03 * rng.gamma(2.0, 1.0, size=(50, 25))                                   # right-skewed paired differences
        pops.append(D - np.median(D, axis=0))
    for k in (10, 20, 30):
        raw = mv.solve_threshold(pops, "pair", k, np.random.default_rng(9))
        sym = mv.solve_threshold([np.concatenate([p, -p]) for p in pops], "pair", k, np.random.default_rng(9))
        assert raw >= sym * 0.98, (k, raw, sym)
