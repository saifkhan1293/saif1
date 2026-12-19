"""The validators are run against a world where the answer is KNOWN, and fail if they read outside a stated tolerance.

This exists because a validator once passed every ordinary test while being statistically wrong: tests that assert the code does
what it says cannot catch what it says being biased. The centred sign flip (subtract the pair's median, then flip) was used to
validate the thresholds and read about 1.5 times too LOW; the uncentred flip proposed to replace it reads 2-3 times too HIGH on
pairs that really differ. Both are kept below as 'rejected instruments' and a test asserts that the tolerance check REJECTS them,
which is what proves the check has teeth.
"""

from __future__ import annotations

import glob
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from saif1.analysis import minisector_validation as mv

ROOT = Path(__file__).resolve().parents[1]
KS = (10, 15, 20, 30)
# The stated tolerances: (estimate - truth) must lie inside these, as rates, in an iid known-truth world.
PAIR_LAP_DIFFERENCE_RANGE = (-0.025, 0.005)    # reads 1-2 points LOW, never meaningfully high
PAIR_BOOTSTRAP_RANGE = (-0.010, 0.020)         # reads close to the truth, at most 2 points high
TRIPLE_LAP_DIFFERENCE_RANGE = (-0.025, 0.010)
TRIPLE_BOOTSTRAP_RANGE = (-0.010, 0.020)


def rejected_centred_flip(D, thr, rng, draws=mv.DRAWS):
    """THE OLD VALIDATOR (rejected): centre per segment, then flip one sign per lap."""
    k = len(D)
    C = D - np.median(D, axis=0)
    sg = rng.choice([-1.0, 1.0], size=(draws, k, 1))
    return float((np.abs(np.median(sg * C[None], axis=1)) > thr).mean())


def rejected_uncentred_flip(D, thr, rng, draws=mv.DRAWS):
    """THE PROPOSED REPLACEMENT (rejected): flip the raw differences - counts a real difference between the drivers as noise."""
    k = len(D)
    sg = rng.choice([-1.0, 1.0], size=(draws, k, 1))
    return float((np.abs(np.median(sg * D[None], axis=1)) > thr).mean())


def synthetic_pair_populations(n_pops=8, n_laps=300, seed=11):
    """Heavy-tailed (t, 4 df) residuals with a lap-wide component shared across the 25 segments, and a real offset per pair."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_pops):
        lap_wide = 0.02 * rng.standard_normal((n_laps, 1))
        D = 0.03 * rng.standard_t(4, size=(n_laps, 25)) + lap_wide
        mu = rng.uniform(-0.06, 0.06, size=25)
        out.append((D - np.median(D, axis=0), mu))
    return out


def synthetic_triple_populations(n_pops=6, n_laps=300, seed=12):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_pops):
        lap_wide = 0.02 * rng.standard_normal((1, n_laps, 1))
        X = 0.03 * rng.standard_t(4, size=(3, n_laps, 25)) + lap_wide
        mu = rng.uniform(-0.06, 0.06, size=(3, 1, 25))
        out.append((X - np.median(X, axis=1, keepdims=True), mu))
    return out


def threshold_with_truth_near(pops, kind, k, quantile=0.92, seed=0):
    """A threshold that realises roughly 8% on this world (so there is something to measure), found from the population itself."""
    rng = np.random.default_rng(seed)
    vals = []
    for e, _ in pops:
        if kind == "pair":
            pop = np.concatenate([e, -e])
            vals += [np.abs(np.median(pop[rng.choice(len(pop), k, replace=False)], axis=0)) for _ in range(40)]
        else:
            n = e.shape[1]
            vals += [mv._top2(np.median(e[:, rng.choice(n, k, replace=False), :] * rng.choice([-1.0, 1.0], size=(1, k, 1)), axis=1)) for _ in range(40)]
    return float(np.quantile(np.concatenate(vals), quantile))


def reading_vs_truth(kind, pops, instrument, with_offset=True):
    """{k: (truth, reading)} for the instrument in the known-truth world."""
    out = {}
    for k in KS:
        thr = threshold_with_truth_near(pops, kind, k)
        r = mv.known_truth(kind, pops, k, thr, {"x": instrument}, with_offset=with_offset)
        out[k] = (r["truth"], r["x"])
    return out


def assert_within(readings, tol=None, rng_range=None):
    """The tolerance check itself. Raises AssertionError naming the lap counts that read outside it."""
    bad = []
    for k, (truth, read) in readings.items():
        dev = read - truth
        if tol is not None and abs(dev) > tol:
            bad.append((k, round(100 * truth, 1), round(100 * read, 1)))
        if rng_range is not None and not (rng_range[0] <= dev <= rng_range[1]):
            bad.append((k, round(100 * truth, 1), round(100 * read, 1)))
    assert not bad, f"reads outside the stated tolerance of the known truth (k, truth %, reading %): {bad}"


@pytest.fixture(scope="module")
def pair_pops():
    return synthetic_pair_populations()


@pytest.fixture(scope="module")
def triple_pops():
    return synthetic_triple_populations()


# ------------------------------------------------------------------------------------------------------------- the instruments
@pytest.mark.parametrize("with_offset", [False, True])
def test_the_lap_difference_estimate_reads_one_to_two_points_low_of_the_known_truth_for_pairs_with_and_without_a_real_offset(pair_pops, with_offset):
    assert_within(reading_vs_truth("pair", pair_pops, mv.pair_lap_difference, with_offset), rng_range=PAIR_LAP_DIFFERENCE_RANGE)


def test_the_bootstrap_estimate_reads_close_to_the_known_truth_for_pairs(pair_pops):
    assert_within(reading_vs_truth("pair", pair_pops, mv.pair_bootstrap), rng_range=PAIR_BOOTSTRAP_RANGE)


def test_the_triple_estimates_read_within_their_stated_tolerances_of_the_known_truth(triple_pops):
    assert_within(reading_vs_truth("triple", triple_pops, mv.triple_lap_difference), rng_range=TRIPLE_LAP_DIFFERENCE_RANGE)
    assert_within(reading_vs_truth("triple", triple_pops, mv.triple_bootstrap), rng_range=TRIPLE_BOOTSTRAP_RANGE)


# ---------------------------------------------------------------------------------------------- the check has teeth (rejected ones)
def test_the_tolerance_check_REJECTS_the_old_centred_flip_which_reads_too_low(pair_pops):
    readings = reading_vs_truth("pair", pair_pops, rejected_centred_flip, with_offset=True)
    assert max(truth - read for truth, read in readings.values()) > 0.02, readings            # it really is biased low on this world
    with pytest.raises(AssertionError, match="outside the stated tolerance"):
        assert_within(readings, rng_range=PAIR_LAP_DIFFERENCE_RANGE)
    with pytest.raises(AssertionError, match="outside the stated tolerance"):
        assert_within(readings, rng_range=PAIR_BOOTSTRAP_RANGE)


def test_the_tolerance_check_REJECTS_the_uncentred_flip_when_the_pair_really_differs(pair_pops):
    readings = reading_vs_truth("pair", pair_pops, rejected_uncentred_flip, with_offset=True)
    assert min(read - truth for truth, read in readings.values()) > 0.03, readings              # it counts the real offset as noise
    with pytest.raises(AssertionError, match="outside the stated tolerance"):
        assert_within(readings, rng_range=PAIR_BOOTSTRAP_RANGE)


def test_the_uncentred_flip_is_only_fair_with_no_offset_which_is_why_it_was_tempting(pair_pops):
    readings = reading_vs_truth("pair", pair_pops, rejected_uncentred_flip, with_offset=False)
    assert all(abs(read - truth) < 0.04 for truth, read in readings.values()), readings


# ------------------------------------------------------------------------------------------------------ the persisted real files
def test_the_persisted_files_record_instrument_readings_inside_the_stated_tolerances_of_their_own_known_truth_worlds():
    files = sorted(glob.glob(str(ROOT / "data" / "profiles" / "*.minisectors.json")))
    if not files:
        pytest.skip("no persisted profile files")
    checked = 0
    for path in files:
        cal = json.loads(Path(path).read_text(encoding="utf-8"))["calibration"]
        for kind, ld_range in (("pair", PAIR_LAP_DIFFERENCE_RANGE), ("triple", TRIPLE_LAP_DIFFERENCE_RANGE)):
            block = cal[kind]
            if not block["tables"]["run_bootstrap"].get("feasible"):
                continue
            for k, row in block["validation"]["known_truth_bias"]["by_k"].items():
                assert ld_range[0] - 0.01 <= row[mv.LAP_DIFFERENCE] - row["truth"] <= ld_range[1] + 0.01, (path, kind, k, row)
                assert PAIR_BOOTSTRAP_RANGE[0] - 0.01 <= row[mv.BOOTSTRAP] - row["truth"] <= PAIR_BOOTSTRAP_RANGE[1] + 0.01, (path, kind, k, row)
                checked += 1
    assert checked > 0


def test_the_estimates_are_labelled_as_estimates_with_measured_biases_and_never_as_a_guarantee():
    files = sorted(glob.glob(str(ROOT / "data" / "profiles" / "*.minisectors.json")))
    if not files:
        pytest.skip("no persisted profile files")
    for path in files:
        v = json.loads(Path(path).read_text(encoding="utf-8"))["calibration"]["pair"]["validation"]
        assert "not a confidence interval" in v["reading_guide"] and "near or slightly above" in v["reading_guide"] and "not a ceiling" in v["reading_guide"] and "exchangeable" in v["assumes"] and "exchangeable" in v["reading_guide"]
        assert "TARGET" in v["assumes"] and "not a property of real pairs" in v["assumes"] and "cannot see serial correlation" in v["assumes"] and v["target"] == 0.05
        assert set(v["instruments"]) == {mv.LAP_DIFFERENCE, mv.BOOTSTRAP}


def _profiles():
    files = sorted(glob.glob(str(ROOT / "data" / "profiles" / "*.minisectors.json")))
    if not files:
        pytest.skip("no persisted profile files")
    return [(p, json.loads(Path(p).read_text(encoding="utf-8"))) for p in files]


def _derive_script():
    """scripts/ is not a package, so load the tool by path."""
    spec = importlib.util.spec_from_file_location("derive_minisectors", ROOT / "scripts" / "derive_minisectors.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_derive_script_can_report_on_every_persisted_profile():
    """derive_minisectors.py prints the calibration at the END of a ~30-minute derivation, so a key it reads that the
    schema no longer has is invisible until that run tracebacks with its documentation step never reached. It happened:
    the reporting block was still reading calibration.<kind>.feasible / .table / .kmax (now under .tables[primary_solver])
    and a 'window_cross_check' source that never existed in this schema. This exercises that code in a second instead."""
    for path, doc in _profiles():
        _derive_script().report(doc, path, "OK")            # fails the test if it raises


def test_the_derive_script_reports_every_number_the_contract_test_requires(capsys):
    """The report exists to tell the operator which numbers to paste into docs/api_contract.md. If it prints fewer than
    test_the_numbers_the_contract_quotes_are_the_numbers_in_the_persisted_files demands, an operator who follows it to the
    letter still lands a file whose numbers are missing from the contract, and that test then fails on a sound file.
    It did: the report covered 2 of the 5 persisted instruments. Same expression as that test, over the printed text."""
    mod = _derive_script()
    for path, doc in _profiles():
        mod.report(doc, path, "OK")
        printed = capsys.readouterr().out
        for kind, noun in (("pair", "pairs"), ("triple", "triples")):
            kb = doc["calibration"][kind]
            for source in [kb["validation"]] + list(kb["cross_check_validation"].values()):
                for b in source["bins"]:
                    if b[noun]:
                        cell = f"{100 * b['lap_difference_estimate']:.1f}% / {100 * b['bootstrap_estimate']:.1f}%"
                        assert cell in printed, (path, kind, cell)


def test_the_numbers_the_contract_quotes_are_the_numbers_in_the_persisted_files():
    contract = (ROOT / "docs" / "api_contract.md").read_text(encoding="utf-8")
    for path, doc in _profiles():
        for kind, noun in (("pair", "pairs"), ("triple", "triples")):
            kb = doc["calibration"][kind]
            sources = [kb["validation"]["bins"]] + [v["bins"] for v in kb["cross_check_validation"].values()]
            for source in sources:
                for b in source:
                    if b[noun]:
                        assert f"{100 * b['lap_difference_estimate']:.1f}% / {100 * b['bootstrap_estimate']:.1f}%" in contract, (path, kind, b)


def test_the_independent_instruments_say_the_solved_thresholds_do_not_run_above_the_target_on_real_data():
    """The solve is circular (it hits 5% in its own world by definition); THIS is the check that it means anything on real pairs/triples."""
    checked = 0
    for path, doc in _profiles():
        for kind, noun in (("pair", "pairs"), ("triple", "triples")):
            for b in doc["calibration"][kind]["validation"]["bins"]:
                if b[noun] and b[noun] >= 15:
                    assert b["bootstrap_estimate"] <= 0.065, (path, kind, b)           # at most 1.5 points over the 5% target
                    assert b["lap_difference_estimate"] <= 0.06 and b["bootstrap_estimate"] >= 0.005, (path, kind, b)    # and not absurdly strict
                    checked += 1
    assert checked >= 6


def test_no_persisted_file_or_contract_sentence_claims_five_percent_by_construction_for_real_pairs():
    contract = (ROOT / "docs" / "api_contract.md").read_text(encoding="utf-8")
    section = contract[contract.index("## Track map (LIVE)"):contract.index("## Ordering guarantees")]
    assert "by construction" not in section
    for path, doc in _profiles():
        assert "by construction" not in json.dumps(doc["calibration"]).lower(), path


# ------------------------------------------------------------------------------------- the per-circuit bound on the block correction
def test_correction_bound_formula_properties():
    from saif1.analysis.minisector_validation import correction_bound
    assert correction_bound(0.0, 10, 0.0) == pytest.approx(1.0)
    assert correction_bound(0.05, 10, 0.1) < correction_bound(0.10, 10, 0.1) < correction_bound(0.10, 10, 0.3)
    assert correction_bound(0.05, 5, 0.1) < correction_bound(0.05, 11, 0.1)
    assert correction_bound(0.04, 8, 0.056) == pytest.approx((0.04 * 8 + 0.96 * 1.056 / 0.944) ** 0.5)


def _planted_pairs(rng, n_pairs=60, level=0.0, phi=0.0, drift=0.0, n=45):
    from saif1.analysis import minisector_worlds as w
    pops = []
    for _ in range(n_pairs):
        rid = w._partition(rng, n)
        R = rid.max() + 1
        C = np.sqrt(level) * rng.standard_normal((R, 25))[rid] if level else np.zeros((n, 25))
        if drift:
            sl = np.sqrt(3 * drift) * rng.standard_normal((R, 25))
            for j in range(R):
                m = rid == j
                C[m] += sl[j][None, :] * (np.linspace(-1, 1, int(m.sum())) if m.sum() > 1 else np.zeros(1))[:, None]
        noise = w._ar(rng, 25, n, phi).T if phi else rng.standard_normal((n, 25))
        C = C + np.sqrt(1 - level - drift) * noise
        pops.append((C - np.median(C, axis=0), rid))
    return pops


@pytest.mark.parametrize("planted", [0.04, 0.08, 0.12, 0.15, 0.25])
def test_the_level_share_estimator_recovers_a_planted_share(planted):
    """THE ESTIMATOR IS VALIDATED AGAINST PLANTED TRUTH before any output of it is quoted. (The first estimator, a median SSB/SST minus a shuffle
    expectation, read 0.15 as 0.056 and put the real circuits wrongly outside the level-shift regime.)"""
    from saif1.analysis import minisector_validation as mv
    s = mv.stint_structure(_planted_pairs(np.random.default_rng(8), level=planted))
    assert abs(s["level_share"]["estimate"] - planted) < 0.02, (planted, s["level_share"])


def test_the_level_share_estimator_reads_near_zero_when_there_is_no_level_shift():
    from saif1.analysis import minisector_validation as mv
    assert mv.stint_structure(_planted_pairs(np.random.default_rng(9)))["level_share"]["estimate"] < 0.02


@pytest.mark.parametrize("phi", [0.06, 0.14, 0.25])
def test_the_within_run_correlation_estimator_reads_about_four_fifths_of_a_planted_ar_coefficient(phi):
    from saif1.analysis import minisector_validation as mv
    s = mv.stint_structure(_planted_pairs(np.random.default_rng(5), phi=phi))
    assert 0.6 * phi <= s["within_run_lag1"]["excess"] <= 1.0 * phi, (phi, s["within_run_lag1"])


@pytest.mark.parametrize("planted", [0.03, 0.06, 0.10])
def test_the_within_run_drift_estimator_recovers_a_planted_drift_share(planted):
    from saif1.analysis import minisector_validation as mv
    s = mv.stint_structure(_planted_pairs(np.random.default_rng(3), drift=planted))
    assert abs(s["drift_share_excess"] - planted) < 0.02, (planted, s["drift_share_excess"])


def test_the_persisted_bound_is_reproducible_from_its_own_inputs_and_drift_is_not_in_it():
    from saif1.analysis.minisector_validation import correction_bound
    for path, doc in _profiles():
        ds = doc["calibration"]["pair"]["dependence_structure"]
        b = ds["bound"]
        assert b["formula"] == "sqrt(f*R + (1-f)*(1+r)/(1-r))"
        assert b["max_block_over_iid"] == pytest.approx(correction_bound(b["f"], b["R"], b["r"]))
        assert ds["exceeds_bound_by"] == pytest.approx(ds["observed_primary_over_iid"]["median_over_k"] / b["max_block_over_iid"] - 1)
        assert "drift" in ds["drift_note"].lower() and "drift" not in b["formula"]


def test_the_contract_states_each_circuits_bound_and_the_circuit_that_exceeds_it_and_no_detrend_figure():
    contract = (ROOT / "docs" / "api_contract.md").read_text(encoding="utf-8")
    section = contract[contract.index("## Track map (LIVE)"):contract.index("## Ordering guarantees")]
    over = []
    for path, doc in _profiles():
        ds = doc["calibration"]["pair"]["dependence_structure"]
        assert f"{ds['bound']['max_block_over_iid']:.3f}" in section and f"{ds['observed_primary_over_iid']['median_over_k']:.3f}" in section, path
        assert f"{100 * ds['exceeds_bound_by']:+.1f}%" in section, path
        if ds["exceeds_bound_by"] > 0:
            over.append(doc["session"]["event_name"])
    assert "sqrt(f*R + (1-f)*(1+r)/(1-r))" in section and "It is an UPPER bound" in section
    assert (not over) or "exceeds the bound its measured structure allows" in section
    assert "linear trend over the race" not in section and "1.41 to 1.30" not in section        # the detrend figure rests on a tool that misbehaved at another circuit


def test_the_contract_states_the_triple_pair_ratio_ranges_it_computed_from_the_files():
    contract = (ROOT / "docs" / "api_contract.md").read_text(encoding="utf-8")
    docs = [d for _, d in _profiles()]
    for solver in ("iid", "run_bootstrap"):
        vals = []
        for d in docs:
            kb = d["calibration"]
            kmax = min(kb["pair"]["tables"][solver]["kmax"], kb["triple"]["tables"][solver]["kmax"])
            vals += [kb["triple"]["tables"][solver]["table"][str(k)] / kb["pair"]["tables"][solver]["table"][str(k)] for k in range(10, kmax + 1, 4)]
        assert f"{min(vals):.3f}-{max(vals):.3f} (spread {max(vals) - min(vals):.3f})" in contract, solver



# These modules calibrate real sessions (the slowest single test runs about 200 s alone and several times that under load): their own limit, so the default stays a hang backstop.
import pytest as _pytest_for_timeout  # noqa: E402

pytestmark = _pytest_for_timeout.mark.timeout(900)
