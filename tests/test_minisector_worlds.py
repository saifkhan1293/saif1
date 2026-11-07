"""Known-truth WORLDS with serial structure built in (analysis/minisector_worlds.py): what is the TRUE rate of each resampling scheme's threshold?

The generator is an AR / stint-level / hybrid process, NOT a resampling scheme, so the check is not circular. Each world is run on two seeds (300 pairs of 45 laps,
5,000 fresh series) and the MEAN true rate is asserted; the seven-seed numbers behind the shipped decision are in the contract.

THE PRIMARY (run_bootstrap) was chosen by a rule fixed in advance: adopt run_aligned iff its per-world mean over seven worlds and seven seeds is <= 7.5% everywhere.
It FAILED, on the pure level-shift world (mean 8.3%), so the pooled run bootstrap is the primary and its over-target range is DISCLOSED. The tests therefore say:
  * TOLERANCE cases (3.0-7.5% for the primary): the AR worlds and the Mexico City hybrid, where it holds;
  * CHARACTERISATION cases: the primary reads 6.5-10% in the China, Monaco and United States hybrids and the level-shift world - asserted so a change cannot go
    unnoticed, and so the contract's disclosed over-claim is a tested number;
  * the schemes it replaced are asserted to be WORSE where they matter (iid and fixed blocks read 9-20% there), and run_aligned, the closer-to-target alternative that
    is persisted as a cross-check, is asserted to read lower than the primary in those worlds.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from saif1.analysis import minisector_worlds as w

SEEDS = (5, 6)
TOLERANCE = (0.030, 0.075)
CIRCUITS = {f"circuit_{k}": v for k, v in w.CIRCUIT_HYBRIDS.items()}
ALL_WORLDS = {"ar_0.20": w.WORLDS["ar_0.20"], "ar_0.35": w.WORLDS["ar_0.35"], **CIRCUITS, "level_shift_15": w.WORLDS["level_shift_15"]}
TOLERANCE_WORLDS = ["ar_0.20", "ar_0.35", "circuit_mexico"]
OVERCLAIM_WORLDS = ["circuit_china", "circuit_monaco", "circuit_united_states", "level_shift_15"]


@pytest.fixture(scope="module")
def means():
    out = {}
    for i, (name, world) in enumerate(ALL_WORLDS.items()):
        runs = [w.compare_schemes(world, seed=100 * i + s, pairs=300, truth=5000) for s in SEEDS]
        out[name] = {"L": [r["L"] for r in runs], **{sch: float(np.mean([r[sch][1] for r in runs])) for sch in ("iid", "block_bootstrap", "run_bootstrap", "run_aligned")}}
    return out


@pytest.mark.parametrize("name", TOLERANCE_WORLDS)
def test_the_primary_realises_within_the_stated_upper_bound_where_the_structure_is_AR_or_Mexico_like(means, name):
    rate = means[name]["run_bootstrap"]
    assert TOLERANCE[0] <= rate <= TOLERANCE[1], f"{name}: mean true rate {100 * rate:.1f}% outside {100 * TOLERANCE[0]:.0f}-{100 * TOLERANCE[1]:.1f}%"


@pytest.mark.parametrize("name", OVERCLAIM_WORLDS)
def test_CHARACTERISATION_the_primary_over_claims_in_the_level_heavy_worlds_by_a_disclosed_amount(means, name):
    """The disclosed failure: the pooled run bootstrap reads about 8% where the target is 5%. If this moves, the contract's disclosure has to be revisited."""
    r = means[name]
    assert 0.065 <= r["run_bootstrap"] <= 0.10, f"{name}: {100 * r['run_bootstrap']:.1f}%"
    assert r["iid"] >= r["run_bootstrap"] + 0.05, f"{name}: iid {100 * r['iid']:.1f}% should be far worse"
    assert r["block_bootstrap"] >= r["run_bootstrap"] + 0.015, f"{name}: fixed blocks {100 * r['block_bootstrap']:.1f}% should be worse than the primary"


@pytest.mark.parametrize("name", ["circuit_china", "circuit_monaco", "circuit_united_states"])
def test_run_aligned_reads_lower_than_the_primary_at_the_three_realistic_hybrids(means, name):
    """The persisted cross-check: closer to the target at the three realistic hybrids."""
    r = means[name]
    assert r["run_aligned"] < r["run_bootstrap"] + 0.005, f"{name}: aligned {100 * r['run_aligned']:.1f}% vs primary {100 * r['run_bootstrap']:.1f}%"
    assert 0.04 <= r["run_aligned"] <= 0.075


def test_run_aligned_fails_the_pre_registered_rule_in_the_pure_level_shift_world(means):
    """Why it was not adopted: above 7.5% in the pure level-shift world (7-seed mean 8.3%; the 2-seed value here is noisier, and there it reads no better than the primary)."""
    assert means["level_shift_15"]["run_aligned"] > TOLERANCE[1]


@pytest.mark.parametrize("name", ["ar_0.35", "circuit_monaco", "circuit_mexico"])
def test_the_iid_threshold_is_too_permissive_where_there_is_serial_structure(means, name):
    assert means[name]["iid"] >= means[name]["run_bootstrap"] + 0.01


def test_the_block_length_rule_picks_a_length_near_the_generators_run_length(means):
    assert all(5 <= L <= 15 for r in means.values() for L in r["L"]), {k: r["L"] for k, r in means.items()}


def test_the_circuit_worlds_use_the_validated_measured_level_shares_of_the_persisted_files():
    """The worlds are built from the persisted measurement; the stress level-shift world is NOT remote from the real circuits (0.077-0.155 against 0.15)."""
    import glob
    files = sorted(glob.glob(str(Path(__file__).resolve().parents[1] / "data" / "profiles" / "*.minisectors.json")))
    if not files:
        pytest.skip("no persisted profile files")
    names = {"Chinese Grand Prix": "china", "Monaco Grand Prix": "monaco", "United States Grand Prix": "united_states", "Mexico City Grand Prix": "mexico"}
    for path in files:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        key = names[doc["session"]["event_name"]]
        measured = doc["calibration"]["pair"]["dependence_structure"]["level_share"]["estimate"]
        assert abs(w.CIRCUIT_HYBRIDS[key]["level"] - measured) < 0.01, (key, measured)
    levels = [v["level"] for v in w.CIRCUIT_HYBRIDS.values()]
    assert max(levels) / w.WORLDS["level_shift_15"]["level"] < 1.2 and min(levels) / w.WORLDS["level_shift_15"]["level"] > 0.4



# These modules calibrate real sessions (the slowest single test runs about 200 s alone and several times that under load): their own limit, so the default stays a hang backstop.
import pytest as _pytest_for_timeout  # noqa: E402

pytestmark = _pytest_for_timeout.mark.timeout(900)
