"""Known-truth WORLDS with serial structure built in (analysis/minisector_worlds.py): does a resampling threshold recover the right threshold?

The generator is an AR / stint-level / hybrid process, NOT a resampling scheme, so the check is not circular. Stated tolerances:
  * in every AR world and every HYBRID world (the measured mixture, and one per measured circuit) the rule-chosen block-bootstrap threshold must have a
    TRUE rate between 3.0% and 7.5% (target 5%; the centred bootstrap of a median is itself slightly conservative, so low readings are expected);
  * in the worlds with serial structure the iid-solved threshold must read at least 1 point HIGHER than the block one (the correction exists);
  * the pure LEVEL-SHIFT world is a CHARACTERISATION case: fixed-length blocks cannot correct a level that persists for a whole stint-run, and the
    numbers asserted below are the measured failure (block 10-17%, iid 15-22%, run bootstrap 5.5-11%). It is NOT a tolerance case. If a future
    change moves them, this test fails and the contract's named failure mode has to be revisited.
"""

from __future__ import annotations

import pytest

from saif1.analysis import minisector_worlds as w

TOLERANCE = (0.030, 0.075)
TOLERANT_WORLDS = {**{k: v for k, v in w.WORLDS.items() if k != "level_shift_15"}, **{f"circuit_{k}": v for k, v in w.CIRCUIT_HYBRIDS.items()}}
STRONG_SERIAL_WORLDS = ["ar_0.35", "hybrid_measured", "circuit_monaco", "circuit_mexico"]     # the correction must show
WEAK_SERIAL_WORLDS = [k for k in TOLERANT_WORLDS if k not in STRONG_SERIAL_WORLDS]       # little structure: the block threshold must at least not be looser than iid


@pytest.fixture(scope="module")
def results():
    return {name: w.compare_schemes(world, seed=5 + i, pairs=300, truth=6000) for i, (name, world) in enumerate({**TOLERANT_WORLDS, "level_shift_15": w.WORLDS["level_shift_15"]}.items())}


@pytest.mark.parametrize("name", list(TOLERANT_WORLDS))
def test_the_block_bootstrap_threshold_realises_about_five_percent_in_worlds_with_the_measured_kinds_of_serial_structure(results, name):
    rate = results[name]["block_bootstrap"][1]
    assert TOLERANCE[0] <= rate <= TOLERANCE[1], f"{name}: true rate {100 * rate:.1f}% outside {100 * TOLERANCE[0]:.0f}-{100 * TOLERANCE[1]:.0f}%"


@pytest.mark.parametrize("name", STRONG_SERIAL_WORLDS)
def test_the_iid_threshold_is_too_permissive_where_there_is_serial_structure_and_blocks_correct_it(results, name):
    iid, block = results[name]["iid"][1], results[name]["block_bootstrap"][1]
    assert iid >= block + 0.01, f"{name}: iid {100 * iid:.1f}% vs block {100 * block:.1f}%"


@pytest.mark.parametrize("name", WEAK_SERIAL_WORLDS)
def test_with_little_serial_structure_the_block_threshold_is_not_looser_than_the_iid_one(results, name):
    iid, block = results[name]["iid"][1], results[name]["block_bootstrap"][1]
    assert block <= iid + 0.01, f"{name}: iid {100 * iid:.1f}% vs block {100 * block:.1f}%"


def test_the_rule_picks_a_block_length_near_the_generators_run_length(results):
    assert all(5 <= r["L"] <= 15 for r in results.values()), {k: r["L"] for k, r in results.items()}      # the generator's median run is 8-11 laps


def test_CHARACTERISATION_pure_level_shifts_beat_fixed_blocks_and_only_the_run_bootstrap_helps(results):
    r = results["level_shift_15"]
    assert 0.10 <= r["block_bootstrap"][1] <= 0.17, r        # the known failure mode: blocks read 10-17% where the target is 5%
    assert 0.15 <= r["iid"][1] <= 0.22, r
    assert 0.055 <= r["run_bootstrap"][1] <= 0.11, r         # resampling whole runs is the scheme that works here, and it is not allowed to use stint labels in the product
    assert r["block_bootstrap"][1] > TOLERANCE[1]            # i.e. this world is genuinely OUTSIDE the tolerance, which is why it is not a tolerance case


def test_the_measured_circuit_structure_is_inside_the_tolerance_worlds_not_the_failure_world():
    shares = {k: v["level"] for k, v in w.CIRCUIT_HYBRIDS.items()}
    assert max(shares.values()) <= 0.08 and w.WORLDS["level_shift_15"]["level"] >= 1.8 * max(shares.values())
