"""Known-truth WORLDS with serial structure built in by a GENERATOR THAT IS NOT A RESAMPLING SCHEME - the only way to ask, without circularity,
whether a resampling threshold (iid laps, blocks of laps, whole stint-runs) recovers the right threshold when the dependence is as measured.

A world generates many independent series of n paired per-lap differences (one segment, unit variance, heavy-tailed innovations) together with
the stint-run partition each series has. A threshold is SOLVED from one realisation per pair (pooled over pairs, centred on the series' own median,
the way the shipped solve works) and its TRUE rate is then measured on fresh series from the same generator. What it can and cannot show:
it shows that the PROCEDURE recovers the threshold when the dependence is of the stated form; it cannot show that real laps are that process.

THE FAMILIES (their parameters come from the measurement of four circuits; see docs/api_contract.md):
  ar              AR(1) with innovation heavy tails: short memory only.
  level           a level per stint-run (random, from the empirical run-length distribution) plus independent noise: the shift persists for a whole run.
  hybrid          level per run + a random linear drift within each run + AR(1) noise: the measured mixture (level 4-8%, drift 3-8%, within-run lag-1 0.05-0.14).
THE PURE LEVEL-SHIFT WORLD IS A CHARACTERISATION CASE, NOT A TOLERANCE CASE: block resampling of fixed length cannot correct a level that persists
for a whole run (it reads 13-15% where the target is 5%), and a stint-run bootstrap can. IT IS NOT A REMOTE STRESS CASE: with a validated estimator the
real level share is 0.155 (China), 0.144 (Monaco), 0.119 (United States) and 0.077 (Mexico City), so three of four circuits sit near its 0.15. An earlier
estimator read 2-3 times too low and wrongly put the real data outside it; the corrected per-circuit worlds below fail the block tolerance for the same reason.
"""

from __future__ import annotations

import numpy as np

from saif1.analysis import minisector_validation as mv

N = 45                                                       # a typical number of common laps of a pair
RUN_LENGTHS = (4, 6, 8, 11, 14, 20, 28)                      # the empirical run lengths are 3-30 laps with a median of 8-11

WORLDS = {
    "ar_0.20": {"family": "ar", "phi": 0.20},                # whole-series lag-1 about 0.18
    "ar_0.35": {"family": "ar", "phi": 0.35},                # lag-1 about 0.31: above every circuit measured
    "hybrid_measured": {"family": "hybrid", "level": 0.06, "drift": 0.06, "phi": 0.12},
    "level_shift_15": {"family": "level", "level": 0.15},    # CHARACTERISATION: 2-4 times the measured level-shift excess
}
# variance shares measured per circuit with VALIDATED estimators: level = variance-components share of a level shared by a whole stint-run; drift = within-run
# linear-drift excess; phi = the measured within-run lag-1 excess divided by 0.8, the recovery factor measured on planted AR worlds
CIRCUIT_HYBRIDS = {
    "china": {"family": "hybrid", "level": 0.155, "drift": 0.035, "phi": 0.070},
    "monaco": {"family": "hybrid", "level": 0.144, "drift": 0.056, "phi": 0.166},
    "united_states": {"family": "hybrid", "level": 0.119, "drift": 0.028, "phi": 0.075},
    "mexico": {"family": "hybrid", "level": 0.077, "drift": 0.086, "phi": 0.169},
}


def _t_noise(rng: np.random.Generator, size, df: int = 5) -> np.ndarray:
    return rng.standard_t(df, size=size) / np.sqrt(df / (df - 2))


def _ar(rng: np.random.Generator, size: int, n: int, phi: float) -> np.ndarray:
    e = np.zeros((size, n))
    e[:, 0] = _t_noise(rng, size)
    for t in range(1, n):
        e[:, t] = phi * e[:, t - 1] + np.sqrt(1 - phi ** 2) * _t_noise(rng, size)
    return e


def _partition(rng: np.random.Generator, n: int) -> np.ndarray:
    lens = []
    while sum(lens) < n:
        lens.append(int(rng.choice(RUN_LENGTHS)))
    return np.repeat(np.arange(len(lens)), lens)[:n]


def generate(world: dict, size: int, rng: np.random.Generator, n: int = N):
    """(series, run ids): `size` independent series of n values each, and for each the stint-run partition it was generated with."""
    rids = [_partition(rng, n) for _ in range(size)]
    fam = world["family"]
    if fam == "ar":
        return _ar(rng, size, n, world["phi"]), rids
    level, drift, phi = world.get("level", 0.0), world.get("drift", 0.0), world.get("phi", 0.0)
    x = np.zeros((size, n))
    for i, r in enumerate(rids):
        R = r.max() + 1
        lv = np.sqrt(level) * rng.standard_normal(R)
        sl = np.sqrt(3.0 * drift) * rng.standard_normal(R)                    # a linear ramp on [-1, 1] has variance 1/3
        for j in range(R):
            m = r == j
            tt = np.linspace(-1.0, 1.0, int(m.sum())) if m.sum() > 1 else np.zeros(1)
            x[i, m] = lv[j] + sl[j] * tt
    base = 1.0 - level - drift
    noise = _ar(rng, size, n, phi) if phi else _t_noise(rng, (size, n))
    return x + np.sqrt(base) * noise, rids


def solve(x: np.ndarray, rids: list, scheme: str, L: int, rng: np.random.Generator, draws: int = 100) -> float:
    """The threshold solved from ONE realisation per series, pooled: the p95 of |median of an n-lap resample| of the series centred on its own median.
    Schemes: iid, block_bootstrap (circular blocks of L), run_bootstrap (whole stint-runs), run_aligned (blocks starting at a run boundary, lengths from the pooled
    run-length distribution of the realisations)."""
    n = x.shape[1]
    pool = mv.run_length_pool([(s, r) for s, r in zip(x, rids)]) if scheme == "run_aligned" else None
    vals = []
    for s, r in zip(x - np.median(x, axis=1, keepdims=True), rids):
        if scheme == "run_bootstrap":
            idx = mv._run_indices(r, n, rng, draws)
        elif scheme == "run_aligned":
            idx = mv._aligned_indices(n, n, rng, draws, pool, mv._boundaries(r))
        else:
            idx = mv._indices_c(n, n, rng, draws, 1 if scheme == "iid" else L)
        vals.append(np.abs(np.median(s[idx], axis=1)))
    return float(np.percentile(np.concatenate(vals), 95))


def true_rate(world: dict, threshold: float, rng: np.random.Generator, size: int = 8000, n: int = N) -> float:
    """How often a fresh series of the world has |median| above the threshold: the TRUE rate of that threshold in this world."""
    series, _ = generate(world, size, rng, n)
    return float((np.abs(np.median(series, axis=1)) > threshold).mean())


def block_length_for(x: np.ndarray, rids: list) -> int:
    """The shipped block-length rule applied to a world's own realisations (each series is one 'pair' with one segment)."""
    pops_runs = [(s[:, None], r) for s, r in zip(x - np.median(x, axis=1, keepdims=True), rids)]
    return mv.select_block_length(pops_runs, "pair")["L"]


def compare_schemes(world: dict, seed: int, pairs: int = 400, truth: int = 8000) -> dict:
    """{scheme: (threshold, true rate)} for iid, the rule's block length, the run bootstrap and the run-aligned blocks; plus the rule's L."""
    rng = np.random.default_rng(seed)
    x, rids = generate(world, pairs, rng)
    L = block_length_for(x, rids)
    out = {"L": L}
    for scheme in ("iid", "block_bootstrap", "run_bootstrap", "run_aligned"):
        T = solve(x, rids, scheme, L, rng)
        out[scheme] = (T, true_rate(world, T, np.random.default_rng(seed + 1), truth))
    return out
