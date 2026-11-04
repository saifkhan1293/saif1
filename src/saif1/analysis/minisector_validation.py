"""Validating the minisector thresholds: the realised false-positive rate at each pair's/triple's own common-lap count, and
the instrument's own bias against a world where the answer is KNOWN. Pure numpy.

WHY TWO ESTIMATES AND NO "BRACKET". There is no way to observe the false-positive rate of a real pair directly: it would need
the same laps run by two drivers with no difference between them. So it is ESTIMATED by resampling the pair's own paired lap
differences d (laps x 25 segments), and every such estimate has a bias that has to be measured, not assumed. Two are used:

  lap-difference flip   e = (d_i - d_j) / sqrt(2) for a random pairing of two DIFFERENT laps, then a random sign per lap, then
                        the median. The true offset between the drivers cancels in the differencing, so it does not depend on
                        whether the pair really differs (mu-invariant). Against the known-truth world it reads about 1 point
                        low at 10 laps and drifts to about 2 points high at 30.
  bootstrap             resample whole laps of the pair's centred differences with a random sign, then the median. It reads
                        high, by up to about 3 points.
These are two ESTIMATES with measured biases, not a confidence interval. Measured in a known-truth world (below) the lap-difference
estimate reads about 1 to 2 points BELOW the truth at every lap count, and the bootstrap reads within about 1.5 points of it
(slightly above in a smooth world, close to it with real residuals). The true rate is therefore most likely near or slightly above the
bootstrap figure (the bootstrap is NOT a ceiling) and no lower than the lap-difference one.
Two instruments were REJECTED because they were measured to be wrong, and a test keeps proving it:
  centred sign flip     subtracts the observed median (the very statistic being tested), so its null is too narrow and it
                        reads low (6.4% against a truth of 9.6% at 10 laps).
  uncentred sign flip   treats a real difference between the drivers as noise (a bimodal +/-mu null) and reads 12-17% where
                        the truth is 4-10%.
Both assume laps are exchangeable (symmetric, comparable residuals); they are checks, not guarantees.

THE KNOWN-TRUTH WORLD. Take a long pair's centred paired differences, symmetrise them, and call that the population. A dataset
of k laps is k rows drawn WITH REPLACEMENT (an iid world; plus, optionally, the pair's real offset mu). The TRUTH is how often
|median of k population rows| exceeds the threshold. Each instrument is run on single datasets and compared to it.
DRAWING WITHOUT REPLACEMENT WAS TRIED FIRST AND WAS WRONG: with a population of only 90-160 rows, taking 20-30 of them without
replacement understates the variance of the median (finite-population correction, about 0.85 at k=30), so the 'truth' was too
low at large k and every instrument seemed to drift HIGH there. With a 600-lap population the drift vanishes (lap-difference
about 1 point low, bootstrap about 1 point high, at k = 10 to 30), and with replacement the real-residual worlds agree with it.
tests/test_minisector_validation.py fails if an instrument reads outside its stated tolerance of this truth, and fails when fed
the rejected instruments.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

SQRT2 = float(np.sqrt(2.0))
DRAWS = 300                           # resamples per pair when validating real pairs
POPULATION_MIN_LAPS = 45              # a pair needs this many common laps to serve as a known-truth population
MAX_POPULATIONS = 12
BIAS_KS = (10, 15, 20, 30)
TRUTH_REPS = 200
DATASETS = 8
SEED = 20261106

LAP_DIFFERENCE = "lap_difference_flip"
BOOTSTRAP = "bootstrap_of_residual_laps"
INSTRUMENT_TEXT = {
    LAP_DIFFERENCE: ("Flip the sign of (d_i - d_j)/sqrt(2) for two different laps of the pair: the true difference between the drivers cancels. "
                     "Against the known-truth world it reads about 1 to 2 points BELOW the truth at every lap count from 10 to 30."),
    BOOTSTRAP: ("Resample whole laps of the pair's centred differences with a random sign. Against the known-truth world it reads within about 1.5 "
                "points of the truth (slightly above in a smooth world, close to it with real residuals)."),
}
READING_GUIDE = ("Two estimates with measured biases (see known_truth_bias), not a confidence interval and not a bracket proven to contain the true rate. "
                 "The lap-difference estimate reads low; the bootstrap estimate reads close to the truth. The true rate is most likely near or slightly above the "
                 "bootstrap figure (the bootstrap is not a ceiling) and no lower than the lap-difference one. Both assume laps are exchangeable.")


# ------------------------------------------------------------------------------------------------------------ pair instruments
def pair_lap_difference(D: np.ndarray, thr: float, rng: np.random.Generator, draws: int = DRAWS) -> float:
    k = len(D)
    sg = rng.choice([-1.0, 1.0], size=(draws, k, 1))
    perm = np.argsort(rng.random((draws, k)), axis=1)
    E = (D[None] - D[perm]) / SQRT2
    return float((np.abs(np.median(sg * E, axis=1)) > thr).mean())


def pair_bootstrap(D: np.ndarray, thr: float, rng: np.random.Generator, draws: int = DRAWS) -> float:
    k = len(D)
    C = D - np.median(D, axis=0)
    idx = rng.integers(0, k, size=(draws, k))
    return float((np.abs(np.median(C[idx] * rng.choice([-1.0, 1.0], size=(draws, k, 1)), axis=1)) > thr).mean())


# ---------------------------------------------------------------------------------------------------------- triple instruments
def _top2(medians: np.ndarray) -> np.ndarray:
    s = np.sort(medians, axis=0)
    return s[1] - s[0]


def triple_lap_difference(X: np.ndarray, thr: float, rng: np.random.Generator, draws: int = DRAWS) -> float:
    """X: 3 x k x 25. Each draw pairs the laps with another random lap (the same pairing for all three drivers, which keeps the
    lap-wise correlation between them) and flips one sign per lap."""
    k = X.shape[1]
    hit = 0.0
    for _ in range(draws):
        p = rng.permutation(k)
        Z = (X - X[:, p, :]) / SQRT2 * rng.choice([-1.0, 1.0], size=(1, k, 1))
        hit += float((_top2(np.median(Z, axis=1)) > thr).mean())
    return hit / draws


def triple_bootstrap(X: np.ndarray, thr: float, rng: np.random.Generator, draws: int = DRAWS) -> float:
    k = X.shape[1]
    Xc = X - np.median(X, axis=1, keepdims=True)
    hit = 0.0
    for _ in range(draws):
        idx = rng.integers(0, k, size=k)
        hit += float((_top2(np.median(Xc[:, idx, :] * rng.choice([-1.0, 1.0], size=(1, k, 1)), axis=1)) > thr).mean())
    return hit / draws


# --------------------------------------------------------------------------------------------------------------- real pairs
def _bin_index(k: int, bins) -> int:
    return next(i for i, (lo, hi) in enumerate(bins) if lo <= k <= hi)


def pair_rates(per_driver, threshold_fn, bins, kmax: int, held_threshold_fn=None) -> dict:
    """Estimated rates over the session's real pairs by common-lap bin, plus the pairs beyond the largest lap count a null
    could be built for (with the extension, and held at the table's last value). `per_driver`: driver -> {lap: 25 durations}."""
    rng = np.random.default_rng(SEED)
    rows = []
    for a, b in combinations(sorted(per_driver), 2):
        common = sorted(set(per_driver[a]) & set(per_driver[b]))
        k = len(common)
        thr = threshold_fn(k)
        if thr is None:
            continue
        D = np.array([per_driver[a][lap] - per_driver[b][lap] for lap in common])
        held = held_threshold_fn(k) if (held_threshold_fn and k > kmax) else None
        rows.append((k, pair_lap_difference(D, thr, rng), pair_bootstrap(D, thr, rng),
                     None if held is None else (pair_lap_difference(D, held, rng), pair_bootstrap(D, held, rng))))
    return {"bins": _summarise(rows, bins, "pairs"), "beyond_kmax": _beyond(rows, kmax)}


def triple_rates(per_driver, threshold_fn, bins, max_triples: int = 300) -> dict:
    rng = np.random.default_rng(SEED + 1)
    triples = list(combinations(sorted(per_driver), 3))
    rows = []
    for tr in triples[::max(1, len(triples) // max_triples)]:
        common = sorted(set.intersection(*(set(per_driver[d]) for d in tr)))
        k = len(common)
        thr = threshold_fn(k)
        if thr is None:
            continue
        X = np.array([[per_driver[d][lap] for lap in common] for d in tr])
        rows.append((k, triple_lap_difference(X, thr, rng, 100), triple_bootstrap(X, thr, rng, 100), None))
    return {"bins": _summarise(rows, bins, "triples")}


def _summarise(rows, bins, noun) -> list[dict]:
    out = []
    for i, (lo, hi) in enumerate(bins):
        sel = [r for r in rows if _bin_index(r[0], bins) == i]
        out.append({"common_laps_from": lo, "common_laps_to": (hi if hi < 10_000 else None), noun: len(sel),
                    "lap_difference_estimate": float(np.mean([r[1] for r in sel])) if sel else None,
                    "bootstrap_estimate": float(np.mean([r[2] for r in sel])) if sel else None})
    return out


def _beyond(rows, kmax: int) -> dict:
    sel = [r for r in rows if r[0] > kmax]
    held = [r for r in sel if r[3] is not None]
    mean = lambda xs: float(np.mean(xs)) if xs else None
    return {"pairs": len(sel), "extension": {"lap_difference_estimate": mean([r[1] for r in sel]), "bootstrap_estimate": mean([r[2] for r in sel])},
            "held_at_table_end": {"lap_difference_estimate": mean([r[3][0] for r in held]), "bootstrap_estimate": mean([r[3][1] for r in held])}}


# ----------------------------------------------------------------------------------------------------------- known truth world
def pair_populations(per_driver, min_laps: int = POPULATION_MIN_LAPS, limit: int = MAX_POPULATIONS):
    """(centred rows, offset mu) for the first `limit` pairs with at least `min_laps` common laps, in a fixed order."""
    out = []
    for a, b in combinations(sorted(per_driver), 2):
        common = sorted(set(per_driver[a]) & set(per_driver[b]))
        if len(common) >= min_laps:
            D = np.array([per_driver[a][lap] - per_driver[b][lap] for lap in common])
            out.append((D - np.median(D, axis=0), np.median(D, axis=0)))
        if len(out) >= limit:
            break
    return out


def triple_populations(per_driver, min_laps: int = POPULATION_MIN_LAPS, limit: int = MAX_POPULATIONS):
    out = []
    for tr in combinations(sorted(per_driver), 3):
        common = sorted(set.intersection(*(set(per_driver[d]) for d in tr)))
        if len(common) >= min_laps:
            X = np.array([[per_driver[d][lap] for lap in common] for d in tr])
            out.append((X - np.median(X, axis=1, keepdims=True), np.median(X, axis=1, keepdims=True)))
        if len(out) >= limit:
            break
    return out


def known_truth(kind: str, populations, k: int, thr: float, instruments: dict, seed: int = SEED, with_offset: bool = True,
                truth_reps: int = TRUTH_REPS, datasets: int = DATASETS, draws: int = 100, replace: bool = True) -> dict:
    """Truth and instrument readings, averaged over the populations. `instruments`: name -> f(data, thr, rng, draws) -> rate, where
    data is k x 25 (pair) or 3 x k x 25 (triple). Returns {"truth": ..., name: ...}."""
    rng = np.random.default_rng(seed)
    truths, reads = [], {name: [] for name in instruments}
    for e, mu in populations:
        if kind == "pair":
            pop = np.concatenate([e, -e])                                   # symmetrised population of rows
            n = len(pop)
            sample = lambda: pop[rng.choice(n, k, replace=replace)]
            stat = lambda S: (np.abs(np.median(S, axis=0)) > thr).mean()
        else:
            n = e.shape[1]
            sample = lambda: e[:, rng.choice(n, k, replace=replace), :] * rng.choice([-1.0, 1.0], size=(1, k, 1))
            stat = lambda S: (_top2(np.median(S, axis=1)) > thr).mean()
        truths.append(np.mean([stat(sample()) for _ in range(truth_reps)]))
        per = {name: [] for name in instruments}
        for _ in range(datasets):
            data = sample()
            if with_offset:
                data = data + mu                                            # the real offset between the drivers is present
            for name, fn in instruments.items():
                per[name].append(fn(data, thr, rng, draws))
        for name in instruments:
            reads[name].append(np.mean(per[name]))
    return {"truth": float(np.mean(truths)), **{name: float(np.mean(v)) for name, v in reads.items()}}


def instrument_bias_table(per_driver, pair_threshold_fn, triple_threshold_fn, ks=BIAS_KS) -> dict:
    """How the two estimates read against the truth in a world built from THIS session's own long pairs/triples (None if the
    session has too few long pairs for a population)."""
    out = {"min_population_laps": POPULATION_MIN_LAPS}
    pops = pair_populations(per_driver)
    out["pair_populations"] = len(pops)
    out["pairs_by_k"] = {}
    if len(pops) >= 3:
        for k in ks:
            thr = pair_threshold_fn(k)
            if thr is not None:
                out["pairs_by_k"][str(k)] = known_truth("pair", pops, k, thr, {LAP_DIFFERENCE: pair_lap_difference, BOOTSTRAP: pair_bootstrap})
    tpops = triple_populations(per_driver)
    out["triple_populations"] = len(tpops)
    out["triples_by_k"] = {}
    if len(tpops) >= 3:
        for k in ks:
            thr = triple_threshold_fn(k)
            if thr is not None:
                out["triples_by_k"][str(k)] = known_truth("triple", tpops, k, thr, {LAP_DIFFERENCE: triple_lap_difference, BOOTSTRAP: triple_bootstrap})
    return out
