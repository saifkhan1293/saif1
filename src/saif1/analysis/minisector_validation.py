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

THE KNOWN-TRUTH WORLD. Take a pair's centred paired differences AS THEY ARE (skew kept: symmetry is an assumption of the sign-flip
instrument, not of the world) and call that the population. A dataset of k laps is k rows drawn WITH REPLACEMENT (an iid world;
plus, optionally, the pair's real offset mu). The TRUTH is how often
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
                truth_reps: int = TRUTH_REPS, datasets: int = DATASETS, draws: int = 100, replace: bool = True, symmetrise: bool = False) -> dict:
    """Truth and instrument readings, averaged over the populations. `instruments`: name -> f(data, thr, rng, draws) -> rate, where
    data is k x 25 (pair) or 3 x k x 25 (triple). Returns {"truth": ..., name: ...}."""
    rng = np.random.default_rng(seed)
    truths, reads = [], {name: [] for name in instruments}
    for e, mu in populations:
        if kind == "pair":
            pop = np.concatenate([e, -e]) if symmetrise else e              # raw centred residual rows (skew kept) unless asked
            n = len(pop)
            sample = lambda: pop[rng.choice(n, k, replace=replace)]
            stat = lambda S: (np.abs(np.median(S, axis=0)) > thr).mean()
        else:
            n = e.shape[1]
            sample = lambda: (e[:, rng.choice(n, k, replace=replace), :] * (rng.choice([-1.0, 1.0], size=(1, k, 1)) if symmetrise else 1.0))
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


# ------------------------------------------------------------------------------------------------------- the SOLVED thresholds
SOLVE_MIN_LAPS = 30                   # a pair/triple needs this many common laps to be a population of the session's world
SOLVE_DRAWS = 100                     # iid datasets per population and k
SOLVE_MAX_TRIPLES = 250
SOLVE_SEED = 20261107
SOLVE_WORLD = ("iid draws, with replacement, of whole laps from the RAW centred paired-lap residual rows of the session's own pairs "
               "(or triples) with at least 30 common laps; no symmetrisation (skew is a property of the data) and no serial correlation")


def raw_pair_populations(per_driver, min_laps: int = SOLVE_MIN_LAPS) -> list:
    """Centred paired-lap rows (laps x 25) of every pair with at least `min_laps` common laps, in a fixed order."""
    out = []
    for a, b in combinations(sorted(per_driver), 2):
        common = sorted(set(per_driver[a]) & set(per_driver[b]))
        if len(common) >= min_laps:
            D = np.array([per_driver[a][lap] - per_driver[b][lap] for lap in common])
            out.append(D - np.median(D, axis=0))
    return out


def raw_triple_populations(per_driver, min_laps: int = SOLVE_MIN_LAPS, cap: int = SOLVE_MAX_TRIPLES) -> list:
    """Per-driver-centred lap rows (3 x laps x 25) of triples with at least `min_laps` common laps: a deterministic stride through the
    triples, at most `cap` of them."""
    triples = list(combinations(sorted(per_driver), 3))
    out = []
    for tr in triples[::max(1, len(triples) // (cap * 3))]:
        common = sorted(set.intersection(*(set(per_driver[d]) for d in tr)))
        if len(common) >= min_laps:
            X = np.array([[per_driver[d][lap] for lap in common] for d in tr])
            out.append(X - np.median(X, axis=1, keepdims=True))
        if len(out) >= cap:
            break
    return out


def _indices(n: int, k: int, rng: np.random.Generator, draws: int, block: int) -> np.ndarray:
    if block <= 1:
        return rng.integers(0, n, size=(draws, k))
    nb = -(-k // block)                                                # moving blocks of consecutive laps (MEASUREMENT only)
    starts = rng.integers(0, max(n - block + 1, 1), size=(draws, nb))
    return ((starts[:, :, None] + np.arange(block)[None, None, :]).reshape(draws, -1)[:, :k]) % n


def _stat_pair(C: np.ndarray, k: int, rng: np.random.Generator, draws: int, block: int = 1, symmetrise: bool = False) -> np.ndarray:
    rows = C[_indices(len(C), k, rng, draws, block)]
    if symmetrise:                                                     # a random sign per drawn lap (MEASUREMENT only)
        rows = rows * rng.choice([-1.0, 1.0], size=(draws, k, 1))
    return np.abs(np.median(rows, axis=1)).ravel()


def _stat_triple(X: np.ndarray, k: int, rng: np.random.Generator, draws: int, block: int = 1, symmetrise: bool = False) -> np.ndarray:
    idx = _indices(X.shape[1], k, rng, draws, block)
    rows = X[:, idx, :]                                                # 3 x draws x k x 25
    if symmetrise:                                                     # one random sign per drawn lap, shared by the three drivers (MEASUREMENT only)
        rows = rows * rng.choice([-1.0, 1.0], size=(1, draws, k, 1))
    med = np.median(rows, axis=2)                                      # 3 x draws x 25
    s = np.sort(med, axis=0)
    return (s[1] - s[0]).ravel()


def solve_threshold(populations, kind: str, k: int, rng: np.random.Generator, draws: int = SOLVE_DRAWS, block: int = 1, symmetrise: bool = False) -> float:
    """The T whose rate in the known-truth world is 5%: the pooled p95 of the method's statistic over iid k-lap datasets drawn from every
    population. `block` > 1 and `symmetrise` are for MEASURING the effect of serial correlation and of symmetry only; the shipped
    threshold uses block = 1 and no symmetrisation."""
    fn = _stat_pair if kind == "pair" else _stat_triple
    return float(np.percentile(np.concatenate([fn(p, k, rng, draws, block, symmetrise) for p in populations]), 95))


def _fit_extension(table: dict):
    ks = np.array(sorted(table), dtype=float)
    if len(ks) < 3:
        return None
    y = np.array([table[int(k)] ** 2 for k in ks])
    (a, c), *_ = np.linalg.lstsq(np.c_[1.0 / ks, np.ones_like(ks)], y, rcond=None)
    if c < 0:
        c = 0.0
        a = float(np.sum(y / ks) / np.sum(1.0 / ks ** 2))
    if not a > 0:
        return None
    fit = np.sqrt(a / ks + c)
    return {"form": "sqrt(a/k + c)", "a": float(a), "c": float(c), "fitted_over": [int(ks.min()), int(ks.max())],
            "max_relative_error": float(np.max(np.abs(fit - np.sqrt(y)) / np.maximum(np.sqrt(y), 1e-12)))}


def lag1_autocorrelation(populations, kind: str) -> dict:
    """Lag-1 autocorrelation of the paired per-lap differences (laps in order), per segment, over the populations: the serial
    correlation the iid world discards. The EXCESS over a shuffled-lap null is the figure to quote: the raw median reads about 0.03 low because the sample
    autocorrelation of n laps is biased by roughly -1/n (validated on planted AR(1): the excess recovers 0.096 / 0.180 / 0.328 for 0.10 / 0.20 / 0.35)."""
    rng = np.random.default_rng(STRUCT_SEED + 2)
    vals, null = [], []
    for p in populations:
        for C in ([p] if kind == "pair" else [p[i] for i in range(3)]):
            for store, X in ((vals, C), (null, C[rng.permutation(len(C))])):
                a, b = X[:-1], X[1:]
                a, b = a - a.mean(axis=0), b - b.mean(axis=0)
                denom = np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
                ok = denom > 0
                store.append((a * b).sum(axis=0)[ok] / denom[ok])
    if not vals:
        return {"median": None}
    v, nv = np.concatenate(vals), np.concatenate(null)
    raw, excess = float(np.median(v)), float(np.median(v) - np.median(nv))
    return {"median": raw, "shuffled_null_median": float(np.median(nv)), "excess": excess, "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)), "values": int(v.size),
            "variance_inflation_of_a_mean": float((1 + excess) / (1 - excess)) if excess < 1 else None,
            "direction": ("positive: laps carry less independent information than counted, so an iid threshold is too permissive" if excess > 0 else "not positive")}


def solved_table(per_driver, kind: str) -> dict:
    """The session's solved thresholds for k = 10 .. the longest common-lap count among its populations, with the fitted extension
    form, the serial-correlation measurement and the world's description. Deterministic (fixed seed)."""
    pops = raw_pair_populations(per_driver) if kind == "pair" else raw_triple_populations(per_driver)
    if len(pops) < 5:
        return {"feasible": False, "populations": len(pops), "min_population_laps": SOLVE_MIN_LAPS}
    kmax = max(len(p) if kind == "pair" else p.shape[1] for p in pops)
    rng = np.random.default_rng(SOLVE_SEED + (0 if kind == "pair" else 1))
    table = {k: solve_threshold(pops, kind, k, rng) for k in range(10, kmax + 1)}
    return {"feasible": True, "world": SOLVE_WORLD, "target": 0.05, "populations": len(pops), "min_population_laps": SOLVE_MIN_LAPS, "draws": SOLVE_DRAWS,
            "kmax": kmax, "table": {str(k): table[k] for k in sorted(table)}, "extension": _fit_extension(table),
            "autocorrelation": lag1_autocorrelation(pops, kind)}


# ----------------------------------------------------------------------------------------- BLOCK-BOOTSTRAP solver (method 1.3.0)
# The iid solve above resamples laps one at a time and so discards the serial structure of real lap sequences. The primary solve
# resamples CIRCULAR BLOCKS of consecutive common laps of fixed length L (the pair's common-lap order is the series; a block may span a
# lap that one driver or the other did not run, which is disclosed, not corrected). L is chosen per session by a stated rule from the
# MEASURED structure: L = max(95%-mass autocorrelation lag + 1, median stint-run length), capped. Stint labels are used only to MEASURE
# that constant, aggregated over pairs; they never enter an individual pair's resampling. A run-bootstrap (whole stint-runs resampled) is
# computed as a cross-check only.
BLOCK_CAP = 15
ACF_LAGS = 12
ACF_MASS = 0.95
BLOCK_SEED = 20261108
RUN_SEED = 20261109
SENSITIVITY_KS = (10, 20, 30, 40)
SOLVERS = ("run_bootstrap", "run_aligned", "block_bootstrap", "iid", "window_null")
ALIGNED_SEED = 20261111
BLOCK_RULE = ("L = max(L_acf, L_run), capped at 15. L_acf = 1 + the smallest lag h at which the cumulative positive excess autocorrelation "
              "(the aggregated median autocorrelation of the paired per-lap differences minus the same for shuffled laps) reaches 95% of its total over lags 1-12. "
              "L_run = the median stint-run length (a run = consecutive common laps with the same stint of both drivers). Both are measured per session, "
              "pooled over its pairs (or triples).")


def _indices_c(n: int, k: int, rng: np.random.Generator, draws: int, block: int, circular: bool = True) -> np.ndarray:
    """k lap indices per draw from circular (default) or non-circular blocks of `block` consecutive laps; the last block is truncated to k."""
    if block <= 1:
        return rng.integers(0, n, size=(draws, k))
    block = min(block, k, n)
    nb = -(-k // block)
    hi = n if circular else n - block + 1
    starts = rng.integers(0, max(hi, 1), size=(draws, nb))
    idx = starts[:, :, None] + np.arange(block)[None, None, :]
    return (idx % n if circular else idx).reshape(draws, -1)[:, :k]


def _run_indices(rid: np.ndarray, k: int, rng: np.random.Generator, draws: int) -> np.ndarray:
    """k lap indices per draw made by resampling WHOLE stint-runs (consecutive laps of one run) with replacement until k laps are covered."""
    starts = np.flatnonzero(np.r_[True, rid[1:] != rid[:-1]])
    lens = np.diff(np.r_[starts, len(rid)])
    R = len(starts)
    m = min(k, -(-k // int(lens.min())) + 1)
    pick = rng.integers(0, R, size=(draws, m))
    cum = np.cumsum(lens[pick], axis=1)
    pos = np.arange(k)
    q = (cum[:, None, :] <= pos[None, :, None]).sum(axis=2)                       # which picked run holds position j
    q = np.minimum(q, m - 1)
    prev = np.where(q > 0, np.take_along_axis(cum, np.maximum(q - 1, 0), axis=1), 0)
    return starts[np.take_along_axis(pick, q, axis=1)] + (pos[None, :] - prev)


def _aligned_indices(n: int, k: int, rng: np.random.Generator, draws: int, lens_pool: np.ndarray, boundaries: np.ndarray) -> np.ndarray:
    """RUN-ALIGNED variable blocks: each block starts at a stint-run boundary of the series being resampled and its length is drawn from the SESSION's pooled
    run-length distribution; blocks are circular, drawn until k laps are covered, the last truncated to k."""
    m = min(k, -(-k // int(lens_pool.min())) + 1)
    lens = rng.choice(lens_pool, size=(draws, m))
    starts = rng.choice(boundaries, size=(draws, m))
    cum = np.cumsum(lens, axis=1)
    pos = np.arange(k)
    q = np.minimum((cum[:, None, :] <= pos[None, :, None]).sum(axis=2), m - 1)
    prev = np.where(q > 0, np.take_along_axis(cum, np.maximum(q - 1, 0), axis=1), 0)
    return (np.take_along_axis(starts, q, axis=1) + (pos[None, :] - prev)) % n


def _boundaries(rid: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.r_[True, rid[1:] != rid[:-1]])


def run_length_pool(pops_runs) -> np.ndarray:
    """The session's pooled stint-run lengths (laps), over its pair (or triple) populations."""
    return np.concatenate([np.diff(np.r_[_boundaries(rid), len(rid)]) for _, rid in pops_runs]).astype(int)


def _stat_from_idx(kind: str, data: np.ndarray, idx: np.ndarray) -> np.ndarray:
    if kind == "pair":
        return np.abs(np.median(data[idx], axis=1)).ravel()
    med = np.median(data[:, idx, :], axis=2)
    s = np.sort(med, axis=0)
    return (s[1] - s[0]).ravel()


def _pop_len(p, kind: str) -> int:
    return len(p) if kind == "pair" else p.shape[1]


def run_ids(stint_a: list, stint_b: list, stint_c: list | None = None) -> np.ndarray:
    keys = list(zip(stint_a, stint_b)) if stint_c is None else list(zip(stint_a, stint_b, stint_c))
    return np.cumsum([0] + [int(keys[i] != keys[i - 1]) for i in range(1, len(keys))])


def populations_with_runs(per_driver, stints, kind: str, min_laps: int = SOLVE_MIN_LAPS, cap: int = SOLVE_MAX_TRIPLES):
    """[(rows, run id per lap)] for the session's pairs (laps x 25) or triples (3 x laps x 25) with at least `min_laps` common laps.
    `stints`: driver -> {lap: stint}. Same selection and order as raw_pair_populations / raw_triple_populations."""
    out = []
    if kind == "pair":
        for a, b in combinations(sorted(per_driver), 2):
            common = sorted(set(per_driver[a]) & set(per_driver[b]))
            if len(common) >= min_laps:
                D = np.array([per_driver[a][lap] - per_driver[b][lap] for lap in common])
                out.append((D - np.median(D, axis=0), run_ids([stints[a].get(l) for l in common], [stints[b].get(l) for l in common])))
        return out
    triples = list(combinations(sorted(per_driver), 3))
    for tr in triples[::max(1, len(triples) // (cap * 3))]:
        common = sorted(set.intersection(*(set(per_driver[d]) for d in tr)))
        if len(common) >= min_laps:
            X = np.array([[per_driver[d][lap] for lap in common] for d in tr])
            out.append((X - np.median(X, axis=1, keepdims=True), run_ids(*[[stints[d].get(l) for l in common] for d in tr])))
        if len(out) >= cap:
            break
    return out


def _series_rows(pops, kind: str):
    """The 1-D-per-segment series (laps x 25) whose dependence the block length must span: the pair's rows, or each driver's rows of a triple."""
    for p in pops:
        for C in ([p] if kind == "pair" else [p[i] for i in range(3)]):
            yield C


def _acf(C: np.ndarray, lags: int = ACF_LAGS) -> np.ndarray:
    x = C - C.mean(axis=0)
    den = (x * x).sum(axis=0)
    out = np.full((lags, C.shape[1]), np.nan)
    for h in range(1, lags + 1):
        if len(C) > h:
            out[h - 1] = (x[:-h] * x[h:]).sum(axis=0) / np.where(den > 0, den, np.nan)
    return out


def select_block_length(pops_runs, kind: str) -> dict:
    """The per-session block length L and everything it was computed from (reported, not hidden).

    NOTE FOR ANYONE REUSING THE L_acf PART: the 95%-mass rule is unstable when there is NO serial structure - on planted white noise it picks lag 11 because it
    chases noise in a near-zero total. It is safe here only because every real session has a strongly positive total and L_run dominates; do not use it in a
    low-signal setting. (Politis-White was removed: it was never validated against a known optimum and the product does not use it.)"""
    series = list(_series_rows([p for p, _ in pops_runs], kind))
    A = np.concatenate([_acf(C) for C in series], axis=1)                         # lags x (series*25)
    med = np.nanmedian(A, axis=1)
    rng = np.random.default_rng(BLOCK_SEED)
    null = np.nanmedian(np.stack([np.nanmedian(np.concatenate([_acf(C[rng.permutation(len(C))]) for C in series], axis=1), axis=1) for _ in range(20)]), axis=0)
    excess = np.maximum(med - null, 0.0)
    total = float(excess.sum())
    if total > 0:
        h95 = int(np.argmax(np.cumsum(excess) >= ACF_MASS * total)) + 1
        l_acf = h95 + 1
    else:
        h95, l_acf = 0, 1
    run_lengths = np.concatenate([np.diff(np.r_[np.flatnonzero(np.r_[True, rid[1:] != rid[:-1]]), len(rid)]) for _, rid in pops_runs])
    l_run = int(np.median(run_lengths))
    L = int(max(l_acf, l_run))
    cap_binding = L > BLOCK_CAP
    L = min(L, BLOCK_CAP)
    tension = None
    if max(l_acf, l_run) > 2 * min(l_acf, l_run):
        tension = f"the two inputs differ by more than a factor of two (L_acf {l_acf}, L_run {l_run}); the larger was used, as the rule says"
    return {"rule": BLOCK_RULE, "L": L, "L_acf": l_acf, "L_run": l_run, "acf_lag_95pct_mass": h95, "cap": BLOCK_CAP, "cap_binding": bool(cap_binding),
            "acf": {"lags": list(range(1, ACF_LAGS + 1)), "median": [float(v) for v in med], "shuffle_null_median": [float(v) for v in null],
                    "excess": [float(v) for v in excess]},
            "run_length": {"median": l_run, "p10": float(np.percentile(run_lengths, 10)), "p90": float(np.percentile(run_lengths, 90)), "runs": int(len(run_lengths))},
            "tension": tension}


def solve_scheme(pops_runs, kind: str, scheme: str, k: int, rng: np.random.Generator, draws: int = SOLVE_DRAWS, L: int = 1, lens_pool=None, scale: float = 1.0) -> float:
    """Pooled p95 of the statistic over k-lap datasets drawn from every population by `scheme`: iid laps, circular blocks of L laps, whole runs, or run-aligned
    variable blocks (lengths from `lens_pool`, multiplied by `scale` for the sensitivity measurement; series with a single run are left out of that scheme)."""
    vals = []
    pool = None if lens_pool is None else np.maximum(1, np.round(np.asarray(lens_pool) * scale)).astype(int)
    for p, rid in pops_runs:
        n = _pop_len(p, kind)
        if scheme == "run_bootstrap":
            if len(_boundaries(rid)) < 2:
                continue
            idx = _run_indices(rid, k, rng, draws)
        elif scheme == "run_aligned":
            bnd = _boundaries(rid)
            if len(bnd) < 2:
                continue
            idx = _aligned_indices(n, k, rng, draws, pool, bnd)
        else:
            idx = _indices_c(n, k, rng, draws, 1 if scheme == "iid" else L)
        vals.append(_stat_from_idx(kind, p, idx))
    return float(np.percentile(np.concatenate(vals), 95))


def scheme_table(per_driver, stints, kind: str, scheme: str, L: int = 1, selection: dict | None = None, pops_runs=None) -> dict:
    """One persisted threshold table: k = 10 .. the longest common-lap count among the populations, seeded, with the extension form."""
    pops_runs = pops_runs if pops_runs is not None else populations_with_runs(per_driver, stints, kind)
    if scheme in ("run_bootstrap", "run_aligned"):          # a series with a single run has nothing to resample: left out (none occur in the four sessions)
        pops_runs = [pr for pr in pops_runs if len(_boundaries(pr[1])) >= 2]
    seed = {"block_bootstrap": BLOCK_SEED, "iid": SOLVE_SEED, "run_bootstrap": RUN_SEED, "run_aligned": ALIGNED_SEED}[scheme] + (0 if kind == "pair" else 1)
    if len(pops_runs) < 5:
        return {"solver": scheme, "feasible": False, "populations": len(pops_runs), "min_population_laps": SOLVE_MIN_LAPS}
    kmax = max(_pop_len(p, kind) for p, _ in pops_runs)
    rng = np.random.default_rng(seed)
    pool = run_length_pool(pops_runs) if scheme == "run_aligned" else None
    table = {k: solve_scheme(pops_runs, kind, scheme, k, rng, SOLVE_DRAWS, L, lens_pool=pool) for k in range(10, kmax + 1)}
    out = {"solver": scheme, "feasible": True, "target": 0.05, "populations": len(pops_runs), "min_population_laps": SOLVE_MIN_LAPS, "draws": SOLVE_DRAWS,
           "kmax": kmax, "table": {str(k): table[k] for k in sorted(table)}, "extension": _fit_extension(table)}
    if scheme == "block_bootstrap":
        out["block_length"] = L
        out["blocks"] = "circular; ceil(k/L) blocks of consecutive common laps, the last truncated to k; L never longer than k"
        out["world"] = ("circular blocks of L consecutive common laps drawn with replacement from the RAW centred paired-lap rows of the session's own pairs "
                        "(or triples) with at least 30 common laps; no symmetrisation; the common-lap order is the series")
    elif scheme == "iid":
        out["world"] = SOLVE_WORLD
    elif scheme == "run_aligned":
        out["world"] = ("blocks that start at a stint-run boundary of the series being resampled, with lengths drawn from the SESSION's pooled run-length distribution; "
                        "circular, ceil(k/L) blocks, the last truncated to k; series with a single run are left out")
        out["length_distribution"] = {"runs": int(len(pool)), "median": float(np.median(pool)), "size_weighted_mean": float((pool.astype(float) ** 2).sum() / pool.sum()),
                                      "p10": float(np.percentile(pool, 10)), "p90": float(np.percentile(pool, 90)), "scale": 1.0}
        out["length_scale_sensitivity"] = aligned_sensitivity(pops_runs, kind, pool)
    else:
        out["world"] = ("whole stint-runs of the pair's common laps drawn with replacement until k laps are covered. The stint labels enter the CALIBRATION of this "
                        "pooled table (a function of k alone, solved from all of a session's pairs), never an individual pair's threshold")
    return out


def aligned_sensitivity(pops_runs, kind: str, pool: np.ndarray, scales=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0)) -> dict:
    """How the run-aligned threshold moves with the scale of its block-length distribution (the one parameter it depends on): T at a few k for each scale, and the
    ratio to scale 1. Larger scales give HIGHER (more permissive) true rates because longer blocks straddle more runs."""
    kmax = max(_pop_len(p, kind) for p, _ in pops_runs)
    rng = np.random.default_rng(ALIGNED_SEED + 7)
    out = {"scales": list(scales), "at_k": {}}
    for k in [k for k in SENSITIVITY_KS if k <= kmax]:
        row = {str(sc): solve_scheme(pops_runs, kind, "run_aligned", k, rng, SOLVE_DRAWS, lens_pool=pool, scale=sc) for sc in scales}
        out["at_k"][str(k)] = {"threshold_s": row, "ratio_to_scale_1": {sc: row[sc] / row["1.0"] for sc in row}}
    return out


def block_sensitivity(pops_runs, kind: str, L: int, table: dict) -> dict:
    """How far the threshold moves with the block length: T at a few k for L = 1 (iid), L/2, L, 1.5L, 2L, and the ratio to the chosen L."""
    Ls = sorted({1, max(2, L // 2), L, int(np.ceil(1.5 * L)), 2 * L})
    kmax = max(_pop_len(p, kind) for p, _ in pops_runs)
    rng = np.random.default_rng(BLOCK_SEED + 7)
    out = {"block_lengths": Ls, "at_k": {}}
    for k in [k for k in SENSITIVITY_KS if k <= kmax]:
        row = {str(l): solve_scheme(pops_runs, kind, "block_bootstrap", k, rng, SOLVE_DRAWS, l) for l in Ls}
        out["at_k"][str(k)] = {"threshold_s": row, "ratio_to_chosen": {l: row[l] / row[str(L)] for l in row}}
    return out


# ------------------------------------------------------------------------------ the dependence structure and the bound it allows
STRUCT_SEED = 20261110
BOUND_FORMULA = "sqrt(f*R + (1-f)*(1+r)/(1-r))"
DRIFT_NOTE = ("A within-run linear drift is deliberately NOT in the bound. Over complete stint-runs it cancels in the mean of a pair's common laps, so it does not raise "
              "the correction that statistic needs; a block resampling does treat pieces of a ramp as level shifts, so drift is a candidate reason a block estimate can exceed "
              "the bound. In the hybrid worlds built from each circuit's measured drift share it does not explain a large excess (Monaco's world: 1.09).")


def correction_bound(f: float, run_length: float, r: float) -> float:
    """The largest threshold correction (block over iid) the measured structure justifies, as the square root of the variance ratio of a MEAN:
    a level shared by R laps (share f of the variance) inflates its part of the variance R-fold, and AR(1)-like within-run correlation r inflates
    the rest by (1+r)/(1-r). Blocks under-correct, so an observed ratio at or below this is expected; above it is not."""
    r = min(max(r, 0.0), 0.95)
    return float(np.sqrt(max(f, 0.0) * run_length + (1.0 - max(f, 0.0)) * (1.0 + r) / (1.0 - r)))


def _level_share(D: np.ndarray, rid: np.ndarray):
    """The share of variance that is a level shared by a whole stint-run: a variance-components (one-way random-effects, unbalanced) estimate pooled over the
    pair's 25 segments, (MSB - MSW)/n0 over (that + MSW). VALIDATED against planted worlds (tests/test_minisector_validation.py): it recovers a planted share
    to within about 0.01, where the SSB/SST median minus a shuffle expectation that was used first read 2-3 times too low."""
    n, R = len(D), int(rid.max()) + 1
    if R < 2 or n - R < 5:
        return None
    sizes = np.bincount(rid)
    grand = D.mean(axis=0)
    ssb = np.zeros(D.shape[1])
    ssw = np.zeros(D.shape[1])
    for r in range(R):
        m = rid == r
        mu = D[m].mean(axis=0)
        ssb += m.sum() * (mu - grand) ** 2
        ssw += ((D[m] - mu) ** 2).sum(axis=0)
    msb, msw = ssb.sum() / (R - 1), ssw.sum() / (n - R)
    n0 = (n - (sizes ** 2).sum() / n) / (R - 1)
    sb2 = max(0.0, (msb - msw) / n0)
    return float(sb2 / (sb2 + msw)) if sb2 + msw > 0 else None


def _within_acf(D: np.ndarray, rid: np.ndarray, lags: int = 2) -> np.ndarray:
    means = np.array([D[rid == r].mean(axis=0) for r in rid])
    X = D - means
    den = (X ** 2).sum(axis=0)
    out = np.zeros(lags)
    for h in range(1, lags + 1):
        same = rid[:-h] == rid[h:]
        out[h - 1] = np.median((X[:-h][same] * X[h:][same]).sum(axis=0) / np.where(den > 0, den, np.nan))
    return out


def _drift_share(D: np.ndarray, rid: np.ndarray, rng: np.random.Generator):
    obs = nul = tot = 0.0
    for r in np.unique(rid):
        m = rid == r
        if m.sum() < 6:
            continue
        X = D[m]
        t = np.arange(m.sum()) - (m.sum() - 1) / 2
        Xc = X - X.mean(axis=0)
        P = Xc[rng.permutation(len(Xc))]
        P = P - P.mean(axis=0)
        obs = obs + (t[:, None] * Xc).sum(axis=0) ** 2 / (t ** 2).sum()
        nul = nul + (t[:, None] * P).sum(axis=0) ** 2 / (t ** 2).sum()
        tot = tot + (Xc ** 2).sum(axis=0)
    if np.ndim(tot) == 0:
        return None
    ok = tot > 0
    return float(np.median(obs[ok] / tot[ok])), float(np.median(nul[ok] / tot[ok]))


def stint_structure(pops_runs) -> dict | None:
    """Between-run (level) share of variance by a variance-components estimate, and the within-run lag-1 correlation and within-run drift as the excess over a
    shuffled-lap null, aggregated over the session's pairs (those with at least two stint-runs). Every estimator here has been run against planted worlds; the
    within-run lag-1 excess recovers about 80% of a planted AR coefficient (reported as measured, not rescaled). Deterministic."""
    rng = np.random.default_rng(STRUCT_SEED)
    lv, w, wn, dr, drn, runlens, eff = [], [], [], [], [], [], []
    for C, rid in pops_runs:
        if rid.max() < 1:
            continue
        sh = _level_share(C, rid)
        if sh is None:
            continue
        lv.append(sh)
        w.append(_within_acf(C, rid)); wn.append(_within_acf(C[rng.permutation(len(C))], rid))
        d = _drift_share(C, rid, rng)
        if d:
            dr.append(d[0]); drn.append(d[1])
        sizes = np.diff(np.r_[np.flatnonzero(np.r_[True, rid[1:] != rid[:-1]]), len(rid)])
        runlens += list(sizes)
        eff.append(float((sizes ** 2).sum() / sizes.sum()))                       # the size-weighted run length: what governs the variance of a mean
    if len(lv) < 5:
        return None
    w, wn = np.median(w, axis=0), np.median(wn, axis=0)
    f = float(np.mean(lv))
    r1 = float(w[0] - wn[0])
    R_med, R_eff = float(np.median(runlens)), float(np.mean(eff))
    return {"pairs_used": len(lv), "median_run_length": R_med, "size_weighted_run_length": R_eff,
            "level_share": {"estimate": f, "method": "variance components (ANOVA), mean over pairs; recovers planted shares to about 0.01"},
            "within_run_lag1": {"observed": float(w[0]), "shuffled_null": float(wn[0]), "excess": r1}, "within_run_lag2_excess": float(w[1] - wn[1]),
            "drift_share_excess": (float(np.median(dr) - np.median(drn)) if dr else None),
            "bound": {"formula": BOUND_FORMULA, "f": f, "R": R_eff, "r": r1, "max_block_over_iid": correction_bound(f, R_eff, r1),
                      "R_is": "the size-weighted run length, the mean over pairs of sum(n_r^2)/n"}, "drift_note": DRIFT_NOTE}


def window_variance_diagnostic(pops_runs, L: int, k: int = 12, min_laps: int = 48, min_pairs: int = 20, draws: int = 400) -> dict | None:
    """DIAGNOSTIC ONLY (k <= n/4; larger k is contaminated by the finite-population effect): the variance of the median of k CONSECUTIVE common laps across the
    real window positions of a pair needs no exchangeability assumption. Returns the median predicted/empirical ratio for the iid and the block resampling,
    or None when the session has too few pairs with at least `min_laps` common laps."""
    rng = np.random.default_rng(STRUCT_SEED + 1)
    iid, blk = [], []
    for C, _ in pops_runs:
        n = len(C)
        if n < min_laps:
            continue
        emp = np.array([np.median(C[s:s + k], axis=0) for s in range(n - k + 1)]).var(axis=0, ddof=1)
        ok = emp > 0
        iid.append((np.median(C[_indices_c(n, k, rng, draws, 1)], axis=1).var(axis=0, ddof=1) / np.where(ok, emp, np.nan)))
        blk.append((np.median(C[_indices_c(n, k, rng, draws, L)], axis=1).var(axis=0, ddof=1) / np.where(ok, emp, np.nan)))
    if len(iid) < min_pairs:
        return None
    a, b = np.concatenate(iid), np.concatenate(blk)
    return {"k": k, "pairs": len(iid), "min_pair_laps": min_laps, "iid_over_empirical": float(np.nanmedian(a)), "block_over_empirical": float(np.nanmedian(b)),
            "iid_p10_p90": [float(np.nanpercentile(a, 10)), float(np.nanpercentile(a, 90))], "block_p10_p90": [float(np.nanpercentile(b, 10)), float(np.nanpercentile(b, 90))],
            "note": "diagnostic, not validation: needs k <= n/4 and enough long pairs; most sessions have too few"}
