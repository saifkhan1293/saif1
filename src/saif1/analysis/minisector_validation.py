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
    correlation the iid world discards. Positive values mean fewer independent laps than counted, so the iid threshold is too permissive."""
    vals = []
    for p in populations:
        for C in ([p] if kind == "pair" else [p[i] for i in range(3)]):
            a, b = C[:-1], C[1:]
            a, b = a - a.mean(axis=0), b - b.mean(axis=0)
            denom = np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
            ok = denom > 0
            vals.append((a * b).sum(axis=0)[ok] / denom[ok])
    if not vals:
        return {"median": None}
    v = np.concatenate(vals)
    rho = float(np.median(v))
    return {"median": rho, "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)), "values": int(v.size),
            "variance_inflation_of_a_mean": float((1 + rho) / (1 - rho)) if rho < 1 else None,
            "direction": ("positive: laps carry less independent information than counted, so the iid threshold is too permissive"
                          if rho > 0 else "not positive")}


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
SOLVERS = ("block_bootstrap", "iid", "run_bootstrap", "window_null")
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


def politis_white(series: np.ndarray) -> float | None:
    """Politis-White (2004) automatic block length for the CIRCULAR bootstrap of the mean of one series (Patton, Politis & White 2009
    correction): b = (2 G^2 / D)^(1/3) n^(1/3), D = 2 g(0)^2, flat-top lag window. Reported beside the rule, not used by it."""
    x = np.asarray(series, dtype=float)
    n = len(x)
    if n < 20 or np.ptp(x) == 0:
        return None
    x = x - x.mean()
    K = max(5, int(np.ceil(np.sqrt(np.log10(n)))))
    maxlag = int(min(n - 1, np.ceil(np.sqrt(n)) + K))
    r = np.array([(x[:n - h] * x[h:]).sum() / n for h in range(maxlag + 1)])
    rho = r / r[0]
    band = 2 * np.sqrt(np.log10(n) / n)
    m = 0
    for cand in range(1, maxlag - K + 1):
        if np.all(np.abs(rho[cand:cand + K]) < band):
            m = cand - 1
            break
    else:
        m = maxlag - K
    M = min(2 * max(m, 1), maxlag)
    h = np.arange(0, M + 1)
    lam = np.where(h / M <= 0.5, 1.0, 2.0 * (1.0 - h / M))
    G = 2.0 * np.sum(lam[1:] * h[1:] * r[1:M + 1])
    g0 = r[0] + 2.0 * np.sum(lam[1:] * r[1:M + 1])
    D = 2.0 * g0 ** 2
    if D <= 0 or G == 0:
        return 1.0
    return float(max(1.0, (2.0 * G ** 2 / D) ** (1 / 3) * n ** (1 / 3)))


def select_block_length(pops_runs, kind: str) -> dict:
    """The per-session block length L and everything it was computed from (reported, not hidden)."""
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
    pw = [v for v in (politis_white(C[:, j]) for C in series[:60] for j in range(0, C.shape[1], 4)) if v is not None]
    tension = None
    if max(l_acf, l_run) > 2 * min(l_acf, l_run):
        tension = f"the two inputs differ by more than a factor of two (L_acf {l_acf}, L_run {l_run}); the larger was used, as the rule says"
    return {"rule": BLOCK_RULE, "L": L, "L_acf": l_acf, "L_run": l_run, "acf_lag_95pct_mass": h95, "cap": BLOCK_CAP, "cap_binding": bool(cap_binding),
            "acf": {"lags": list(range(1, ACF_LAGS + 1)), "median": [float(v) for v in med], "shuffle_null_median": [float(v) for v in null],
                    "excess": [float(v) for v in excess]},
            "run_length": {"median": l_run, "p10": float(np.percentile(run_lengths, 10)), "p90": float(np.percentile(run_lengths, 90)), "runs": int(len(run_lengths))},
            "politis_white": ({"median": float(np.median(pw)), "p10": float(np.percentile(pw, 10)), "p90": float(np.percentile(pw, 90)), "series": len(pw)} if pw else None),
            "tension": tension}


def solve_scheme(pops_runs, kind: str, scheme: str, k: int, rng: np.random.Generator, draws: int = SOLVE_DRAWS, L: int = 1) -> float:
    """Pooled p95 of the statistic over k-lap datasets drawn from every population by `scheme`: iid laps, circular blocks of L laps, or whole runs."""
    vals = []
    for p, rid in pops_runs:
        n = _pop_len(p, kind)
        idx = _run_indices(rid, k, rng, draws) if scheme == "run_bootstrap" else _indices_c(n, k, rng, draws, 1 if scheme == "iid" else L)
        vals.append(_stat_from_idx(kind, p, idx))
    return float(np.percentile(np.concatenate(vals), 95))


def scheme_table(per_driver, stints, kind: str, scheme: str, L: int = 1, selection: dict | None = None, pops_runs=None) -> dict:
    """One persisted threshold table: k = 10 .. the longest common-lap count among the populations, seeded, with the extension form."""
    pops_runs = pops_runs if pops_runs is not None else populations_with_runs(per_driver, stints, kind)
    seed = {"block_bootstrap": BLOCK_SEED, "iid": SOLVE_SEED, "run_bootstrap": RUN_SEED}[scheme] + (0 if kind == "pair" else 1)
    if len(pops_runs) < 5:
        return {"solver": scheme, "feasible": False, "populations": len(pops_runs), "min_population_laps": SOLVE_MIN_LAPS}
    kmax = max(_pop_len(p, kind) for p, _ in pops_runs)
    rng = np.random.default_rng(seed)
    table = {k: solve_scheme(pops_runs, kind, scheme, k, rng, SOLVE_DRAWS, L) for k in range(10, kmax + 1)}
    out = {"solver": scheme, "feasible": True, "target": 0.05, "populations": len(pops_runs), "min_population_laps": SOLVE_MIN_LAPS, "draws": SOLVE_DRAWS,
           "kmax": kmax, "table": {str(k): table[k] for k in sorted(table)}, "extension": _fit_extension(table)}
    if scheme == "block_bootstrap":
        out["block_length"] = L
        out["blocks"] = "circular; ceil(k/L) blocks of consecutive common laps, the last truncated to k; L never longer than k"
        out["world"] = ("circular blocks of L consecutive common laps drawn with replacement from the RAW centred paired-lap rows of the session's own pairs "
                        "(or triples) with at least 30 common laps; no symmetrisation; the common-lap order is the series")
    elif scheme == "iid":
        out["world"] = SOLVE_WORLD
    else:
        out["world"] = ("whole stint-runs of the pair's common laps drawn with replacement until k laps are covered (a cross-check only: it needs the pair's stint "
                        "labels, which are NOT allowed to enter the shipped threshold)")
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
