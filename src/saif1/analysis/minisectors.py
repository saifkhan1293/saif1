"""Minisector profiles and their null-calibrated comparison: WHERE each driver's race went, on a fixed 25-segment grid.

Pure numpy (no FastF1, no pandas): the conversion from a loaded session to the plain per-lap arrays used here lives in
data/telemetry_capture.py; persistence of the result lives in minisector_store.py; the comparison served by the API lives
in track_map.py. Every judgement of method is in this file or track_map.py, never in a client.

THE METHOD (settled on three sessions - China 2024, Austin 2026, Monaco 2025; see docs/api_contract.md):

  ALIGNMENT. Each lap's X/Y samples are projected onto ONE reference outline (the fastest representative lap of the
  session), which gives each sample a position along the track that is the same physical place for every driver. The
  lap's own first and last sample are the start/finish line, so boundary 0 and boundary 1 are pinned to the lap's first
  and last sample TIME and every interior boundary time is interpolated at i/25 of the way along. Distance-fraction
  alignment is deliberately NOT used: it looks better on same-driver noise but cannot see a per-driver constant bias
  (integrated lap distance differs 49 m to 100 m between drivers).
  RECONCILIATION IS A HARD GATE: a lap's 25 durations sum to its telemetry span exactly, and the span must equal the
  official lap time (lap 1 is excluded: its timing reference differs by about 0.26 s). A lap that does not reconcile is
  excluded and counted; if more than a few percent do not, the session is refused (MinisectorReconciliationError).

  THE COMPARISON. For the laps BOTH (or all three) drivers ran, each driver's per-segment MEDIAN duration; a segment is
  "distinguishable" when the difference exceeds a threshold. The headline is the sum of those segment differences
  ("summed segment difference over the median lap" - it is NOT the median of the per-lap lap-time differences, which is
  carried beside it as a cross-check; the two differ because a sum of medians is not a median of sums).

  THE THRESHOLD IS SOLVED, PER SESSION AND PER COMMON-LAP COUNT k (method 1.4.0). The session's own pairs (or triples) with at
  least 30 common laps give a "known-truth world": their RAW centred paired-lap rows, skew kept. The threshold T(k) is the value
  whose rate in that world is 5% - the pooled p95 of the method's statistic over k-lap datasets. The 5% is the TARGET and a
  statement about that world; it is never claimed for real pairs, which can only be ESTIMATED by instruments that assume
  exchangeable laps (analysis/minisector_validation.py). Triples use the top-two-of-three statistic, which is never negative
  and biased upward, so a triple has its own threshold. Everything is seeded and deterministic.
  HOW THE WORLD RESAMPLES IS THE METHOD. Real lap sequences are NOT exchangeable: a stint-run carries a level (12-16% of the
  variance at three circuits, measured with a validated variance-components estimator), a drift and short-memory correlation.
  Resampling single laps (iid) realises 11-19% in worlds with that structure; fixed-length blocks 6-14% (a block straddles
  run boundaries and averages the level shift away, whatever L); resampling WHOLE STINT-RUNS of a pair's common laps realises
  6-8% and is the PRIMARY. The stint labels enter the CALIBRATION of a pooled table (a function of k alone, solved from all the
  session's pairs), never an individual pair's threshold. run_aligned (blocks starting at a run boundary, lengths from the
  session's run-length distribution), block_bootstrap, iid and window_null are persisted as cross-checks with their own rates.
  A pre-registered rule (adopt run_aligned iff its mean true rate over seven worlds and seven seeds is <= 7.5% everywhere)
  FAILED on the pure level-shift world (8.3%), so the pooled run bootstrap is the primary, with its over-target range disclosed.
  NO COMMON-MODE FACTOR IS APPLIED: var(A-B) / (var(A) + var(B)) is a persisted diagnostic.
  THE REALISED RATE of real pairs cannot be observed; it is ESTIMATED at each pair's own common-lap count by two instruments
  with stated biases, whose bias is itself measured against a world with a known answer. They are estimates, not a bracket,
  and assume exchangeable laps - so they cannot see the structure the primary corrects.
"""

from __future__ import annotations

from itertools import combinations
from typing import Iterable, Optional

import numpy as np

from saif1.analysis import minisector_validation as mv
from saif1.exceptions import MinisectorReconciliationError
from saif1.thresholds import MIN_COMMON_LAPS as _MIN_COMMON_LAPS

MINISECTOR_METHOD_VERSION = "1.4.0"
SEGMENTS = 25
MIN_COMMON_LAPS = _MIN_COMMON_LAPS          # below this there is not enough to build a null from at all (one definition: saif1.thresholds)
FULL_THROTTLE_THRESHOLD = 98.0             # percent; see the throttle sensitivity block
THROTTLE_SENSITIVITY = (90.0, 95.0, 99.0)
SPAN_TOLERANCE_S = 0.005                   # telemetry span vs official lap time, for a lap to be included
RECONCILE_TOLERANCE_S = 1e-9               # sum of the 25 durations vs the telemetry span (an identity by construction)
MAX_UNRECONCILED_SHARE = 0.03              # more than this of the candidate laps off the official time refuses the session
MIN_NULL_DRIVERS = 8                       # a null at lap count k needs at least this many drivers with enough laps
MIN_DRIVER_LAPS_FOR_FACTOR = 10
OUTLINE_WINDOW = 0.10                      # projection searches +/-10% of the outline around the expected position
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261104
VALIDATION_BINS = ((10, 19), (20, 39), (40, 10_000))
TARGET_FALSE_POSITIVE_RATE = 0.05    # what a threshold is solved to achieve in its known-truth world
VALIDATION_TOLERANCE = 0.015         # how far over target the bootstrap instrument may read before a bin is not offered
MIN_JUDGED_BIN = 15                  # a bin thinner than this carries no verdict either way

# Every bound the suite applies to a persisted bin, applied here too: a floor the solver returns must be a floor the
# tests accept, or the two disagree about what the map may offer. BOTH instruments have to be satisfied - they measure
# the same realised rate by different means, and one of them reading high is the circuit telling you the thresholds do
# not transfer to its real pairs, whatever the other says.
INSTRUMENT_BOUNDS = {"bootstrap_estimate": TARGET_FALSE_POSITIVE_RATE + VALIDATION_TOLERANCE, "lap_difference_estimate": 0.06}

POLICY_ALL = "all_usable_laps"
POLICY_REPRESENTATIVE = "representative_race_pace"
POLICY_GREEN = "green_flag_pace"
POLICY_NAMES = (POLICY_ALL, POLICY_REPRESENTATIVE, POLICY_GREEN)
MAP_POLICY = POLICY_REPRESENTATIVE

# FastF1 track status codes, as in analysis/quality.py (a test asserts these match it).
SEVERE_TRACK_STATUS_CODES = frozenset("4567")
NON_GREEN_TRACK_STATUS_CODES = frozenset("2") | SEVERE_TRACK_STATUS_CODES


def lap_policies(lap: dict) -> list[str]:
    """The named lap-quality policies a lap belongs to (same definitions as analysis/quality.py), lap 1 excluded."""
    if lap["pit_in"] or lap["pit_out"] or not lap["accurate"] or lap["deleted"] or lap["lap"] <= 1:
        return []
    status = set(str(lap["track_status"] or ""))
    policies = [POLICY_ALL]
    if not status & SEVERE_TRACK_STATUS_CODES:
        policies.append(POLICY_REPRESENTATIVE)
    if not status & NON_GREEN_TRACK_STATUS_CODES:
        policies.append(POLICY_GREEN)
    return policies


# ---------------------------------------------------------------------------------------------------------- alignment
class Outline:
    """The reference outline: a polyline with cumulative arclength."""

    def __init__(self, points: np.ndarray):
        self.Q = np.asarray(points, dtype=float)
        self.seg = np.diff(self.Q, axis=0)
        self.seglen = np.hypot(self.seg[:, 0], self.seg[:, 1])
        self.S = np.concatenate([[0.0], np.cumsum(self.seglen)])
        self.L = float(self.S[-1])
        self.SF = self.S / self.L

    @property
    def length_m(self) -> float:
        return self.L / 10.0                # FastF1 X/Y are in 1/10 m


def clean_lap(lap: dict):
    """Distance made monotone, time zeroed at the first sample, samples with no forward progress dropped."""
    d = np.maximum.accumulate(np.asarray(lap["d"], dtype=float) - lap["d"][0])
    t = np.asarray(lap["t"], dtype=float) - lap["t"][0]
    keep = np.concatenate([[True], np.diff(d) > 0])
    return t[keep], np.asarray(lap["x"], dtype=float)[keep], np.asarray(lap["y"], dtype=float)[keep], np.asarray(lap["thr"], dtype=float)[keep]


def build_outline(lap: dict) -> Outline:
    _, x, y, _ = clean_lap(lap)
    return Outline(np.c_[x, y])


def reference_lap(laps: Iterable[dict]) -> Optional[dict]:
    """The fastest representative lap of the session (ties broken by driver and lap number, so it is deterministic)."""
    best = None
    for lap in laps:
        if POLICY_REPRESENTATIVE in lap_policies(lap):
            key = (lap["lap_time_s"], lap["driver"], lap["lap"])
            if best is None or key < best[0]:
                best = (key, lap)
    return None if best is None else best[1]


def project_lap(lap: dict, outline: Outline):
    """Per-sample position along the outline (0..1, monotone), the lap's own first/last sample times, and the cleaned
    time and throttle. Returns (sn, t, thr, t_first, t_last) with sn rescaled so the lap's first sample is 0 and its
    last is 1."""
    t, x, y, thr = clean_lap(lap)
    own = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    own = own / own[-1]
    out = np.empty(len(x))
    Q, seg, seglen, S, L, SF = outline.Q, outline.seg, outline.seglen, outline.S, outline.L, outline.SF
    for k in range(len(x)):
        lo, hi = np.searchsorted(SF, own[k] - OUTLINE_WINDOW), np.searchsorted(SF, own[k] + OUTLINE_WINDOW)
        lo, hi = max(0, lo - 1), min(len(seg), hi + 1)
        A, Dv = Q[lo:hi], seg[lo:hi]
        w = np.array([x[k], y[k]]) - A
        tt = np.clip((w * Dv).sum(1) / np.maximum((Dv * Dv).sum(1), 1e-9), 0.0, 1.0)
        P = A + Dv * tt[:, None]
        j = int(np.argmin(((np.array([x[k], y[k]]) - P) ** 2).sum(1)))
        out[k] = (S[lo + j] + tt[j] * seglen[lo + j]) / L
    s = np.maximum.accumulate(out)
    t_first, t_last = float(t[0]), float(t[-1])
    keep = np.concatenate([[True], np.diff(s) > 1e-9])
    s, t, thr = s[keep], t[keep], thr[keep]
    s0, s1 = s[0], s[-1]
    return (s - s0) / (s1 - s0), t, thr, t_first, t_last


def boundary_times(sn: np.ndarray, t: np.ndarray, t_first: float, t_last: float, n: int = SEGMENTS) -> np.ndarray:
    out = np.interp(np.linspace(0.0, 1.0, n + 1), sn, t)
    out[0], out[-1] = t_first, t_last          # the timing line is the same physical place on every lap
    return out


def lap_profile(lap: dict, outline: Outline) -> Optional[dict]:
    """One lap's 25 segment durations and the time spent at full throttle in each, or None with the reason it was
    excluded. THE HARD GATE: the durations sum to the telemetry span (an identity; a failure means the code is wrong
    and raises), and the span is checked against the official lap time (a failure excludes the lap)."""
    sn, t, thr, t_first, t_last = project_lap(lap, outline)
    b = boundary_times(sn, t, t_first, t_last)
    durations = np.diff(b)
    span = t_last - t_first
    if abs(float(durations.sum()) - span) > RECONCILE_TOLERANCE_S or not np.all(np.isfinite(durations)) or np.any(durations < 0):
        raise MinisectorReconciliationError(f"{lap['driver']} lap {lap['lap']}: the 25 durations do not sum to the telemetry span ({durations.sum()} vs {span})")
    if abs(span - lap["lap_time_s"]) > SPAN_TOLERANCE_S:
        return {"excluded": "telemetry_span_differs_from_lap_time", "span_minus_lap_time_s": span - lap["lap_time_s"]}
    ft = {}
    for name, level in (("full_throttle_s", FULL_THROTTLE_THRESHOLD), *((f"ft_{int(v)}", v) for v in THROTTLE_SENSITIVITY)):
        ind = (thr[:-1] >= level).astype(float)                                  # throttle state held until the next sample
        cum = np.concatenate([[0.0], np.cumsum(ind * np.diff(t))])
        ft[name] = np.diff(np.interp(b, t, cum))
    return {"durations": durations, "full_throttle": ft, "span_s": span}


def derive_profiles(laps: list[dict]) -> dict:
    """Every usable lap's profile for one session. Returns {"outline", "reference", "profiles": [...], "excluded": {reason: n},
    "reconcile_max_abs_s"}; raises MinisectorReconciliationError if too many laps fail the official-time check."""
    ref = reference_lap(laps)
    if ref is None:
        raise MinisectorReconciliationError("no representative lap to build the reference outline from")
    outline = build_outline(ref)
    profiles, excluded, worst = [], {}, 0.0
    candidates = [lap for lap in laps if lap_policies(lap)]
    for lap in sorted(candidates, key=lambda r: (r["driver"], r["lap"])):
        out = lap_profile(lap, outline)
        if "excluded" in out:
            excluded[out["excluded"]] = excluded.get(out["excluded"], 0) + 1
            continue
        worst = max(worst, abs(float(out["durations"].sum()) - lap["lap_time_s"]))
        profiles.append({"driver": lap["driver"], "lap": lap["lap"], "lap_time_s": lap["lap_time_s"], "policies": lap_policies(lap),
                         "stint": lap.get("stint"), "compound": lap.get("compound"), "tyre_life": lap.get("tyre_life"),
                         "track_status": lap.get("track_status"), **out})
    if candidates and sum(excluded.values()) / len(candidates) > MAX_UNRECONCILED_SHARE:
        raise MinisectorReconciliationError(f"{sum(excluded.values())} of {len(candidates)} laps do not reconcile to their official lap time: {excluded}")
    return {"outline": outline, "reference": ref, "profiles": profiles, "excluded": excluded, "reconcile_max_abs_s": worst}


def segment_paths(outline: Outline, n: int = SEGMENTS) -> list[dict]:
    """The reference outline cut at i/n of its arclength: per segment its length in metres and a polyline [x, y] (1/10 m
    units, rounded to 0.1) for the client to draw and colour as it is handed it."""
    cuts = np.linspace(0.0, 1.0, n + 1)
    out = []
    for i in range(n):
        lo, hi = cuts[i], cuts[i + 1]
        inside = (outline.SF > lo) & (outline.SF < hi)
        xs = np.concatenate([[np.interp(lo, outline.SF, outline.Q[:, 0])], outline.Q[inside, 0], [np.interp(hi, outline.SF, outline.Q[:, 0])]])
        ys = np.concatenate([[np.interp(lo, outline.SF, outline.Q[:, 1])], outline.Q[inside, 1], [np.interp(hi, outline.SF, outline.Q[:, 1])]])
        out.append({"index": i, "length_m": round((hi - lo) * outline.length_m, 1), "path": [[round(float(a), 1), round(float(b), 1)] for a, b in zip(xs, ys)]})
    return out


# ------------------------------------------------------------------------------------------------------------- nulls
def _top2(medians: np.ndarray) -> np.ndarray:
    s = np.sort(medians, axis=0)
    return s[1] - s[0]


def _window_stats(m: np.ndarray, k: int, kind: str) -> list[np.ndarray]:
    """Null statistics for ONE driver's laps (rows = laps in order) at lap count k: contiguous windows of sets*k laps,
    consecutive laps dealt in turn to each set (fixed alternation), window step max(1, k // 2). No random draws."""
    sets = 2 if kind == "pair" else 3
    out = []
    for start in range(0, len(m) - sets * k + 1, max(1, k // 2)):
        w = m[start:start + sets * k]
        meds = np.array([np.median(w[i::sets], axis=0) for i in range(sets)])
        out.append(np.abs(meds[0] - meds[1]) if kind == "pair" else _top2(meds))
    return out


def driver_matrices(profiles: list[dict], policy: str = MAP_POLICY) -> dict[str, np.ndarray]:
    """driver -> (laps x 25) durations in lap order, for the laps belonging to `policy`."""
    by: dict[str, list] = {}
    for p in profiles:
        if policy in p["policies"]:
            by.setdefault(p["driver"], []).append(p)
    return {d: np.array([p["durations"] for p in sorted(v, key=lambda r: r["lap"])], dtype=float) for d, v in sorted(by.items())}


def window_thresholds(matrices: dict[str, np.ndarray], kind: str) -> dict:
    """{k: threshold} for k = MIN_COMMON_LAPS .. the largest k at which at least MIN_NULL_DRIVERS drivers can supply a window,
    with the number of drivers and null values behind each, and a bootstrap interval (over drivers, seeded) at the largest k."""
    sets = 2 if kind == "pair" else 3
    table, drivers_by_k, values_by_k = {}, {}, {}
    per_driver_at_kmax = {}
    k = MIN_COMMON_LAPS
    while True:
        per_driver = {d: _window_stats(m, k, kind) for d, m in matrices.items() if len(m) >= sets * k}
        per_driver = {d: v for d, v in per_driver.items() if v}
        if len(per_driver) < MIN_NULL_DRIVERS:
            break
        pooled = np.concatenate([np.concatenate(v) for v in per_driver.values()])
        table[k], drivers_by_k[k], values_by_k[k] = float(np.percentile(pooled, 95)), len(per_driver), int(pooled.size)
        per_driver_at_kmax = per_driver
        k += 1
    if not table:
        return {"solver": "window_null", "role": "cross_check", "feasible": False}
    kmax = max(table)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    names = sorted(per_driver_at_kmax)
    pools = [np.concatenate(per_driver_at_kmax[d]) for d in names]
    boot = []
    for _ in range(BOOTSTRAP_DRAWS):
        idx = rng.integers(0, len(names), len(names))
        boot.append(np.percentile(np.concatenate([pools[i] for i in idx]), 95))
    return {"solver": "window_null", "role": "cross_check", "feasible": True, "kmax": kmax, "table": {str(k): table[k] for k in sorted(table)},
            "null_drivers_by_k": {str(k): drivers_by_k[k] for k in sorted(drivers_by_k)}, "null_values_by_k": {str(k): values_by_k[k] for k in sorted(values_by_k)},
            "bootstrap_95_at_kmax": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "bootstrap_draws": BOOTSTRAP_DRAWS}


def fit_extension(table: dict[int, float]) -> Optional[dict]:
    """T(k)^2 = a/k + c by least squares over the table; c is clamped at 0 and a must be positive, else None (the
    threshold then holds at the largest feasible k)."""
    ks = np.array(sorted(table), dtype=float)
    if len(ks) < 3:
        return None
    y = np.array([table[int(k)] ** 2 for k in ks])
    X = np.c_[1.0 / ks, np.ones_like(ks)]
    (a, c), *_ = np.linalg.lstsq(X, y, rcond=None)
    if c < 0:
        c = 0.0
        a = float(np.sum(y / ks) / np.sum(1.0 / ks ** 2))
    if not a > 0:
        return None
    return {"form": "sqrt(a/k + c)", "a": float(a), "c": float(c), "fitted_over": [int(ks.min()), int(ks.max())]}


def _table_threshold(table_block: dict, k: int) -> Optional[float]:
    """Table lookup up to the block's kmax; beyond it the fitted curve, never above the table's last value."""
    table = {int(a): b for a, b in table_block["table"].items()}
    kmax = table_block["kmax"]
    if k <= kmax:
        return table[k]
    ext = table_block.get("extension")
    return table[kmax] if ext is None else min(table[kmax], float(np.sqrt(ext["a"] / k + ext["c"])))


def solve_min_common_laps(kinds: dict) -> Optional[int]:
    """The fewest common laps THIS circuit's own measurements support, or None if none of them do.

    MIN_COMMON_LAPS is the project-wide floor below which a null cannot be built at all. It is not a promise that the
    map WORKS at that many laps: whether it does is a property of the circuit, and it has to be read off the circuit's
    own validation bins rather than assumed. Measured over 24 persisted profiles, 23 support the project floor of 10;
    Hungary 2026 does not - its 10-19 bin reads 12.1% (pair) and 9.7% (triple) against a 6.5% bound, while its 20-39
    and 40+ bins read 5.2% and 4.9%. Raising ITS floor to 20 keeps 193 of its 231 pairs and loosens nothing; the
    alternative, a single constant that is right for 23 circuits and wrong for one, is the drift this avoids.

    Returns the smallest VALIDATION_BINS lower bound at which every bin at or above it, of either kind, that carries a
    verdict (at least MIN_JUDGED_BIN pairs or triples) is within EVERY bound in INSTRUMENT_BOUNDS. None means no floor
    qualifies: the circuit has no honest map, and the caller must not offer one.

    Hungary is in fact such a circuit, which is why both outcomes are real. Its thin bin fails the bootstrap bound, and
    its PAIR bins fail the lap-difference bound at every size - 10.4% on 193 pairs who shared 40+ laps. No floor rescues
    that, and the right answer is no map rather than a map whose own instruments disagree about it by a factor of two.
    """
    judged = []
    for kb, _noun in kinds.values():
        for b in (kb.get("validation") or {}).get("bins", []):
            n = b.get("pairs") or b.get("triples") or 0
            if n < MIN_JUDGED_BIN:
                continue
            readings = {k: b.get(k) for k in INSTRUMENT_BOUNDS}
            if any(v is None for v in readings.values()):
                continue
            judged.append((int(b["common_laps_from"]), {k: float(v) for k, v in readings.items()}))
    if not judged:
        return None
    for start in sorted({lo for lo, _hi in VALIDATION_BINS}):
        kept = [r for frm, r in judged if frm >= start]
        if kept and all(r[k] <= bound for r in kept for k, bound in INSTRUMENT_BOUNDS.items()):
            return start
    return None


def table_threshold_for_k(kind_block: dict, solver: str, k: int) -> Optional[float]:
    """The threshold at k common laps from ONE named table of a kind's calibration (block_bootstrap, iid, run_bootstrap or window_null), or None
    below the floor / when that table could not be built."""
    table_block = (kind_block.get("tables") or {}).get(solver)
    floor = kind_block["min_common_laps"] if "min_common_laps" in kind_block else MIN_COMMON_LAPS
    if not table_block or not table_block.get("feasible") or floor is None or k < floor:
        return None
    return _table_threshold(table_block, k)


def threshold_for_k(kind_block: dict, k: int) -> Optional[float]:
    """The threshold the map USES at k common laps: the table named by the kind's `primary_solver` (the run-bootstrap table). No scaling factor."""
    return table_threshold_for_k(kind_block, kind_block.get("primary_solver", "run_bootstrap"), k)


def window_threshold_for_k(kind_block: dict, k: int) -> Optional[float]:
    """The WINDOW-NULL threshold at k (an independent cross-check)."""
    return table_threshold_for_k(kind_block, "window_null", k)


def common_mode_factor(laps_by_driver: dict[str, dict[int, np.ndarray]]) -> dict:
    """sqrt(median over pairs and segments of var(A-B) / (var(A) + var(B))) on the laps both drivers ran: how much of
    lap-to-lap variation is shared between two drivers on the same lap."""
    ratios, pairs = [], 0
    for a, b in combinations(sorted(laps_by_driver), 2):
        common = sorted(set(laps_by_driver[a]) & set(laps_by_driver[b]))
        if len(common) < MIN_DRIVER_LAPS_FOR_FACTOR:
            continue
        A = np.array([laps_by_driver[a][l] for l in common])
        B = np.array([laps_by_driver[b][l] for l in common])
        denom = A.var(0, ddof=1) + B.var(0, ddof=1)
        ok = denom > 0
        ratios.append((A - B).var(0, ddof=1)[ok] / denom[ok])
        pairs += 1
    if not ratios:
        return {"factor": 1.0, "median_variance_ratio": None, "pairs": 0, "pair_segments": 0}
    r = np.concatenate(ratios)
    med = float(np.median(r))
    return {"factor": float(np.sqrt(med)), "median_variance_ratio": med, "pairs": pairs, "pair_segments": int(r.size)}


def laps_by_driver(profiles: list[dict], policy: str = MAP_POLICY) -> dict[str, dict[int, np.ndarray]]:
    out: dict[str, dict[int, np.ndarray]] = {}
    for p in profiles:
        if policy in p["policies"]:
            out.setdefault(p["driver"], {})[p["lap"]] = np.asarray(p["durations"], dtype=float)
    return out


def stints_by_driver(profiles: list[dict], policy: str = MAP_POLICY) -> dict[str, dict[int, object]]:
    out: dict[str, dict[int, object]] = {}
    for p in profiles:
        if policy in p["policies"]:
            out.setdefault(p["driver"], {})[p["lap"]] = p.get("stint")
    return out


def calibrate(profiles: list[dict]) -> dict:
    """The session's persisted calibration (method 1.4.0). Per kind (pair, triple) FIVE threshold tables, each naming its `solver`:
      run_bootstrap    PRIMARY. The T whose rate is 5% in a known-truth world that resamples WHOLE STINT-RUNS of a pair's common laps (with replacement, until k laps are
                       covered) from the session's own raw centred paired-lap rows. The stint labels enter the CALIBRATION of this pooled table (a function of k alone,
                       solved from all of the session's pairs at once) - never an individual pair's threshold.
      run_aligned      cross-check: blocks that start at a run boundary of the series with lengths drawn from the session's pooled run-length distribution.
      block_bootstrap  cross-check: circular blocks of a fixed per-session length L (the rule in select_block_length).
      iid              cross-check: single laps resampled (ignores serial structure; too permissive).
      window_null      cross-check: one driver's laps dealt alternately to pseudo-drivers inside windows of consecutive laps.
    The API reads the table named by `primary_solver`. Each table's realised rate on the real pairs/triples is ESTIMATED by instruments that assume exchangeable laps,
    so they cannot see the serial structure the primary corrects; the 5% is a TARGET, never claimed for real pairs. No scaling factor."""
    matrices = driver_matrices(profiles)
    per_driver = laps_by_driver(profiles)
    stints = stints_by_driver(profiles)
    meta = {"target": 0.05, "instruments": {n: mv.INSTRUMENT_TEXT[n] for n in (mv.LAP_DIFFERENCE, mv.BOOTSTRAP)}, "reading_guide": mv.READING_GUIDE,
            "assumes": ("exchangeable laps - so these estimates cannot see serial correlation, which the primary threshold corrects; an estimate, not a guarantee. "
                        "The 5% is the TARGET of each threshold in the world it was solved in; it is not a property of real pairs."),
            "rejected_instruments": ["centred sign flip: reads low (subtracts the statistic being tested)", "uncentred sign flip: reads high on real pairs (counts a real difference as noise)"]}
    kinds = {}
    for kind, noun in (("pair", "pairs"), ("triple", "triples")):
        window = window_thresholds(matrices, kind)
        if window["feasible"]:
            window["extension"] = fit_extension({int(k): v for k, v in window["table"].items()})
        pops_runs = mv.populations_with_runs(per_driver, stints, kind)
        structure = serial = None
        if len(pops_runs) >= 5:
            selection = mv.select_block_length(pops_runs, kind)
            block = mv.scheme_table(per_driver, stints, kind, "block_bootstrap", selection["L"], pops_runs=pops_runs)
            block.update(block_selection=selection, sensitivity=mv.block_sensitivity(pops_runs, kind, selection["L"], block["table"]))
            iid = mv.scheme_table(per_driver, stints, kind, "iid", pops_runs=pops_runs)
            runb = mv.scheme_table(per_driver, stints, kind, "run_bootstrap", pops_runs=pops_runs)
            aligned = mv.scheme_table(per_driver, stints, kind, "run_aligned", pops_runs=pops_runs)
            serial = mv.lag1_autocorrelation([p for p, _ in pops_runs], kind)
            if kind == "pair":
                structure = mv.stint_structure(pops_runs)
                if structure is not None:
                    ks = list(range(10, min(runb["kmax"], iid["kmax"], block["kmax"]) + 1))
                    ratio = lambda t: float(np.median([t["table"][str(k)] / iid["table"][str(k)] for k in ks]))
                    structure["observed_primary_over_iid"] = {"solver": "run_bootstrap", "median_over_k": ratio(runb),
                                                              "at_k": {str(k): runb["table"][str(k)] / iid["table"][str(k)] for k in (10, 20, 30, 40) if k in ks}}
                    structure["observed_block_over_iid"] = {"solver": "block_bootstrap", "median_over_k": ratio(block)}
                    structure["observed_run_aligned_over_iid"] = {"solver": "run_aligned", "median_over_k": ratio(aligned)}
                    structure["exceeds_bound_by"] = structure["observed_primary_over_iid"]["median_over_k"] / structure["bound"]["max_block_over_iid"] - 1.0
                    structure["window_variance_diagnostic"] = mv.window_variance_diagnostic(pops_runs, selection["L"])
        else:
            block = {"solver": "block_bootstrap", "feasible": False, "populations": len(pops_runs)}
            iid = {"solver": "iid", "feasible": False}
            runb = {"solver": "run_bootstrap", "feasible": False, "populations": len(pops_runs)}
            aligned = {"solver": "run_aligned", "feasible": False}
        runb["role"] = "primary"
        for t in (block, iid, aligned):
            t["role"] = "cross_check"
        kb = {"primary_solver": "run_bootstrap", "common_mode_factor": 1.0,
              "tables": {"run_bootstrap": runb, "run_aligned": aligned, "block_bootstrap": block, "iid": iid, "window_null": window}}
        if serial is not None:
            kb["serial_correlation"] = serial
        if structure is not None:
            kb["dependence_structure"] = structure
        if kind == "pair" and window["feasible"]:
            diag = common_mode_factor(per_driver)
            kb["common_mode_diagnostic"] = {"median_variance_ratio": diag["median_variance_ratio"], "implied_sd_factor": diag["factor"], "pairs": diag["pairs"],
                                            "pair_segments": diag["pair_segments"], "applied": False,
                                            "why_not_applied": "the window null deals adjacent laps to its pseudo-drivers, so it already contains most of the shared-condition cancellation; applying the ratio on top double-counts it"}
        elif kind == "triple":
            kb["common_mode_diagnostic"] = {"applied": False, "note": "not measured for the top-two-of-three statistic"}
        kinds[kind] = (kb, noun)

    primary = lambda kb: (lambda k: threshold_for_k(kb, k))
    of = lambda kb, solver: (lambda k: table_threshold_for_k(kb, solver, k))
    bias = mv.instrument_bias_table(per_driver, primary(kinds["pair"][0]), primary(kinds["triple"][0]))
    for kind, (kb, noun) in kinds.items():
        prim = kb["tables"]["run_bootstrap"]
        rates = mv.pair_rates if kind == "pair" else mv.triple_rates
        if prim.get("feasible"):
            res = rates(per_driver, primary(kb), VALIDATION_BINS, *([prim["kmax"]] if kind == "pair" else []))
            kb["validation"] = {**meta, "solver": "run_bootstrap", "bins": res["bins"],
                                "known_truth_bias": {"by_k": bias[kind + "s_by_k"], "populations": bias[kind + "_populations"], "population_min_laps": bias["min_population_laps"],
                                                     "note": ("the known-truth world here is the iid one (no serial correlation), so the primary thresholds read BELOW the 5% target in it; "
                                                              "these rows measure the INSTRUMENTS' bias against that world, not the threshold")}}
        cross = {}
        for solver in ("run_aligned", "block_bootstrap", "iid", "window_null"):
            tb = kb["tables"][solver]
            if not tb.get("feasible"):
                continue
            if kind == "pair":
                held = {"tables": {"window_null": dict(tb, extension=None)}}
                r = mv.pair_rates(per_driver, of(kb, solver), VALIDATION_BINS, tb["kmax"], (lambda k: table_threshold_for_k(held, "window_null", k)) if solver == "window_null" else None)
                cross[solver] = {"bins": r["bins"], **({"beyond_kmax": r["beyond_kmax"]} if solver == "window_null" else {})}
            else:
                cross[solver] = {"bins": mv.triple_rates(per_driver, of(kb, solver), VALIDATION_BINS)["bins"]}
        kb["cross_check_validation"] = cross
    floor = solve_min_common_laps(kinds)
    for kb, _noun in kinds.values():
        kb["min_common_laps"] = floor
    return {"segments": SEGMENTS, "min_common_laps": floor, "project_min_common_laps": MIN_COMMON_LAPS,
            "min_common_laps_source": "solved from this session's validation bins (see solve_min_common_laps)",
            "policy": MAP_POLICY, "target_false_positive_rate": TARGET_FALSE_POSITIVE_RATE,
            "threshold_method": "run_bootstrap", "pair": kinds["pair"][0], "triple": kinds["triple"][0]}


def throttle_summary(profiles: list[dict], policy: str = MAP_POLICY) -> dict:
    """The full-throttle metric's persisted documentation: the share of lap time at throttle >= 98 percent, and how much it
    moves with the threshold (90 / 95 / 99) and from lap to lap for the same driver (p95 of |lap share - the driver's own
    median share|). The map ships only the 98 percent figure; this block says how far to trust it."""
    levels = {"98": "full_throttle_s", **{str(int(v)): f"ft_{int(v)}" for v in THROTTLE_SENSITIVITY}}
    out = {"threshold_percent": FULL_THROTTLE_THRESHOLD, "policy": policy, "unit": "share of lap time", "levels": {}}
    sel = [p for p in profiles if policy in p["policies"]]
    for level, key in sorted(levels.items(), key=lambda kv: float(kv[0])):
        share = {}
        for p in sel:
            share.setdefault(p["driver"], []).append(float(np.sum(p["full_throttle"][key]) / np.sum(p["durations"])))
        med = {d: float(np.median(v)) for d, v in share.items()}
        dev = np.concatenate([np.abs(np.array(v) - med[d]) for d, v in share.items()])
        out["levels"][level] = {"median_share": float(np.median(list(med.values()))), "driver_median_min": min(med.values()), "driver_median_max": max(med.values()),
                                "lap_to_lap_p95": float(np.percentile(dev, 95))}
    return out


def _round_profiles(profiles: list[dict], decimals: int = 7, throttle_decimals: int = 7) -> list[dict]:
    """Round to the stored precision BEFORE calibrating, so calibrating the reloaded file reproduces the persisted tables exactly.
    Durations and full-throttle times are rounded to the SAME number of places: rounding is monotone, so full-throttle time <= segment time (true before
    rounding) stays true in the persisted bytes. At different precisions it did not (4 dp against 7 dp put full-throttle time above segment time on 10-16% of entries)."""
    out = []
    for p in profiles:
        q = dict(p)
        q["durations"] = np.round(np.asarray(p["durations"], dtype=float), decimals)
        q["full_throttle"] = {k: np.round(np.asarray(v, dtype=float), throttle_decimals) for k, v in p["full_throttle"].items()}
        out.append(q)
    return out


def profiles_from_document(doc: dict) -> list[dict]:
    """The persisted laps back as profile dicts (only the 98 percent throttle figure is persisted per lap)."""
    return [{"driver": lap["driver"], "lap": lap["lap"], "lap_time_s": lap["lap_time_s"], "policies": list(lap["policies"]), "stint": lap.get("stint"),
             "durations": np.asarray(lap["durations_s"], dtype=float), "full_throttle": {"full_throttle_s": np.asarray(lap["full_throttle_s"], dtype=float)}}
            for lap in doc["laps"]]


def derive_document(laps: list[dict], session: dict, provenance: dict, schema_version: str) -> dict:
    """The whole persisted document for one session from its plain per-lap telemetry arrays. `session` is {year,
    round_number, session_type, event_name, session_date}; `provenance` is passed through (digests, versions, row counts)."""
    derived = derive_profiles(laps)
    profiles = _round_profiles(derived["profiles"])
    persisted_worst = max((abs(sum(float(v) for v in p["durations"]) - p["lap_time_s"]) for p in profiles), default=0.0)     # recomputable from the persisted bytes
    cal = calibrate(profiles)
    outline, ref = derived["outline"], derived["reference"]
    return {
        "schema_version": schema_version, "minisector_method_version": MINISECTOR_METHOD_VERSION, "session": session,
        "provenance": provenance,
        "geometry": {"segments": SEGMENTS, "reference": {"driver": ref["driver"], "lap": ref["lap"], "lap_time_s": ref["lap_time_s"]},
                     "outline_length_m": round(outline.length_m, 1), "segment_paths": segment_paths(outline)},
        "laps": [{"driver": p["driver"], "lap": p["lap"], "lap_time_s": p["lap_time_s"], "policies": p["policies"], "stint": p["stint"],
                  "compound": p["compound"], "tyre_life": p["tyre_life"], "track_status": p["track_status"],
                  "durations_s": [float(v) for v in p["durations"]], "full_throttle_s": [float(v) for v in p["full_throttle"]["full_throttle_s"]]}
                 for p in profiles],
        "calibration": cal,
        "throttle": throttle_summary(profiles),
        "verification": {"reconcile_max_abs_s_before_rounding": derived["reconcile_max_abs_s"],        # exact arithmetic on the unrounded in-memory durations
                         "reconcile_max_abs_s_persisted_bytes": persisted_worst,                       # recomputed from the 7 dp durations_s in THIS file: the gate an auditor can reproduce
                         "laps_derived": len(profiles),
                         "laps_candidates": len(profiles) + sum(derived["excluded"].values()), "excluded": derived["excluded"]},
    }
