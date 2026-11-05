"""A synthetic circuit and race for the minisector tests: no FastF1, no cache, deterministic.

The track is an ellipse (X/Y in FastF1's 1/10 m units). A lap is a list of samples whose speed varies smoothly around the
track, so segment durations are known. A driver can be made slower in one stretch of the lap (a planted, known difference),
and every driver on a given lap shares one lap-wide disturbance (a planted common-mode effect)."""

from __future__ import annotations

import numpy as np

A, B = 5000.0, 3000.0          # semi-axes in 1/10 m: a 3 km-ish loop


def _speed(theta: np.ndarray) -> np.ndarray:
    return 55.0 + 18.0 * np.sin(3 * theta) + 6.0 * np.cos(5 * theta)


def make_lap(driver: str, lap: int, rng: np.random.Generator, *, pace: float = 1.0, slow_zone: tuple = (0.0, 0.0), slow_extra: float = 0.0,
             common_noise: float = 0.0, own_noise: float = 0.004, n: int = 360, **flags) -> dict:
    """One lap. `pace` scales time; `slow_zone` (fractions of the lap) gets `slow_extra` seconds spread over it."""
    theta = np.sort(np.concatenate([[0.0], rng.uniform(0, 2 * np.pi, n - 2), [2 * np.pi]]))
    xs, ys = A * np.cos(theta), B * np.sin(theta)
    metres = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))]) / 10.0
    frac = theta / (2 * np.pi)
    speed = _speed(theta) * np.exp(-own_noise * rng.standard_normal() - common_noise)
    dt = np.diff(metres) / (0.5 * (speed[1:] + speed[:-1])) * pace
    lo, hi = slow_zone
    if slow_extra and hi > lo:
        inside = (0.5 * (frac[1:] + frac[:-1]) >= lo) & (0.5 * (frac[1:] + frac[:-1]) < hi)
        dt = dt + inside * slow_extra / max(inside.sum(), 1)
    t = np.concatenate([[0.0], np.cumsum(dt)])
    thr = np.where(np.gradient(speed) >= 0, 100.0, 15.0)
    return {"driver": driver, "lap": lap, "lap_time_s": float(t[-1]), "stint": 1, "compound": flags.pop("compound", "MEDIUM"), "tyre_life": float(lap),
            "track_status": flags.pop("track_status", "1"), "pit_in": flags.pop("pit_in", False), "pit_out": flags.pop("pit_out", False),
            "accurate": flags.pop("accurate", True), "deleted": flags.pop("deleted", False),
            "t": t + 1000.0, "d": metres * (1.0 + 0.002 * rng.standard_normal() * 0), "x": xs, "y": ys, "thr": thr}


def make_race(drivers: dict[str, dict], n_laps: int = 40, seed: int = 1, common_sd: float = 0.01) -> list[dict]:
    """drivers: code -> kwargs for make_lap (pace, slow_zone, slow_extra). Lap 1 is always present (and is excluded by the method)."""
    rng = np.random.default_rng(seed)
    common = common_sd * rng.standard_normal(n_laps + 1)          # one disturbance per lap number, shared by everyone
    laps = []
    for idx, (code, kw) in enumerate(drivers.items()):
        pit1, pit2 = 8 + (idx * 3) % 7, 20 + (idx * 5) % 9                 # different pit laps per driver, so a pair's laps fall into several stint-runs
        for lap in range(1, n_laps + 1):
            lp = make_lap(code, lap, rng, common_noise=float(common[lap]), **kw)
            lp["stint"] = 1 + int(lap > pit1) + int(lap > pit2)
            laps.append(lp)
    return laps


DRIVERS = {f"D{i:02d}": {"pace": 1.0 + 0.004 * i} for i in range(10)}
SMALL_DRIVERS = dict(list(DRIVERS.items())[:8])        # the fewest drivers a window-null calibration accepts
