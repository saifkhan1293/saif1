"""The track map: WHERE each requested driver's race went, segment by segment, from a persisted minisector profile file.

Pure Python, standard library only - no FastF1, no pandas, no numpy (the same discipline as comparison.py). Every number is
computed from the persisted per-lap profiles and the persisted calibration; every methodology judgement (which laps are
compared, whether a segment is distinguishable, what direction the headline may assert, how intense a colour is) is made
HERE so a client only draws what it is handed.

FRAMING (binding): this describes where each driver's race went, never who was faster. There is no ranking, no share or
percentage, and no "segments won". The count of distinguishable segments always travels with the number of common laps
it rests on, for every pair, with no value hidden: the same count means different things at 68 laps and at 14.

THE HEADLINE is the SUMMED SEGMENT DIFFERENCE OVER THE MEDIAN LAP: the sum of the 25 per-segment median differences over
the laps the drivers both ran. It is NOT a lap-time difference. The median of the per-lap lap-time differences travels
beside it as the cross-check, because a sum of medians is not a median of sums (the two differ by a median of 0.13-0.19 s
on the circuits measured). WHEN THE TWO DISAGREE ON SIGN THE HEADLINE ASSERTS NO DIRECTION AT ALL: both magnitudes are
shown and a sentence says they disagree. (Naming a winner when two honest measures disagree is the same failure as
"segments won", which named the slower driver in 11-13% of pairs.)

THRESHOLDS come from the persisted calibration (analysis/minisectors.py): a table by common-lap count, a fitted
extension beyond it (no common-mode factor is applied: it is 1.0, the measured ratio is a diagnostic). Below MIN_COMMON_LAPS common laps there is no threshold
and the pair is reported as not computable, with its lap count and the reason.

INTENSITY is a 0-1 scale for drawing, defined here and documented in docs/api_contract.md so a client does not
reinterpret it: 0 for a segment that is not distinguishable; otherwise 0.25 + 0.75 * min(1, (|difference| - threshold) /
(3 * threshold)), i.e. 0.25 at the threshold rising to 1 at four times the threshold.
"""

from __future__ import annotations

import statistics
from itertools import combinations
from typing import Optional

from saif1.comparison import ComparisonRefused
from saif1.thresholds import MIN_COMMON_LAPS as _MIN_COMMON_LAPS

SEGMENTS = 25
MIN_DRIVERS, MAX_DRIVERS = 2, 3
MIN_COMMON_LAPS = _MIN_COMMON_LAPS           # one definition: saif1.thresholds
FEW_LAPS = 20                              # below this a note says the threshold is higher and fewer segments can clear it
MAP_POLICY = "representative_race_pace"
FRAMING = "Where each driver's race went on this circuit, segment by segment - not who was faster."
INTENSITY_SCALE = ("0 for a segment that is not distinguishable; otherwise 0.25 + 0.75 * min(1, (|difference| - threshold) / "
                   "(3 * threshold)): 0.25 at the threshold, 1 at four times the threshold or more.")
UNAVAILABLE = "minisectors_not_persisted"
NO_FLOOR = "calibration_supports_no_floor"   # the session HAS a profile, but no lap count at which its own instruments back a map


def floor_for(block: dict) -> Optional[int]:
    """The fewest common laps this block's own calibration supports, or None for "no map at any lap count".

    A block derived before per-circuit floors existed carries no key, and for those the project constant is still the
    right answer - that IS what they were calibrated against. The distinction matters: a MISSING key means "the old
    project-wide floor", a key whose value is None means "this circuit earns no floor", and collapsing the two would
    serve a map for exactly the circuit that must not have one."""
    return block["min_common_laps"] if "min_common_laps" in block else MIN_COMMON_LAPS


def _med(values: list[float]) -> float:
    return float(statistics.median(values))


def _intensity(magnitude: float, threshold: float) -> float:
    if magnitude <= threshold:
        return 0.0
    return round(0.25 + 0.75 * min(1.0, (magnitude - threshold) / (3.0 * threshold)), 3)


def threshold_for_k(kind_block: dict, k: int) -> Optional[float]:
    """The threshold at k common laps: the table the kind's calibration names as `primary_solver` (the run-bootstrap table): table lookup up to its
    kmax, the fitted curve beyond it but never above the table's last value. Same rule as analysis/minisectors.threshold_for_k (a test asserts they agree).
    No scaling factor is applied."""
    table_block = (kind_block.get("tables") or {}).get(kind_block.get("primary_solver"))
    floor = floor_for(kind_block)
    if not table_block or not table_block.get("feasible") or floor is None or k < floor:
        return None
    table = {int(a): b for a, b in table_block["table"].items()}
    kmax = table_block["kmax"]
    if k <= kmax:
        return table[k]
    ext = table_block.get("extension")
    return table[kmax] if ext is None else min(table[kmax], (ext["a"] / k + ext["c"]) ** 0.5)


def _laps_by_driver(doc: dict) -> dict[str, dict[int, dict]]:
    out: dict[str, dict[int, dict]] = {}
    for lap in doc["laps"]:
        if MAP_POLICY in lap["policies"]:
            out.setdefault(lap["driver"], {})[lap["lap"]] = lap
    return out


def _columns(laps: list[dict], key: str) -> list[list[float]]:
    return [[lap[key][i] for lap in laps] for i in range(SEGMENTS)]


def _driver_view(rows: list[dict]) -> dict:
    """Per-segment medians over the given laps (the SAME laps for every segment), plus the lap times."""
    durations = _columns(rows, "durations_s")
    share = [[lap["full_throttle_s"][i] / lap["durations_s"][i] if lap["durations_s"][i] > 0 else 0.0 for lap in rows] for i in range(SEGMENTS)]
    return {"median_s": [_med(c) for c in durations], "full_throttle_share": [_med(c) for c in share],
            "lap_times": [lap["lap_time_s"] for lap in rows],
            "whole_lap_full_throttle_share": _med([sum(lap["full_throttle_s"]) / sum(lap["durations_s"]) for lap in rows]),
            "compounds": _compound_mix(rows)}


def _compound_mix(rows: list[dict]) -> dict[str, int]:
    mix: dict[str, int] = {}
    for lap in rows:
        name = lap.get("compound") or "UNKNOWN"
        mix[name] = mix.get(name, 0) + 1
    return dict(sorted(mix.items()))


def _fmt(x: float) -> str:
    return f"{abs(x):.3f}"


def _pair_line(doc: dict, by: dict, first: str, second: str) -> dict:
    cal = doc["calibration"]["pair"]
    common = sorted(set(by[first]) & set(by[second]))
    k = len(common)
    line = {"first": first, "second": second, "common_laps": k}
    thr = threshold_for_k(cal, k)
    if thr is None:
        floor = floor_for(cal)
        reason = f"fewer_than_{floor}_common_laps" if floor is not None and k < floor else "calibration_not_feasible"
        return {**line, "computable": False, "not_computable_reason": reason, "distinguishable_segments": None, "of_segments": SEGMENTS,
                "threshold_s": None, "summed_segment_difference": None, "median_lap_time_difference": None, "direction": None, "sentence": _not_computable_sentence(first, second, k, reason)}
    a = _driver_view([by[first][l] for l in common])
    b = _driver_view([by[second][l] for l in common])
    deltas = [x - y for x, y in zip(a["median_s"], b["median_s"])]
    distinguishable = sum(1 for d in deltas if abs(d) > thr)
    summed = sum(deltas)
    lap_diff = _med([by[first][l]["lap_time_s"] - by[second][l]["lap_time_s"] for l in common])
    agree = summed * lap_diff > 0
    direction = None
    if agree:
        direction = {"less_time_driver": first if summed < 0 else second, "more_time_driver": second if summed < 0 else first}
    return {**line, "computable": True, "not_computable_reason": None, "distinguishable_segments": distinguishable, "of_segments": SEGMENTS,
            "threshold_s": round(thr, 4),
            "summed_segment_difference": {"label": "summed segment difference over the median lap", "magnitude_s": round(abs(summed), 4)},
            "median_lap_time_difference": {"label": "median of the per-lap lap-time differences", "magnitude_s": round(abs(lap_diff), 4)},
            "difference_between_the_two_s": round(abs(summed - lap_diff), 4),
            "signs_agree": agree, "direction": direction,
            "sentence": _headline_sentence(first, second, k, summed, lap_diff, agree, distinguishable)}


def _not_computable_sentence(first: str, second: str, k: int, reason: str) -> str:
    if reason.startswith("fewer_than_"):
        needed = reason.split("_")[2]
        return f"{first} and {second} ran only {k} laps in common; at least {needed} are needed to say which segments differ."
    return f"No noise threshold could be built for this session, so {first} against {second} cannot be compared segment by segment."


def _headline_sentence(first: str, second: str, k: int, summed: float, lap_diff: float, agree: bool, n: int) -> str:
    if not agree:
        return (f"Over the {k} laps {first} and {second} both ran, the summed segment difference over the median lap ({_fmt(summed)} s) and the "
                f"median lap-time difference ({_fmt(lap_diff)} s) point in opposite directions, so this comparison does not say who was ahead. "
                f"{n} of {SEGMENTS} segments are distinguishable.")
    less, more = (first, second) if summed < 0 else (second, first)
    return (f"Over the {k} laps both ran, {less} spent {_fmt(summed)} s less than {more} summed over the 25 segments of the median lap "
            f"(the median lap-time difference is {_fmt(lap_diff)} s). {n} of {SEGMENTS} segments are distinguishable.")


METHOD_TEXT = {
    "run_bootstrap": ("run_bootstrap: the threshold whose rate is 5% (the target) in a world that resamples whole stint-runs of a pair's common laps from the session's own pairs; a "
                      "statement about that world, not a guarantee for real pairs. The stint labels enter the calibration of a pooled table (a function of the common-lap count alone), "
                      "never an individual pair's threshold."),
}


def _calibration_summary(doc: dict, kind: str) -> dict:
    c = doc["calibration"][kind]
    primary = c.get("primary_solver")
    tables = c.get("tables") or {}
    served = tables.get(primary) or {}
    if not served.get("feasible"):
        return {"feasible": False, "primary_solver": primary}
    block = tables.get("block_bootstrap") or {}
    aligned = tables.get("run_aligned") or {}
    out = {"feasible": True, "primary_solver": primary,
           "served_table": {"solver": served.get("solver"), "kmax": served["kmax"], "extension": served.get("extension"), "world": served.get("world"),
                            "populations": served.get("populations"), "min_population_laps": served.get("min_population_laps"), "draws": served.get("draws")},
           "threshold_method": METHOD_TEXT.get(primary, str(primary)),
           "serial_correlation": c.get("serial_correlation"), "dependence_structure": c.get("dependence_structure"),
           "run_aligned": {"length_distribution": aligned.get("length_distribution"), "length_scale_sensitivity": aligned.get("length_scale_sensitivity")} if aligned.get("feasible") else None,
           "block": {"L": (block.get("block_selection") or {}).get("L"), "L_acf": (block.get("block_selection") or {}).get("L_acf"), "L_run": (block.get("block_selection") or {}).get("L_run"),
                     "sensitivity": block.get("sensitivity"), "rule": (block.get("block_selection") or {}).get("rule")} if block.get("feasible") else None,
           "validation": c.get("validation"), "common_mode_factor": c.get("common_mode_factor"), "common_mode_diagnostic": c.get("common_mode_diagnostic"),
           "target_false_positive_rate": doc["calibration"]["target_false_positive_rate"],
           "cross_checks": {name: {"solver": name, "kmax": (tables.get(name) or {}).get("kmax"), "measured_rates": (c.get("cross_check_validation") or {}).get(name)}
                            for name in ("run_aligned", "block_bootstrap", "iid", "window_null") if name != primary and (tables.get(name) or {}).get("feasible")}}
    return out


def _unavailable(reason: str, session: Optional[dict], drivers: list[str]) -> dict:
    return {"available": False, "unavailable_reason": reason, "framing": FRAMING, "policy": MAP_POLICY, "session": session, "requested": drivers,
            "kind": "pair" if len(drivers) == 2 else "triple", "segments": [], "pairs": [], "headline": None, "common_laps": None, "notes": []}


def track_map(doc: Optional[dict], *drivers: str) -> dict:
    """The response body for two or three drivers in one persisted profile document (None = no file for the session).

    Raises ComparisonRefused (driver_not_in_session / driver_did_not_run - naming the first driver at fault; nothing is
    silently dropped); ValueError for a caller error (fewer than 2 or more than 3 drivers, or a repeat)."""
    codes = list(drivers)
    if not MIN_DRIVERS <= len(codes) <= MAX_DRIVERS:
        raise ValueError(f"track-map takes {MIN_DRIVERS} to {MAX_DRIVERS} drivers, got {len(codes)}")
    if len(set(codes)) != len(codes):
        raise ValueError("every requested driver must be a different driver")
    if doc is None:
        return _unavailable(UNAVAILABLE, None, codes)
    session = {k: doc["session"].get(k) for k in ("year", "round_number", "session_type", "event_name", "session_date")}
    by = _laps_by_driver(doc)
    everyone = {lap["driver"] for lap in doc["laps"]}
    for code in codes:
        if code not in everyone:
            raise ComparisonRefused("driver_not_in_session", code)
    for code in codes:
        if code not in by:
            raise ComparisonRefused("driver_did_not_run", code)

    # A circuit whose validation bins support NO floor is offered no map, at any lap count, for any pair. That is a
    # property of the session rather than of a pair, so it is refused here with the same vocabulary as a session with no
    # profile at all - not reported pair by pair as if more laps would have fixed it. Hungary 2026 is such a session.
    if floor_for(doc["calibration"]) is None:
        return _unavailable(NO_FLOOR, session, codes)

    kind = "pair" if len(codes) == 2 else "triple"
    pairs = [_pair_line(doc, by, a, b) for a, b in combinations(codes, 2)]
    common = sorted(set.intersection(*(set(by[c]) for c in codes)))
    k = len(common)
    geometry = doc["geometry"]["segment_paths"]
    cal_pair = _calibration_summary(doc, "pair")
    base = {"available": True, "unavailable_reason": None, "framing": FRAMING, "policy": MAP_POLICY, "session": session, "requested": codes, "kind": kind,
            "intensity_scale": INTENSITY_SCALE, "pairs": pairs}
    common_block = {"count": k, "laps": common, "laps_run_by_each": {c: len(by[c]) for c in codes}}

    if kind == "pair":
        line = pairs[0]
        if not line["computable"]:
            return {**base, "common_laps": common_block, "headline": _headline_block(line, k), "segments": [], "full_throttle": None,
                    "calibration": {"pair": cal_pair}, "reconciliation": None, "notes": [line["sentence"]]}
        thr = line["threshold_s"]
        va = _driver_view([by[codes[0]][l] for l in common])
        vb = _driver_view([by[codes[1]][l] for l in common])
        segs = []
        for i, path in enumerate(geometry):
            delta = va["median_s"][i] - vb["median_s"][i]
            dist = abs(delta) > thr
            segs.append({"index": i, "length_m": path["length_m"], "path": path["path"],
                         "per_driver": {codes[0]: {"median_time_s": round(va["median_s"][i], 4), "full_throttle_share": round(va["full_throttle_share"][i], 4)},
                                        codes[1]: {"median_time_s": round(vb["median_s"][i], 4), "full_throttle_share": round(vb["full_throttle_share"][i], 4)}},
                         "difference_s": round(delta, 4), "magnitude_s": round(abs(delta), 4), "distinguishable": dist,
                         "less_time_driver": (codes[0] if delta < 0 else codes[1]) if dist else None, "intensity": _intensity(abs(delta), thr)})
        views = {codes[0]: va, codes[1]: vb}
        notes = _notes(k, line, doc)
        return {**base, "common_laps": {**common_block, "compounds": {c: views[c]["compounds"] for c in codes}}, "headline": _headline_block(line, k),
                "segments": segs, "full_throttle": _throttle_block(doc, views), "calibration": {"pair": cal_pair},
                "reconciliation": _reconciliation(doc, line), "notes": notes}

    # three drivers: fastest vs second of three per segment, against the triple threshold at the all-three common-lap count
    cal_tri = doc["calibration"]["triple"]
    thr3 = threshold_for_k(cal_tri, k)
    if thr3 is None:
        floor3 = floor_for(cal_tri)
        reason = f"fewer_than_{floor3}_common_laps" if floor3 is not None and k < floor3 else "calibration_not_feasible"
        sentence = f"The three drivers ran {k} laps in common; " + (f"at least {floor3} are needed." if reason.startswith("fewer_than_") else "no noise threshold could be built for three drivers in this session.")
        head = {"statistic": "fastest against second of three", "distinguishable_segments": None, "of_segments": SEGMENTS, "common_laps": k, "computable": False,
                "not_computable_reason": reason, "threshold_s": None, "sentence": sentence}
        return {**base, "common_laps": common_block, "headline": head, "segments": [], "full_throttle": None,
                "calibration": {"pair": cal_pair, "triple": _calibration_summary(doc, "triple")}, "reconciliation": None, "notes": [sentence]}
    views = {c: _driver_view([by[c][l] for l in common]) for c in codes}
    segs, n_dist = [], 0
    for i, path in enumerate(geometry):
        times = sorted(((views[c]["median_s"][i], c) for c in codes))
        gap = times[1][0] - times[0][0]
        dist = gap > thr3
        n_dist += dist
        segs.append({"index": i, "length_m": path["length_m"], "path": path["path"],
                     "per_driver": {c: {"median_time_s": round(views[c]["median_s"][i], 4), "full_throttle_share": round(views[c]["full_throttle_share"][i], 4)} for c in codes},
                     "gap_to_second_s": round(gap, 4), "magnitude_s": round(gap, 4), "distinguishable": dist,
                     "less_time_driver": times[0][1] if dist else None, "intensity": _intensity(gap, thr3)})
    head = {"statistic": "fastest against second of three, per segment", "distinguishable_segments": n_dist, "of_segments": SEGMENTS, "common_laps": k, "computable": True,
            "not_computable_reason": None, "threshold_s": round(thr3, 4),
            "sentence": f"Over the {k} laps all three ran, {n_dist} of {SEGMENTS} segments have a driver who spent clearly less time than the other two."}
    notes = [head["sentence"], f"Each pair below is counted over its own common laps; the three-driver figure uses only the {k} laps all three ran."]
    if k < FEW_LAPS:
        notes.append(_few_laps_note(k))
    return {**base, "common_laps": {**common_block, "compounds": {c: views[c]["compounds"] for c in codes}}, "headline": head, "segments": segs,
            "full_throttle": _throttle_block(doc, views), "calibration": {"pair": cal_pair, "triple": _calibration_summary(doc, "triple")},
            "reconciliation": None, "notes": notes}


def _headline_block(line: dict, k: int) -> dict:
    return {"computable": line["computable"], "not_computable_reason": line["not_computable_reason"], "distinguishable_segments": line["distinguishable_segments"],
            "of_segments": SEGMENTS, "common_laps": k, "threshold_s": line["threshold_s"],
            "summed_segment_difference": line["summed_segment_difference"], "median_lap_time_difference": line["median_lap_time_difference"],
            "difference_between_the_two_s": line.get("difference_between_the_two_s"), "signs_agree": line.get("signs_agree"),
            "direction": line["direction"], "sentence": line["sentence"]}


def _few_laps_note(k: int) -> str:
    return (f"Only {k} laps were common to these drivers. With fewer laps the noise threshold is higher, so fewer segments can clear it; "
            "the same count at many more laps would mean more.")


def _notes(k: int, line: dict, doc: dict) -> list[str]:
    notes = [line["sentence"]]
    if not line["signs_agree"]:
        notes.append("The two measures of the lap disagree in sign, so no direction is given for the headline. Individual segments are still compared above.")
    if k < FEW_LAPS:
        notes.append(_few_laps_note(k))
    notes.append("A segment is distinguishable when the difference between the two drivers' median times exceeds a noise threshold solved on this session "
                 "by resampling whole stint-runs of the pair's laps (so that the level, drift and correlation within a stint are carried). The target is 5% of segments flagged when there is no real "
                 "difference; for real pairs that is an estimate with a stated bias, not a guarantee, and the instruments that estimate it assume laps are exchangeable - see calibration.")
    return notes


def _throttle_block(doc: dict, views: dict) -> dict:
    t = doc["throttle"]
    return {"threshold_percent": t["threshold_percent"], "unit": t["unit"],
            "per_driver_whole_lap_share": {c: round(v["whole_lap_full_throttle_share"], 4) for c, v in views.items()},
            "lap_to_lap_p95_share": t["levels"]["98"]["lap_to_lap_p95"], "sensitivity": {lvl: v["median_share"] for lvl, v in t["levels"].items()},
            "note": "Share of lap time at throttle >= 98 percent, median over the common laps. How far it moves with the threshold is shown in `sensitivity`."}


def _reconciliation(doc: dict, line: dict) -> dict:
    v = doc["verification"]
    return {"per_lap_max_abs_error_s": v["reconcile_max_abs_s_persisted_bytes"], "per_lap_max_abs_error_before_rounding_s": v["reconcile_max_abs_s_before_rounding"], "laps_derived": v["laps_derived"], "laps_excluded": v["excluded"],
            "summed_vs_lap_time_difference_s": line.get("difference_between_the_two_s"),
            "note": "Every lap's 25 segment times add up to its lap time (per-lap error above). The headline sums medians, so it need not equal the median of the per-lap differences."}
