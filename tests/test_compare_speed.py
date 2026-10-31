"""The `speed` block of /compare: the main speed trap (st) for the requested drivers, copied from the persisted
`speed_traps`, with the regime beside it. Offline."""

from __future__ import annotations

import json

from saif1.comparison import POLICIES, SPEED_NOTE, compare_drivers
from tests.test_comparison import RESULTS, make_doc, pace, real


def st(laps=50, carried=5, median=300.0, maximum=310.0):
    return {"laps": laps, "carried_forward": carried, "median_kmh": median, "max_kmh": maximum}


def speed_traps_doc(rows, regime=("deduplicated", 154, 0), available=True):
    """rows: {driver: {"st": {...}, "policy_laps": n}}; the same rows for both policies unless overridden."""
    def block(policy):
        out = [{"driver": d, "policy_laps": v.get("policy_laps", v["st"]["laps"]), "st": v["st"], "i1": v["st"], "i2": v["st"], "fl": v["st"]}
               for d, v in rows.items()]
        return {"policy": policy, "drivers": out}
    return {"available": available, "unavailable_reason": None if available else "no laps",
            "feed_regime": {"st": {"regime": regime[0], "gap_count": regime[1], "equal_adjacent_pairs": regime[2]},
                            "i1": {"regime": "mixed", "gap_count": 1, "equal_adjacent_pairs": 1}},
            "policies": [block("representative_race_pace"), block("green_flag_pace")], "definitions": {}}


def with_speed(a=300.0, b=297.0, **kw):
    doc = make_doc()
    doc["speed_traps"] = speed_traps_doc({"AAA": {"st": st(median=a)}, "BBB": {"st": st(median=b, carried=0, laps=48)}}, **kw)
    return doc


def test_the_speed_block_is_main_trap_only_for_the_requested_drivers_in_requested_order():
    r = compare_drivers(with_speed(), "BBB", "AAA")
    s = r["speed"]
    assert s["available"] and s["trap"] == "st" and s["primary_policy"] == "representative_race_pace" and s["primary_statistic"] == "median"
    assert set(s["policies"]) == set(POLICIES) and s["primary_policy"] == r["pace"]["primary_policy"]
    assert [e["driver"] for e in s["policies"]["representative_race_pace"]] == ["BBB", "AAA"]
    assert s["policies"]["representative_race_pace"][0] == {"driver": "BBB", "policy_laps": 48, "laps": 48, "carried_forward": 0, "median_kmh": 297.0, "max_kmh": 310.0}
    assert not {"ranking", "i1", "i2", "fl"} & set(s)


def test_an_unrequested_driver_in_the_persisted_block_never_appears():
    doc = make_doc()
    doc["speed_traps"] = speed_traps_doc({"AAA": {"st": st()}, "BBB": {"st": st()}, "ZZZ": {"st": st(median=1.0)}})
    assert "ZZZ" not in str(compare_drivers(doc, "AAA", "BBB")["speed"])


def test_the_regime_and_its_raw_counts_travel_with_the_figure_unchanged():
    assert compare_drivers(with_speed(regime=("mixed", 108, 1)), "AAA", "BBB")["speed"]["regime"] == {"regime": "mixed", "gap_count": 108, "equal_adjacent_pairs": 1}
    assert compare_drivers(with_speed(), "AAA", "BBB")["speed"]["regime"] == {"regime": "deduplicated", "gap_count": 154, "equal_adjacent_pairs": 0}


def test_there_is_no_marker_object_the_gate_is_regime_plus_each_drivers_carried_forward():
    s = compare_drivers(with_speed(regime=("mixed", 33, 2)), "AAA", "BBB")["speed"]
    assert "marker" not in s
    assert s["regime"]["regime"] == "mixed" and [e["carried_forward"] for e in s["policies"]["representative_race_pace"]] == [5, 0]


def test_the_pair_margin_is_unsigned_names_who_was_higher_and_has_no_signed_difference():
    p = compare_drivers(with_speed(300.0, 297.0), "AAA", "BBB")["speed"]["pairs"][0]
    assert (p["first"], p["second"]) == ("AAA", "BBB")
    q = p["policies"]["representative_race_pace"]
    assert q == {"higher_by_median": "AAA", "margin_median_kmh": 3.0, "not_computable": None}
    swapped = compare_drivers(with_speed(300.0, 297.0), "BBB", "AAA")["speed"]["pairs"][0]["policies"]["representative_race_pace"]
    assert swapped == {"higher_by_median": "AAA", "margin_median_kmh": 3.0, "not_computable": None}      # same fact either way round
    assert not any("difference" in k for k in q)


def test_a_tie_has_no_winner_and_a_zero_margin():
    q = compare_drivers(with_speed(300.0, 300.0), "AAA", "BBB")["speed"]["pairs"][0]["policies"]["representative_race_pace"]
    assert q["higher_by_median"] is None and q["margin_median_kmh"] == 0.0 and q["not_computable"] is None


def test_a_driver_with_no_trap_laps_has_null_speeds_and_makes_the_pair_not_computable_never_zero():
    doc = make_doc()
    doc["speed_traps"] = speed_traps_doc({"AAA": {"st": st()}, "BBB": {"st": st(laps=0, carried=0, median=None, maximum=None), "policy_laps": 0}})
    s = compare_drivers(doc, "AAA", "BBB")["speed"]
    b = s["policies"]["representative_race_pace"][1]
    assert b["laps"] == 0 and b["median_kmh"] is None and b["max_kmh"] is None
    q = s["pairs"][0]["policies"]["representative_race_pace"]
    assert q == {"higher_by_median": None, "margin_median_kmh": None, "not_computable": {"reason": "no_trap_laps", "drivers": ["BBB"]}}


def test_a_requested_driver_missing_from_the_persisted_block_is_zero_laps_not_a_guess():
    doc = make_doc()
    doc["speed_traps"] = speed_traps_doc({"AAA": {"st": st()}})
    s = compare_drivers(doc, "AAA", "BBB")["speed"]
    assert s["policies"]["representative_race_pace"][1]["laps"] == 0 and s["policies"]["representative_race_pace"][1]["median_kmh"] is None
    assert s["pairs"][0]["policies"]["representative_race_pace"]["not_computable"]["drivers"] == ["BBB"]


def test_three_drivers_give_three_speed_pairs_in_the_same_order_as_pairs():
    doc = make_doc(a=("AAA", "Red", 90.0, 90.5), b=("BBB", "Blue", 91.0, 91.2))
    doc["drivers"].append({"driver": "CCC", "full_name": "C", "team": "Green", "grid_position": 3, "finish_position": 3,
                           "status": "Finished", "points": 15, "laps_completed": 57})
    doc["race_pace"]["representative_race_pace"].append(pace("CCC", 92.0, 92.1))
    doc["race_pace"]["green_flag_pace"].append(pace("CCC", 92.1, 92.2))
    doc["lap_exclusions"].append({"driver": "CCC", "laps_recorded": 57, "excluded_laps_detail": [], "policies": {}})
    doc["speed_traps"] = speed_traps_doc({"AAA": {"st": st(median=300.0)}, "BBB": {"st": st(median=298.0)}, "CCC": {"st": st(median=299.0)}})
    r = compare_drivers(doc, "AAA", "BBB", "CCC")
    assert [(p["first"], p["second"]) for p in r["speed"]["pairs"]] == [(p["first"], p["second"]) for p in r["pairs"]]
    assert [p["policies"]["representative_race_pace"]["higher_by_median"] for p in r["speed"]["pairs"]] == ["AAA", "AAA", "CCC"]


def test_a_session_without_the_speed_traps_key_is_unavailable_with_a_reason_and_never_errors():
    s = compare_drivers(make_doc(), "AAA", "BBB")["speed"]
    assert s["available"] is False and s["unavailable_reason"] == "speed_traps_not_persisted"
    assert s["regime"] is None and s["policies"] == {} and s["pairs"] == [] and s["note"] == SPEED_NOTE


def test_an_unavailable_persisted_block_passes_its_reason_through():
    doc = make_doc()
    doc["speed_traps"] = speed_traps_doc({}, available=False)
    s = compare_drivers(doc, "AAA", "BBB")["speed"]
    assert s["available"] is False and s["unavailable_reason"] == "no laps" and s["policies"] == {}


def test_the_values_are_copied_from_the_persisted_block_not_recomputed():
    doc = with_speed()
    doc["speed_traps"]["policies"][1]["drivers"][0]["st"] = st(median=250.0, carried=9, laps=7, maximum=260.0)    # green-flag policy differs
    doc["speed_traps"]["policies"][1]["drivers"][0]["policy_laps"] = 7
    s = compare_drivers(doc, "AAA", "BBB")["speed"]
    assert s["policies"]["green_flag_pace"][0] == {"driver": "AAA", "policy_laps": 7, "laps": 7, "carried_forward": 9, "median_kmh": 250.0, "max_kmh": 260.0}
    assert s["policies"]["representative_race_pace"][0]["median_kmh"] == 300.0


def test_the_note_forbids_the_straight_versus_corner_decomposition():
    assert "cannot be decomposed" in SPEED_NOTE and "not a second verdict" in SPEED_NOTE


@real
def test_real_bahrain_2024_speed_block_matches_the_persisted_file_and_the_documented_example():
    doc = json.loads((RESULTS / "2024_01_bahrain-grand-prix_R.json").read_text(encoding="utf-8"))
    s = compare_drivers(doc, "VER", "PER", "HAM")["speed"]
    assert s["regime"] == doc["speed_traps"]["feed_regime"]["st"]
    persisted = {d["driver"]: d for d in doc["speed_traps"]["policies"][0]["drivers"]}
    for e in s["policies"]["representative_race_pace"]:
        assert e["median_kmh"] == persisted[e["driver"]]["st"]["median_kmh"] and e["carried_forward"] == persisted[e["driver"]]["st"]["carried_forward"]
    got = [(p["first"], p["second"], p["policies"]["representative_race_pace"]["higher_by_median"], p["policies"]["representative_race_pace"]["margin_median_kmh"])
           for p in s["pairs"]]
    assert got == [("VER", "PER", "PER", 5.0), ("VER", "HAM", "HAM", 4.0), ("PER", "HAM", "PER", 1.0)]


@real
def test_every_persisted_session_gives_a_speed_block_for_any_two_drivers():
    for path in sorted(RESULTS.glob("[0-9][0-9][0-9][0-9]_*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        codes = [r["driver"] for r in doc["race_pace"]["representative_race_pace"]][:2]
        s = compare_drivers(doc, *codes)["speed"]
        assert s["available"] and s["regime"]["regime"] in ("complete", "deduplicated", "mixed"), path.name
        assert all(len(v) == 2 for v in s["policies"].values()) and len(s["pairs"]) == 1
