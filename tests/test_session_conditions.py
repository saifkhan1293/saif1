"""The wet-tyre evidence beside `weather` on the session endpoint, and the `few_usable_laps` caveat.

RULING (2026-12-02): the tyre evidence is served at response time, computed from stints by the SAME code /compare uses; nothing is stored, nothing is
re-ingested, `weather.classification` never changes, tyres may CONTRADICT a `dry` verdict and may never assert or remove one, and Python ships a machine
enum plus counts, never a sentence. Each of those is a test below.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import pytest

from saif1 import comparison as cmp
from saif1 import thresholds

ROOT = Path(__file__).resolve().parents[1]
RESULTS = sorted(glob.glob(str(ROOT / "data" / "results" / "[0-9][0-9][0-9][0-9]_*.json")))
needs_results = pytest.mark.skipif(not RESULTS, reason="no persisted results present")


def _doc(classification, wet_stints=0, available=True, pace=None):
    stints = [{"driver": "AAA", "compound": "MEDIUM"}] + [{"driver": f"W{i:02d}", "compound": "INTERMEDIATE"} for i in range(wet_stints)]
    weather = {"available": available, "classification": classification if available else "unknown", "unavailable_reason": None if available else "no_weather_data"}
    return {"weather": weather, "stints": stints, "race_pace": pace or {"representative_race_pace": [], "green_flag_pace": []}}


# ---- the contradiction, and its asymmetry ----

@pytest.mark.parametrize("classification, wet, kind", [
    ("dry", 0, None),                                    # nothing recorded, nobody on wet tyres: no finding
    ("dry", 1, "wet_tyres_in_dry_classification"),       # ONE wet stint contradicts a dry verdict (deliberately not a percentage)
    ("dry", 40, "wet_tyres_in_dry_classification"),
    ("mixed", 0, "track_changed_state"),
    ("mixed", 5, "track_changed_state"),                 # wet tyres add nothing to a verdict that already says the track changed
    ("wet", 0, "wet_session"),
    ("wet", 30, "wet_session"),
])
def test_wet_tyres_can_only_contradict_a_dry_verdict(classification, wet, kind):
    facts = cmp.conditions_facts(_doc(classification, wet))
    assert facts["kind"] == kind and facts["weather_classification"] == classification


def test_tyres_never_produce_a_dry_and_never_move_the_stored_classification():
    for classification in ("dry", "mixed", "wet"):
        for wet in (0, 3, 40):
            facts = cmp.conditions_facts(_doc(classification, wet))
            assert facts["weather_classification"] == classification          # the feed's verdict is reported as stored, whatever the tyres say
    unknown = cmp.conditions_facts(_doc("dry", 0, available=False))
    assert unknown["weather_classification"] == "unknown" and unknown["kind"] == "conditions_unknown"
    assert cmp.conditions_facts(_doc("dry", 50, available=False))["weather_classification"] == "unknown"     # wet tyres do not turn an unknown into a dry or a wet


def test_a_missing_or_malformed_weather_block_is_unknown_not_dry():
    for weather in (None, {}, "dry", {"available": True, "classification": "damp"}):
        doc = {"weather": weather, "stints": []}
        assert cmp.conditions_facts(doc)["kind"] == "conditions_unknown", weather
    assert cmp.conditions_facts({"stints": []})["kind"] == "conditions_unknown"


# ---- one implementation, two endpoints ----

def test_compare_and_the_session_endpoint_are_built_from_the_same_facts():
    for classification in ("dry", "mixed", "wet"):
        for wet in (0, 2):
            doc = _doc(classification, wet)
            facts = cmp.conditions_facts(doc, ["AAA", "W00"])
            block = cmp.conditions_block(doc, ["AAA", "W00"])
            session = cmp.session_conditions(doc)
            for key in ("weather_available", "weather_classification", "weather_unavailable_reason", "wet_tyre_stints", "wet_tyre_drivers"):
                assert block[key] == facts[key] == session[key]
            assert (block["caveat"] or {}).get("kind") == session["kind"] == facts["kind"]


@needs_results
def test_on_every_persisted_session_the_two_endpoints_agree_and_the_stored_weather_is_untouched():
    for path in RESULTS:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        codes = [r["driver"] for r in doc.get("race_pace", {}).get("representative_race_pace", [])][:2]
        if len(codes) < 2:
            continue
        session, block = cmp.session_conditions(doc), cmp.conditions_block(doc, codes)
        assert (block["caveat"] or {}).get("kind") == session["kind"], path
        assert session["wet_tyre_stints"] == block["wet_tyre_stints"] and session["wet_tyre_drivers"] == block["wet_tyre_drivers"], path
        assert session["weather_classification"] == (doc["weather"].get("classification") if doc["weather"].get("available") else "unknown"), path


def test_the_api_module_holds_no_wet_tyre_logic_of_its_own():
    src = (ROOT / "src" / "saif1" / "api" / "app.py").read_text(encoding="utf-8")
    for needle in ("INTERMEDIATE", "WET_COMPOUNDS", '"WET"', "wet_tyre"):
        assert needle not in src, f"{needle!r} in api/app.py: the endpoint must call saif1.comparison, not decide this itself"
    assert "session_conditions" in src


@needs_results
def test_the_three_sessions_that_were_dry_on_wet_tyres_carry_the_contradiction():
    expected = {"2026_20_sao-paulo-grand-prix_R": (41, 21), "2026_16_bahrain-grand-prix_R": (16, 15), "2026_05_canadian-grand-prix_R": (7, 7)}
    for stem, (stints, drivers) in expected.items():
        path = ROOT / "data" / "results" / f"{stem}.json"
        if not path.exists():
            pytest.skip(f"{stem} not present")
        doc = json.loads(path.read_text(encoding="utf-8"))
        c = cmp.session_conditions(doc)
        assert doc["weather"]["classification"] == "dry" and c["weather_classification"] == "dry", stem
        assert c["kind"] == "wet_tyres_in_dry_classification" and c["wet_tyre_stints"] == stints and len(c["wet_tyre_drivers"]) == drivers, stem


@needs_results
def test_across_the_corpus_the_contradiction_fires_only_where_a_dry_session_used_wet_tyres():
    fired, dry_with_wet = [], []
    for path in RESULTS:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        c = cmp.session_conditions(doc)
        if c["kind"] == "wet_tyres_in_dry_classification":
            fired.append(Path(path).name)
        if doc["weather"].get("classification") == "dry" and c["wet_tyre_stints"]:
            dry_with_wet.append(Path(path).name)
    assert fired == dry_with_wet and len(fired) >= 3


# ---- no prose from Python ----

def test_the_session_conditions_contain_only_enums_counts_and_driver_codes():
    doc = _doc("dry", 2, pace={"representative_race_pace": [{"driver": "AAA", "usable_laps": 4}], "green_flag_pace": []})
    c = cmp.session_conditions(doc)
    allowed_strings = {"dry", "mixed", "wet", "unknown", "wet_tyres_in_dry_classification", "track_changed_state", "wet_session", "conditions_unknown",
                       "few_usable_laps", "no_weather_data", "no_usable_samples", "AAA", "W00", "W01"}

    def strings(o):
        if isinstance(o, str):
            yield o
        elif isinstance(o, dict):
            for k, v in o.items():
                assert k.replace("_", "").isalnum(), k                       # keys are field names, not sentences
                yield from strings(v)
        elif isinstance(o, list):
            for v in o:
                yield from strings(v)
    assert set(strings(c)) <= allowed_strings
    assert "caveat" not in c and "text" not in json.dumps(c)


# ---- few_usable_laps ----

def test_the_threshold_is_the_one_project_wide_number():
    from saif1 import track_map
    from saif1.analysis import minisectors
    assert cmp.MIN_USABLE_LAPS == thresholds.MIN_COMMON_LAPS == track_map.MIN_COMMON_LAPS == minisectors.MIN_COMMON_LAPS == 10


@pytest.mark.parametrize("usable, flagged", [(0, False), (1, True), (2, True), (9, True), (10, False), (11, False), (None, False)])
def test_few_usable_laps_flags_one_up_to_the_threshold_exclusive(usable, flagged):
    out = cmp.sample_caveat({"AAA": usable})
    assert (out is not None) is flagged
    if flagged:
        assert out == {"kind": "few_usable_laps", "threshold": 10, "drivers": [{"driver": "AAA", "usable_laps": usable}]}


def test_few_usable_laps_never_counts_a_boolean_as_a_lap():
    assert cmp.sample_caveat({"AAA": True}) is None


def _pair_doc(laps_a, laps_b):
    row = lambda code, n: {"driver": code, "policy": "representative_race_pace", "median_lap_time_s": 90.0, "mean_lap_time_s": 90.5, "best_lap_time_s": 89.0, "usable_laps": n, "total_laps": 20}
    green = lambda code, n: {**row(code, n), "policy": "green_flag_pace"}
    return {"session": {}, "weather": {"available": True, "classification": "dry"}, "stints": [],
            "drivers": [{"driver": "AAA", "team": "X"}, {"driver": "BBB", "team": "Y"}],
            "race_pace": {"representative_race_pace": [row("AAA", laps_a), row("BBB", laps_b)], "green_flag_pace": [green("AAA", laps_a), green("BBB", laps_b)]}}


def test_a_few_usable_laps_pair_keeps_its_median_and_gains_the_caveat():
    out = cmp.compare_drivers(_pair_doc(3, 40), "AAA", "BBB")
    policy = out["pairs"][0]["policies"]["representative_race_pace"]
    assert policy["median_difference_s"] == 0.0 and policy["faster_by_median"] == "level"          # the median is still published: this is a caveat, not a suppression
    assert policy["sample_caveat"] == {"kind": "few_usable_laps", "threshold": 10, "drivers": [{"driver": "AAA", "usable_laps": 3}]}
    assert out["pace"]["few_usable_laps_threshold"] == 10
    clean = cmp.compare_drivers(_pair_doc(30, 40), "AAA", "BBB")["pairs"][0]["policies"]["representative_race_pace"]
    assert clean["sample_caveat"] is None
    both = cmp.compare_drivers(_pair_doc(2, 9), "AAA", "BBB")["pairs"][0]["policies"]["representative_race_pace"]["sample_caveat"]
    assert [d["driver"] for d in both["drivers"]] == ["AAA", "BBB"]


def test_the_session_endpoint_flags_the_same_drivers_as_compare():
    doc = _pair_doc(3, 40)
    session = cmp.session_conditions(doc)["sample_caveats"]
    pair = cmp.compare_drivers(doc, "AAA", "BBB")["pairs"][0]["policies"]
    for policy in cmp.POLICIES:
        assert session[policy] == pair[policy]["sample_caveat"]


@needs_results
def test_few_usable_laps_over_the_corpus_reproduces_the_measured_counts():
    rows = flagged = very_few = 0
    for path in RESULTS:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        for r in (doc.get("race_pace") or {}).get("representative_race_pace", []):
            if r.get("median_lap_time_s") is None:
                continue
            rows += 1
            if cmp.sample_caveat({r["driver"]: r.get("usable_laps")}):
                flagged += 1
                very_few += r["usable_laps"] <= 3
    assert rows > 2000 and flagged > 0
    assert 0.03 < flagged / rows < 0.07 and very_few > 0            # about one published median in twenty rests on fewer than ten laps
    belgium = ROOT / "data" / "results" / "2023_12_belgian-grand-prix_S.json"
    if belgium.exists():
        out = cmp.session_conditions(json.loads(belgium.read_text(encoding="utf-8")))["sample_caveats"]["representative_race_pace"]
        assert out is not None and len(out["drivers"]) >= 15       # the whole field of that session sits at 6-7 usable laps


# ---- the coverage threshold ----

def test_the_wet_coverage_threshold_is_the_rules_own_and_is_only_served_for_files_that_rule_classified():
    from saif1.analysis import weather as wx
    current = {"weather": {"available": True, "classification": "mixed", "rule": wx.WEATHER_RULE_VERSION}, "stints": []}
    assert cmp.session_conditions(current)["wet_race_coverage_threshold"] == wx.WET_RACE_COVERAGE == 0.5
    for weather in ({"available": True, "classification": "mixed", "rule": "rain_episodes_v0"}, {"available": True, "classification": "mixed"},
                    {"available": False, "classification": "unknown", "rule": wx.WEATHER_RULE_VERSION}, None):
        assert cmp.session_conditions({"weather": weather, "stints": []})["wet_race_coverage_threshold"] is None, weather


def test_the_threshold_is_not_added_to_the_compare_conditions():
    assert "wet_race_coverage_threshold" not in cmp.conditions_block(_doc("mixed"), ["AAA", "BBB"])


@needs_results
def test_on_every_persisted_session_the_served_threshold_agrees_with_the_stored_verdict():
    checked = 0
    for path in RESULTS:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        threshold, weather = cmp.session_conditions(doc)["wet_race_coverage_threshold"], doc.get("weather") or {}
        if threshold is None or weather.get("classification") not in ("mixed", "wet"):
            continue
        coverage = weather["rain"]["race_window_coverage"]            # stored rounded to 3 dp; the rule compares the unrounded value, hence the half-unit margin
        assert coverage >= threshold - 0.0005 if weather["classification"] == "wet" else coverage <= threshold + 0.0005, path
        checked += 1
    assert checked >= 10


# ---- track_state: was the TRACK wet, as distinct from was rain recorded (ruling 2026-12-24) ----


def _doc_with_laps(classification, wet_laps, dry_laps, coverage=0.0, available=True):
    stints = []
    if dry_laps:
        stints.append({"driver": "AAA", "compound": "MEDIUM", "stint_length": dry_laps})
    if wet_laps:
        stints.append({"driver": "BBB", "compound": "INTERMEDIATE", "stint_length": wet_laps})
    weather = {
        "available": available,
        "classification": classification if available else "unknown",
        "unavailable_reason": None if available else "no_weather_data",
        "rain": {"race_window_coverage": coverage},
    }
    return {"weather": weather, "stints": stints, "race_pace": {"representative_race_pace": [], "green_flag_pace": []}}


@pytest.mark.parametrize("stored", ["dry", "mixed", "wet", "unknown"])
@pytest.mark.parametrize("coverage", [0.0, 0.2, 0.5, 1.0])
@pytest.mark.parametrize("share", [0.0, 0.1, 0.5, 1.0])
def test_track_state_never_downgrades_the_stored_verdict(stored, coverage, share):
    """THE safety property. Tyre evidence may escalate dry -> mixed -> wet and may never move the other way:
    wet tyres on a dry track is essentially never a free choice, slicks in light rain is routine. A downgrade
    would let the tyres bury the feed's verdict, which is the failure mode option C was rejected for."""
    rank = {"dry": 0, "mixed": 1, "wet": 2}
    got = cmp.track_state(stored, coverage, share)
    if stored == "unknown":
        assert got == "unknown", "no usable weather means the tyres alone do not establish the track state"
    else:
        assert rank[got] >= rank[stored], f"{stored} was downgraded to {got}"


def test_track_state_never_invents_wet_from_nothing():
    """No rain and no wet tyres is dry, whatever else is going on. track_state must not manufacture a verdict."""
    assert cmp.track_state("dry", 0.0, 0.0) == "dry"
    assert cmp.track_state("dry", None, None) == "dry"


@pytest.mark.parametrize("share,expected", [
    (cmp.WET_LAP_SHARE_FOR_WET - 0.01, "mixed"),
    (cmp.WET_LAP_SHARE_FOR_WET, "wet"),
    (cmp.WET_LAP_SHARE_FOR_WET + 0.01, "wet"),
])
def test_the_wet_bar_is_inclusive_at_the_threshold(share, expected):
    assert cmp.track_state("dry", 0.0, share) == expected


def test_any_wet_tyre_use_at_all_lifts_a_dry_session_to_mixed():
    """Canada 2026 ran 1.2% of its laps on wets with zero rain flagged. It is not a dry race, and `mixed` is
    the honest label: the bar for leaving `dry` is any wet-tyre use, not a share."""
    assert cmp.track_state("dry", 0.0, 0.001) == "mixed"


@needs_results
def test_track_state_is_never_written_into_the_persisted_artifact():
    """Rule 1 of the ruling, and the three-layer rule behind it: the stored file holds no tyre-derived verdict.
    It is computed per request or it is not computed at all."""
    for path in RESULTS:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        assert "track_state" not in (doc.get("weather") or {}), path
        assert "track_state" not in doc, path
        assert "conditions" not in doc, f"{path}: the response-time block must not be persisted"


@needs_results
def test_the_three_contradicting_sessions_stop_reading_as_dry():
    """São Paulo 2026 R20, Sepang 2026 R16 (named Bahrain) and Canada 2026 R5 are classified `dry` by the feed
    and were run partly on wet tyres. Each must leave `dry` without the stored verdict being touched."""
    seen = {}
    for path in RESULTS:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        s = doc.get("session", {})
        key = (s.get("year"), s.get("round_number"), s.get("session_type"))
        if key in {(2026, 20, "R"), (2026, 16, "R"), (2026, 5, "R")}:
            facts = cmp.conditions_facts(doc)
            seen[key] = facts
            assert facts["weather_classification"] == "dry", f"{key}: premise changed - re-read the ruling"
            assert facts["track_state"] == "mixed", f"{key}: got {facts['track_state']}"
    assert len(seen) == 3, f"expected all three sessions in the corpus, found {sorted(seen)}"


@needs_results
def test_the_threshold_still_sits_in_a_gap_no_session_falls_into():
    """WET_LAP_SHARE_FOR_WET was read off the data, not chosen: measured 2026-12-24, no session's wet-lap share
    lands between 36.3% and 66.5%, so any threshold in ~40-65% gives the same partition. If an ingest ever puts
    a session inside that gap the constant becomes a judgement call, and this test says so rather than letting
    it pass unnoticed. Fix by re-measuring and documenting, never by nudging the number."""
    shares = []
    for path in RESULTS:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        share = cmp.conditions_facts(doc)["wet_tyre_lap_share"]
        if share:
            shares.append((share, Path(path).name))
    assert shares, "no session uses wet tyres - the corpus premise changed"
    inside = [(round(s, 3), n) for s, n in shares if 0.40 < s < 0.65]
    assert not inside, f"a session now falls in the gap the threshold was read from: {inside}"
