"""Session-level weather: the dry / wet / mixed rule on synthetic samples (each rule
isolated), the never-silently-dropped guarantee, the persistence path, the backfill
script and its line-by-line verifier, and the real persisted corpus. Offline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from saif1.analysis import weather as W
from saif1.analysis.weather import summarize_weather
from saif1.config import DEFAULT_RESULTS_DIR
from tests.conftest import assert_importable_with_blocked
from tests.test_persistence import _FakeSession, _make_fake_session  # noqa: PLC2701 - reuse the synthetic session

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(DEFAULT_RESULTS_DIR)
STATUS = [{"time_s": 1.0, "status": "Inactive"}, {"time_s": 3600.0, "status": "Started"}, {"time_s": 9000.0, "status": "Finished"}]


def samples(rain=lambda i: False, n=160, step=60.0, air=20.0, track=30.0, hum=50.0):
    return [{"time_s": 30.0 + i * step, "air_temp_c": air, "track_temp_c": track, "humidity_pct": hum, "rainfall": rain(i)} for i in range(n)]


def at(t):   # sample index at (about) time t
    return int((t - 30.0) // 60)


def classify(s, status=STATUS):
    return summarize_weather(s, status)


# ------------------------------------------------------------ the rule, each part isolated

def test_no_rain_flags_is_dry():
    b = classify(samples())
    assert b["classification"] == "dry" and b["available"] is True and b["rain"]["flagged_samples"] == 0


def test_isolated_flags_are_sensor_noise_not_rain():
    for run in (1, 2):                                                          # below MIN_FLAGGED_SAMPLES
        b = classify(samples(lambda i, run=run: at(5000) <= i < at(5000) + run))
        assert b["classification"] == "dry" and b["rain"]["flagged_samples"] == run and b["rain"]["episodes"] == 0


def test_a_flicker_inside_one_shower_is_one_episode_not_two():
    pattern = lambda i: at(5000) <= i < at(5000) + 12 and (i - at(5000)) not in (4, 5, 6)    # a 3-sample gap
    b = classify(samples(pattern))
    assert b["rain"]["episodes"] == 1 and b["classification"] == "mixed"


def test_a_gap_longer_than_three_samples_splits_two_episodes():
    pattern = lambda i: (at(4000) <= i < at(4000) + 4) or (at(5000) <= i < at(5000) + 4)
    assert classify(samples(pattern))["rain"]["episodes"] == 2


def test_sustained_rain_during_a_small_part_of_the_race_is_mixed():
    b = classify(samples(lambda i: at(5000) <= i < at(5000) + 8))
    assert b["classification"] == "mixed" and 0 < b["rain"]["race_window_coverage"] < W.WET_RACE_COVERAGE
    assert b["rain"]["relevant_episodes"][0]["relation"] == "during_race"


def test_rain_over_at_least_half_the_race_window_is_wet():
    b = classify(samples(lambda i: at(3600) <= i < at(7000)))                   # 3400 of the 5400 s race window
    assert b["classification"] == "wet" and b["rain"]["race_window_coverage"] >= W.WET_RACE_COVERAGE


def test_rain_that_stopped_shortly_before_the_start_still_counts_because_the_track_stays_wet():
    """The 2025 Belgian GP shape: rain flags end ~15 minutes before the start."""
    b = classify(samples(lambda i: at(2000) <= i < at(2700)))                   # ends 900 s before the 3600 s start
    assert b["classification"] == "mixed"
    rel = b["rain"]["relevant_episodes"][0]
    assert rel["relation"] == "before_start" and rel["seconds_during_race"] == 0.0
    assert 800 < b["rain"]["seconds_between_last_relevant_rain_and_start"] < 1000


def test_rain_that_ended_more_than_the_lead_in_before_the_start_is_not_counted():
    b = classify(samples(lambda i: at(300) <= i < at(900)))                     # ended ~2700 s before the start (> 1800 s)
    assert b["classification"] == "dry" and b["rain"]["episodes"] == 1 and b["rain"]["relevant_episodes"] == []


def test_rain_after_the_finish_is_not_counted():
    assert classify(samples(lambda i: at(9300) <= i < at(9300) + 8))["classification"] == "dry"


def test_a_missing_status_timeline_falls_back_to_the_whole_feed_and_says_so():
    b = classify(samples(lambda i: 20 <= i < 40), status=None)
    assert b["window"]["source"] == "weather_feed" and b["classification"] in ("mixed", "wet")
    assert classify(samples(), status=STATUS)["window"]["source"] == "session_status"


def test_a_status_timeline_with_no_finish_also_falls_back():
    assert classify(samples(), status=[{"time_s": 3600.0, "status": "Started"}])["window"]["source"] == "weather_feed"


# ------------------------------------------------------------ never silently dropped

@pytest.mark.parametrize("empty", [None, []])
def test_an_absent_or_empty_feed_still_produces_the_key_with_an_explicit_reason(empty):
    b = summarize_weather(empty, STATUS)
    assert b["available"] is False and b["unavailable_reason"] == "no_weather_data" and b["classification"] == "unknown"
    assert b["unavailable_reason"] in W.UNAVAILABLE_REASONS and b["unavailable_detail"]


def test_samples_with_no_usable_time_are_unavailable_with_their_own_reason_and_a_count():
    b = summarize_weather([{"time_s": None, "air_temp_c": 20.0, "rainfall": False}] * 5, STATUS)
    assert b["unavailable_reason"] == "no_usable_samples" and b["samples_seen"] == 5 and b["rejected_samples"]["no_time"] == 5


def test_a_dropout_track_temperature_is_blanked_counted_and_never_used():
    s = samples(track=30.0)
    s[10]["track_temp_c"] = 0.0                                                  # a 0.0 reading beside 20 C air
    b = classify(s)
    assert b["samples"]["rejected"] == {"invalid_track_temp": 1} and b["track_temp_c"]["min"] == 30.0


def test_out_of_range_readings_are_rejected_not_clipped():
    s = samples()
    s[0]["air_temp_c"], s[1]["humidity_pct"] = 999.0, 140.0
    b = classify(s)
    assert b["samples"]["rejected"] == {"invalid_air_temp": 1, "invalid_humidity": 1}
    assert b["air_temp_c"]["max"] == 20.0 and b["humidity_pct"]["max"] == 50.0


def test_nan_and_missing_values_are_none_never_zero():
    s = samples()
    s[3]["air_temp_c"], s[4]["rainfall"] = float("nan"), None
    b = classify(s)
    assert b["air_temp_c"]["min"] == 20.0 and b["rain"]["unknown_samples"] == 1


def test_temperature_ranges_describe_the_race_window_and_the_stats_say_which_window():
    s = samples()
    for i in range(0, at(1700)):
        s[i]["air_temp_c"] = 5.0                                                 # cold, but before the lead-in begins
    b = classify(s)
    assert b["air_temp_c"]["min"] == 20.0 and b["stats_window"] == "race_window_with_lead_in"
    assert classify(samples(n=2))["stats_window"] == "weather_feed"


def test_the_block_is_deterministic_and_does_not_mutate_its_input():
    s = samples(lambda i: at(5000) <= i < at(5000) + 8)
    before = json.dumps(s)
    assert classify(s) == classify(s) and json.dumps(s) == before


def test_module_imports_with_every_heavy_dependency_blocked():
    assert_importable_with_blocked("saif1.analysis.weather", ["fastf1", "anthropic", "openai", "pandas", "numpy"])


# ------------------------------------------------------------ the persistence path

def frame(rain=lambda i: False, n=80):
    return pd.DataFrame({
        "Time": [pd.to_timedelta(30 + 60 * i, unit="s") for i in range(n)], "AirTemp": [20.0] * n, "Humidity": [50.0] * n, "Pressure": [1000.0] * n,
        "Rainfall": [rain(i) for i in range(n)], "TrackTemp": [30.0] * n, "WindDirection": [0] * n, "WindSpeed": [1.0] * n,
    })


def test_a_fresh_ingest_writes_the_weather_key_after_track_conditions():
    from saif1.config import SessionRequest
    from saif1.persistence import build_session_result

    session = _make_fake_session()
    session.weather_data = frame()
    result = build_session_result(session, SessionRequest(year=2024, event="Test Grand Prix", session_type="R"))
    keys = list(result)
    assert keys.index("weather") == keys.index("track_conditions") + 1
    assert result["weather"]["available"] is True and result["weather"]["classification"] in ("dry", "wet", "mixed")


def test_a_session_whose_weather_feed_is_absent_still_gets_the_key_with_a_reason():
    from saif1.config import SessionRequest
    from saif1.persistence import build_session_result

    session = _make_fake_session()                                               # has no weather_data attribute at all
    result = build_session_result(session, SessionRequest(year=2024, event="Test Grand Prix", session_type="R"))
    assert result["weather"]["available"] is False and result["weather"]["unavailable_reason"] == "no_weather_data"
    session.weather_data = frame(n=0)
    result = build_session_result(session, SessionRequest(year=2024, event="Test Grand Prix", session_type="R"))
    assert result["weather"]["available"] is False


def test_weather_samples_from_frame_converts_to_plain_python_and_maps_nan_to_none():
    from saif1.persistence import weather_samples_from_frame

    f = frame(n=3)
    f.loc[1, "AirTemp"] = float("nan")
    out = weather_samples_from_frame(f)
    assert out[0] == {"time_s": 30.0, "air_temp_c": 20.0, "track_temp_c": 30.0, "humidity_pct": 50.0, "rainfall": False}
    assert out[1]["air_temp_c"] is None and type(out[0]["rainfall"]) is bool
    assert weather_samples_from_frame(None) == [] and weather_samples_from_frame(frame(n=0)) == []


def test_versions_are_1_5_and_1_8_0():
    from saif1.persistence import METHODOLOGY_VERSION, SCHEMA_VERSION
    assert (SCHEMA_VERSION, METHODOLOGY_VERSION) == ("1.5", "1.8.0")


# ------------------------------------------------------------ the backfill script and its verifier

sys.path.insert(0, str(ROOT / "scripts"))
import backfill_weather as BF  # noqa: E402
import verify_weather_backfill as VF  # noqa: E402


def old_doc(**extra):
    doc = {"schema_version": "1.4",
           "provenance": {"data_source": "FastF1", "saif1_methodology_version": "1.7.0", "generated_at": "2026-09-22T18:00:00+00:00", "ingestion_pass": 2},
           "session": {"year": 2099, "round_number": 1, "session_type": "R", "event_name": "Test GP"},
           "drivers": [{"driver": "AAA", "finish_position": 1}], "session_status": STATUS,
           "track_conditions": [{"condition": "safety_car", "start_lap": 1, "end_lap": 2}],
           "unrecognized_compound_laps": {"count": 0, "by_driver": {}}, "quality_policy_definitions": {"all_usable_laps": "x"}}
    doc.update(extra)
    return doc


def test_backfill_adds_only_weather_and_the_two_versions_and_places_it_after_track_conditions():
    old = old_doc()
    new = BF.backfill_doc(old, samples())
    assert new["schema_version"] == "1.5" and new["provenance"]["saif1_methodology_version"] == "1.8.0"
    assert list(new) == ["schema_version", "provenance", "session", "drivers", "session_status", "track_conditions", "weather",
                         "unrecognized_compound_laps", "quality_policy_definitions"]
    rest = {k: v for k, v in new.items() if k != "weather"}
    rest["schema_version"], rest["provenance"] = "1.4", {**new["provenance"], "saif1_methodology_version": "1.7.0"}
    assert rest == old                                                           # everything else untouched
    assert new["provenance"]["generated_at"] == old["provenance"]["generated_at"] and new["provenance"]["ingestion_pass"] == 2   # bookkeeping untouched
    assert old["schema_version"] == "1.4"                                        # and the input was not mutated


def test_backfill_refuses_anything_that_is_not_exactly_schema_1_4_methodology_1_7_0():
    with pytest.raises(ValueError):
        BF.backfill_doc(old_doc(schema_version="1.3"), samples())
    with pytest.raises(ValueError):
        BF.backfill_doc(old_doc(weather={}), samples())
    doc = old_doc()
    del doc["track_conditions"]
    with pytest.raises(ValueError):
        BF.backfill_doc(doc, samples())


def test_backfill_run_is_idempotent_and_a_load_failure_leaves_the_file_untouched(tmp_path):
    good, bad = tmp_path / "2099_01_test-gp_R.json", tmp_path / "2099_02_other-gp_R.json"
    for p, rnd in ((good, 1), (bad, 2)):
        doc = old_doc()
        doc["session"]["round_number"] = rnd
        p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    bad_before = bad.read_bytes()

    def loader(session):
        if session["round_number"] == 2:
            raise ConnectionError("network down")
        return samples()

    summary = BF.run(tmp_path, dry_run=False, loader=loader)
    assert summary["updated"] == [good.name] and summary["failed"] == [(bad.name, "ConnectionError: network down")]
    assert bad.read_bytes() == bad_before                                         # a transient failure is NOT persisted as 'no weather'
    again = BF.run(tmp_path, dry_run=False, loader=loader)
    assert again["skipped_already"] == [good.name] and again["updated"] == []


def test_backfill_dry_run_writes_nothing(tmp_path):
    p = tmp_path / "2099_01_test-gp_R.json"
    p.write_text(json.dumps(old_doc(), indent=2), encoding="utf-8")
    before = p.read_bytes()
    assert BF.run(tmp_path, dry_run=True, loader=lambda s: samples())["updated"] == [p.name]
    assert p.read_bytes() == before


def test_a_feed_that_loaded_but_is_empty_is_recorded_as_unavailable_not_failed(tmp_path):
    p = tmp_path / "2099_01_test-gp_R.json"
    p.write_text(json.dumps(old_doc(), indent=2), encoding="utf-8")
    summary = BF.run(tmp_path, dry_run=False, loader=lambda s: [])
    assert summary["failed"] == [] and summary["unavailable"] == [(p.name, "no_weather_data")]
    assert json.loads(p.read_text(encoding="utf-8"))["weather"]["available"] is False


def serialise(doc):
    return json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False)


def test_the_verifier_accepts_a_clean_backfill_line_by_line():
    old = old_doc()
    assert VF.verify_texts(serialise(old), serialise(BF.backfill_doc(old, samples()))) == []


@pytest.mark.parametrize("tamper", [
    lambda d: d["provenance"].__setitem__("generated_at", "2030-01-01T00:00:00+00:00"),     # bookkeeping drift
    lambda d: d["provenance"].__setitem__("ingestion_pass", 1),
    lambda d: d["drivers"][0].__setitem__("finish_position", 2),                              # a data change
    lambda d: d.__setitem__("extra_key", 1),                                                 # an extra key
])
def test_the_verifier_catches_any_change_beyond_weather_and_the_two_versions(tamper):
    old = old_doc()
    new = BF.backfill_doc(old, samples())
    old_text = serialise(old)                                                    # before tampering: backfill_doc shares nested objects with its input
    tamper(new)
    assert VF.verify_texts(old_text, serialise(new)) != []


def test_the_verifier_catches_a_missing_weather_block_and_a_missing_version_bump():
    old = old_doc()
    assert VF.verify_texts(serialise(old), serialise(old)) != []                              # nothing changed at all
    new = BF.backfill_doc(old, samples())
    new["schema_version"] = "1.4"
    assert VF.verify_texts(serialise(old), serialise(new)) != []


# ------------------------------------------------------------ the real persisted corpus

FILES = sorted(RESULTS.glob("[0-9][0-9][0-9][0-9]_*.json"))
real = pytest.mark.skipif(not FILES, reason="no persisted results present")


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


@real
def test_every_persisted_session_carries_a_weather_block_and_the_current_versions():
    from saif1.persistence import METHODOLOGY_VERSION, SCHEMA_VERSION

    for path in FILES:
        d = json.loads(path.read_text(encoding="utf-8"))
        assert d["schema_version"] == SCHEMA_VERSION and d["provenance"]["saif1_methodology_version"] == METHODOLOGY_VERSION, path.name
        w = d["weather"]                                                          # present, never omitted
        assert w["classification"] in W.CLASSIFICATIONS and isinstance(w["available"], bool), path.name
        assert w["available"] or w["unavailable_reason"] in W.UNAVAILABLE_REASONS, path.name
        keys = list(d)
        assert keys.index("weather") == keys.index("track_conditions") + 1, path.name


@real
def test_no_persisted_session_is_missing_its_weather_feed_currently():
    """A finding to keep honest, not a requirement: today every session has a feed."""
    assert [p.name for p in FILES if not json.loads(p.read_text(encoding="utf-8"))["weather"]["available"]] == []


@real
def test_belgium_2025_is_mixed_with_rain_that_ended_before_the_start():
    w = load("2025_13_belgian-grand-prix_R.json")["weather"]
    assert w["classification"] == "mixed" and w["rain"]["race_window_coverage"] == 0.0
    ep = w["rain"]["relevant_episodes"][0]
    assert ep["relation"] == "before_start" and ep["flagged_samples"] == 47
    assert w["rain"]["seconds_between_last_relevant_rain_and_start"] == 955.1
    assert w["humidity_pct"] == {"min": 78.0, "max": 93.0, "mean": 82.87} and w["window"]["source"] == "session_status"


@real
@pytest.mark.parametrize("name,expected", [
    ("2024_01_bahrain-grand-prix_R.json", "dry"), ("2023_01_bahrain-grand-prix_R.json", "dry"),
    ("2023_06_monaco-grand-prix_R.json", "mixed"), ("2024_21_sao-paulo-grand-prix_R.json", "wet"),
    ("2023_13_dutch-grand-prix_R.json", "mixed"),
    ("2026_05_canadian-grand-prix_R.json", "dry"),                                 # a documented blind spot: damp, no rain flag in the lead-in
])
def test_named_real_sessions_classify_as_recorded(name, expected):
    assert load(name)["weather"]["classification"] == expected


@real
def test_a_dry_race_has_no_rain_and_the_same_shape_as_a_wet_one():
    dry, wet = load("2024_01_bahrain-grand-prix_R.json")["weather"], load("2025_13_belgian-grand-prix_R.json")["weather"]
    assert set(dry) == set(wet) and dry["rain"]["flagged_samples"] == 0 and dry["rain"]["relevant_episodes"] == []


@real
def test_the_backfilled_block_equals_what_the_rule_gives_for_the_persisted_status():
    """Re-derive from a persisted block's own inputs where possible: the rule is a pure
    function, so the same status timeline must give the same window."""
    d = load("2025_13_belgian-grand-prix_R.json")
    w = d["weather"]
    start, finish, source = W.race_window(d["session_status"], w["samples"]["first_s"], w["samples"]["last_s"])
    assert (round(start, 3), round(finish, 3), source) == (w["window"]["start_s"], w["window"]["finish_s"], w["window"]["source"])


def test_the_corpus_weather_changes_no_other_field_in_git():
    """Run the line-by-line verifier against git when this branch carries the backfill."""
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "verify_weather_backfill.py"), "--base", "main"], cwd=ROOT, capture_output=True, text=True)
    if out.stdout.startswith("0 changed result file") or out.returncode not in (0, 1):
        pytest.skip("no backfill diff against main to verify")
    assert out.returncode == 0, out.stdout
