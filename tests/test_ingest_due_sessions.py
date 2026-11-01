"""scripts/ingest_due_sessions.py: due-ness (state-based, self-healing), the
version guards, the content-diff / no-noise-commit rule, per-session failure
isolation, and the no-secrets requirement. All offline - no live FastF1 calls.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as NS

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ingest_due_sessions", ROOT / "scripts" / "ingest_due_sessions.py")
ing = importlib.util.module_from_spec(spec)
sys.modules["ingest_due_sessions"] = ing   # dataclass field resolution needs the module registered before exec
spec.loader.exec_module(ing)

NOW = datetime(2026, 9, 22, tzinfo=timezone.utc)


def make_result(*, year=2026, round_number=13, session_type="R", ingestion_pass=None, generated_at="2026-09-08T18:00:00+00:00", extra=None):
    doc = {
        "schema_version": "1.4",
        "provenance": {"data_source": "FastF1", "fastf1_version": ing.FASTF1_PIN, "saif1_methodology_version": ing.METHODOLOGY_VERSION,
                       "generated_at": generated_at, "session_identifier": f"{year}-{round_number:02d}-{session_type}",
                       "lap1_times_source": "ergast", "ingestion_pass": ingestion_pass},
        "session": {"year": year, "round_number": round_number, "event_name": "Test GP", "session_type": session_type},
        "drivers": [{"driver": "AAA", "finish_position": 1}],
    }
    if extra:
        doc.update(extra)
    return doc


def write_result(results_dir, doc):
    path = results_dir / f"{doc['session']['year']}_{doc['session']['round_number']:02d}_test-gp_{doc['session']['session_type']}.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


# ---------------------------------------------------------------- due-ness

def candidate(session_date_utc, year=2026, round_number=13, session_type="R"):
    return ing.DueCandidate(year=year, round_number=round_number, event_name="Test GP", session_type=session_type, session_date_utc=session_date_utc)


def test_first_pass_due_when_no_file_and_over_24h_old(tmp_path):
    c = candidate(NOW - timedelta(hours=25))
    assert ing.due_pass(c, tmp_path, NOW) == 1


def test_first_pass_not_due_under_24h(tmp_path):
    c = candidate(NOW - timedelta(hours=23))
    assert ing.due_pass(c, tmp_path, NOW) is None


def test_second_pass_due_when_pass_one_file_is_a_week_old(tmp_path):
    write_result(tmp_path, make_result(ingestion_pass=1))
    c = candidate(NOW - timedelta(days=8))
    assert ing.due_pass(c, tmp_path, NOW) == 2


def test_second_pass_not_yet_due_before_seven_days(tmp_path):
    write_result(tmp_path, make_result(ingestion_pass=1))
    c = candidate(NOW - timedelta(days=3))
    assert ing.due_pass(c, tmp_path, NOW) is None


def test_a_file_with_no_ingestion_pass_field_is_treated_like_pass_one():
    """Every file persisted before this script existed (all 107), and anything
    from persist_season.py or a manual run, has no ingestion_pass at all - it
    must still receive a correction pass, exactly like an explicit `1`."""
    def run(tmp_path):
        write_result(tmp_path, make_result(ingestion_pass=None))
        c = candidate(NOW - timedelta(days=8))
        return ing.due_pass(c, tmp_path, NOW)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        assert run(Path(d)) == 2


def test_pass_two_is_never_re_flagged(tmp_path):
    write_result(tmp_path, make_result(ingestion_pass=2))
    c = candidate(NOW - timedelta(days=400))
    assert ing.due_pass(c, tmp_path, NOW) is None


def test_the_40_day_late_first_pass_regression():
    """The bug the advisor caught: a timestamp-window second-pass condition
    breaks when first pass itself ran 40 days late, because generated_at ends
    up far outside a 'within 7 days of session end' window. The fix tracks
    which pass produced the file, not when - so this must still correctly
    flag second pass as due, regardless of how late first pass actually ran."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        tmp_path = Path(d)
        session_end = NOW - timedelta(days=50)
        first_pass_ran_at = session_end + timedelta(days=40)          # first pass itself was 40 days late
        write_result(tmp_path, make_result(ingestion_pass=1, generated_at=first_pass_ran_at.isoformat()))
        c = candidate(session_end)
        # 50 days after the session (>= the 7-day floor, however late first pass ran) second pass must be due.
        assert ing.due_pass(c, tmp_path, NOW) == 2


# ---------------------------------------------------------------- version guards

def test_fastf1_version_mismatch_fails_loudly_before_anything_runs():
    with pytest.raises(ing.VersionGuardError, match=r"3\.9\.0.*3\.8\.3|3\.8\.3.*3\.9\.0"):
        ing.check_fastf1_version(installed_version="3.9.0", pin="3.8.3")


def test_fastf1_version_matching_the_pin_passes():
    ing.check_fastf1_version(installed_version="3.8.3", pin="3.8.3")


def test_corpus_fastf1_version_mismatch_fails_loudly(tmp_path):
    write_result(tmp_path, make_result())
    bad = make_result(round_number=14)
    bad["provenance"]["fastf1_version"] = "3.7.0"
    write_result(tmp_path, bad)
    with pytest.raises(ing.VersionGuardError, match="3.7.0"):
        ing.check_corpus_versions(tmp_path, pin="3.8.3", expected_methodology=ing.METHODOLOGY_VERSION)


def test_methodology_mismatch_across_files_fails_loudly(tmp_path):
    write_result(tmp_path, make_result())
    bad = make_result(round_number=14)
    bad["provenance"]["saif1_methodology_version"] = "0.9.9"
    write_result(tmp_path, bad)
    with pytest.raises(ing.VersionGuardError, match="multiple"):
        ing.check_corpus_versions(tmp_path, pin=ing.FASTF1_PIN, expected_methodology=ing.METHODOLOGY_VERSION)


def test_methodology_mismatch_vs_current_code_fails_loudly(tmp_path):
    doc = make_result()
    doc["provenance"]["saif1_methodology_version"] = "0.1.0"
    write_result(tmp_path, doc)
    with pytest.raises(ing.VersionGuardError):
        ing.check_corpus_versions(tmp_path, pin=ing.FASTF1_PIN, expected_methodology=ing.METHODOLOGY_VERSION)


def test_a_consistent_corpus_passes_both_checks(tmp_path):
    write_result(tmp_path, make_result())
    write_result(tmp_path, make_result(round_number=14))
    ing.check_corpus_versions(tmp_path, pin=ing.FASTF1_PIN, expected_methodology=ing.METHODOLOGY_VERSION)


def test_an_empty_results_dir_passes_trivially(tmp_path):
    ing.check_corpus_versions(tmp_path, pin=ing.FASTF1_PIN, expected_methodology=ing.METHODOLOGY_VERSION)


def test_the_status_file_itself_does_not_confuse_the_version_guard(tmp_path):
    """A regression for the bug this status file introduced: it is a *.json file
    under results-dir with no `provenance` key, and the version guard scans
    every *.json file there - it must skip a non-session file cleanly rather
    than raising on the missing key."""
    write_result(tmp_path, make_result())
    ing.write_status_file(tmp_path / ing.DEFAULT_STATUS_FILENAME, outcome="ok")
    ing.check_corpus_versions(tmp_path, pin=ing.FASTF1_PIN, expected_methodology=ing.METHODOLOGY_VERSION)


def test_due_pass_ignores_the_status_file_when_scanning_for_an_existing_result(tmp_path):
    """find_existing_result globs f'{year}_{round:02d}_*_{type}.json' - a status
    file named _ingest_status.json can never match that pattern, but this pins
    it down directly rather than relying on the pattern never changing."""
    ing.write_status_file(tmp_path / ing.DEFAULT_STATUS_FILENAME, outcome="ok")
    c = candidate(NOW - timedelta(hours=25))
    assert ing.due_pass(c, tmp_path, NOW) == 1   # still "no file exists" -> first pass due, not confused by the status file


# ---------------------------------------------------------------- content diff

def test_identical_content_except_generated_at_is_not_a_change(tmp_path):
    path = write_result(tmp_path, make_result(generated_at="2026-09-08T18:00:00+00:00", ingestion_pass=1))
    new = make_result(generated_at="2026-09-08T19:00:00+00:00", ingestion_pass=1)
    assert ing.content_changed(new, path) is False


def test_a_pass_transition_with_identical_data_still_counts_as_a_change(tmp_path):
    """1 -> 2 with everything else the same is real bookkeeping, not noise: it is
    exactly what a future due-ness check depends on to stop re-flagging pass 2."""
    path = write_result(tmp_path, make_result(ingestion_pass=1))
    new = make_result(ingestion_pass=2)
    assert ing.content_changed(new, path) is True


def test_a_real_data_change_is_a_change(tmp_path):
    path = write_result(tmp_path, make_result())
    new = make_result(extra={"drivers": [{"driver": "AAA", "finish_position": 2}]})
    assert ing.content_changed(new, path) is True


def test_no_existing_file_is_always_a_change(tmp_path):
    assert ing.content_changed(make_result(), None) is True


# --------------------------------------- classify_change: bookkeeping vs data

def test_classify_change_reports_none_for_a_true_noop(tmp_path):
    path = write_result(tmp_path, make_result(ingestion_pass=1))
    new = make_result(ingestion_pass=1)
    assert ing.classify_change(new, path) == ("none", [])


def test_classify_change_labels_a_pure_pass_transition_as_bookkeeping_not_data(tmp_path):
    """The advisor's required fix: absent/1 -> 2 with identical data must be
    distinguishable from an actual correction, so a real correction is not
    buried among routine second-pass confirmations in the run summary."""
    path = write_result(tmp_path, make_result(ingestion_pass=1))
    new = make_result(ingestion_pass=2)
    kind, changed = ing.classify_change(new, path)
    assert kind == "bookkeeping" and changed == ["ingestion_pass"]


def test_classify_change_labels_a_null_ingestion_pass_transition_as_bookkeeping():
    """Same case as above but starting from the pre-ingestion absent state,
    since that is what every one of the 107 existing files looks like."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        tmp_path = Path(d)
        path = write_result(tmp_path, make_result(ingestion_pass=None))
        new = make_result(ingestion_pass=2)
        kind, changed = ing.classify_change(new, path)
        assert kind == "bookkeeping" and changed == ["ingestion_pass"]


def test_classify_change_labels_an_actual_correction_as_data_and_names_the_key(tmp_path):
    path = write_result(tmp_path, make_result(ingestion_pass=1))
    new = make_result(ingestion_pass=2, extra={"drivers": [{"driver": "AAA", "finish_position": 2}]})
    kind, changed = ing.classify_change(new, path)
    assert kind == "data" and "drivers" in changed


def test_classify_change_a_data_change_with_no_pass_transition_is_still_data(tmp_path):
    path = write_result(tmp_path, make_result(ingestion_pass=2))
    new = make_result(ingestion_pass=2, extra={"drivers": [{"driver": "AAA", "finish_position": 3}]})
    kind, changed = ing.classify_change(new, path)
    assert kind == "data" and changed == ["drivers"]


def test_classify_change_a_new_file_is_data(tmp_path):
    kind, changed = ing.classify_change(make_result(), None)
    assert kind == "data" and changed == ["<new file>"]


def test_content_changed_agrees_with_classify_change_on_the_yes_no_question(tmp_path):
    path = write_result(tmp_path, make_result(ingestion_pass=1))
    same = make_result(ingestion_pass=1)
    bookkeeping = make_result(ingestion_pass=2)
    data = make_result(ingestion_pass=1, extra={"drivers": [{"driver": "AAA", "finish_position": 2}]})
    assert ing.content_changed(same, path) is (ing.classify_change(same, path)[0] != "none")
    assert ing.content_changed(bookkeeping, path) is True and ing.classify_change(bookkeeping, path)[0] == "bookkeeping"
    assert ing.content_changed(data, path) is True and ing.classify_change(data, path)[0] == "data"


# ---------------------------------------------------------------- schedule scoping

def _schedule_row(round_number, event_name, event_date, *, race_date, sprint_date=None, quali_date="2026-01-02T00:00:00Z"):
    row = {
        "RoundNumber": round_number, "EventName": event_name, "EventDate": pd.Timestamp(event_date),
        "Session1": "Practice 1", "Session1DateUtc": pd.Timestamp(quali_date) - pd.Timedelta("2D"),
        "Session2": "Sprint Qualifying" if sprint_date else "Practice 2",
        "Session2DateUtc": pd.Timestamp(quali_date) - pd.Timedelta("1D"),
        "Session3": "Sprint" if sprint_date else "Practice 3",
        "Session3DateUtc": pd.Timestamp(sprint_date) if sprint_date else pd.Timestamp(quali_date) - pd.Timedelta("12h"),
        "Session4": "Qualifying", "Session4DateUtc": pd.Timestamp(quali_date),
        "Session5": "Race", "Session5DateUtc": pd.Timestamp(race_date),
    }
    return row


def test_extract_due_candidates_includes_race_and_sprint_never_qualifying_or_practice():
    schedule = pd.DataFrame([
        _schedule_row(1, "No-Sprint GP", "2026-03-08", race_date="2026-03-08T05:00:00Z"),
        _schedule_row(2, "Sprint GP", "2026-03-15", race_date="2026-03-15T05:00:00Z", sprint_date="2026-03-14T04:00:00Z"),
    ])
    candidates = ing.extract_due_candidates(schedule)
    kinds = {(c.round_number, c.session_type) for c in candidates}
    assert kinds == {(1, "R"), (2, "R"), (2, "S")}
    assert all(c.session_type in ("R", "S") for c in candidates)


def test_extract_due_candidates_gets_the_year_and_event_name_right():
    schedule = pd.DataFrame([_schedule_row(7, "Barcelona Grand Prix", "2026-06-14", race_date="2026-06-14T13:00:00Z")])
    [c] = ing.extract_due_candidates(schedule)
    assert c.year == 2026 and c.event_name == "Barcelona Grand Prix" and c.round_number == 7
    assert c.session_date_utc.tzinfo is not None


# ---------------------------------------------------------------- per-session isolation + reporting

def test_rate_limit_stops_the_run_cleanly_without_touching_remaining_sessions(tmp_path, monkeypatch):
    """RateLimitExceededError means 'try later', not 'this session is broken':
    it must be distinguished from a per-session failure, and the run must stop
    immediately rather than let the remaining due sessions each fail in a
    fraction of a second against a limiter that is still tripped."""
    calls = []

    def fake_extract(schedule):
        return [candidate(NOW - timedelta(hours=48), round_number=n) for n in (1, 2, 3)]

    def fake_load_session(request, allow_missing_lap1_times):
        calls.append(request.round_number)
        if request.round_number == 2:
            raise ing.RateLimitExceededError("any API: 500 calls/h")
        return NS()

    monkeypatch.setattr(ing, "check_fastf1_version", lambda: None)
    monkeypatch.setattr(ing, "check_corpus_versions", lambda *a, **k: None)
    monkeypatch.setattr(ing.fastf1, "get_event_schedule", lambda year, include_testing: pd.DataFrame([{}]))
    monkeypatch.setattr(ing, "extract_due_candidates", fake_extract)
    monkeypatch.setattr(ing, "load_session", fake_load_session)
    monkeypatch.setattr(ing, "build_session_result", lambda session, request: make_result(round_number=request.round_number))
    monkeypatch.setattr(ing, "enable_cache", lambda *_: None)

    rc = ing.main(["--results-dir", str(tmp_path), "--cache-dir", str(tmp_path / "cache"), "--years", "2026", "--pace-seconds", "0"])
    assert rc == 3                                            # a distinct code from 1 (real failure)
    assert calls == [1, 2]                                    # round 3 was never attempted - the run stopped, it did not continue failing
    assert (tmp_path / "2026_01_test-gp_R.json").exists()     # round 1 completed fine before the limit hit
    assert not (tmp_path / "2026_03_test-gp_R.json").exists()


def test_rate_limit_is_reported_with_how_many_sessions_remain_due(tmp_path, monkeypatch, capsys):
    def fake_extract(schedule):
        return [candidate(NOW - timedelta(hours=48), round_number=n) for n in (1, 2, 3, 4)]

    def fake_load_session(request, allow_missing_lap1_times):
        if request.round_number == 2:
            raise ing.RateLimitExceededError("any API: 500 calls/h")
        return NS()

    monkeypatch.setattr(ing, "check_fastf1_version", lambda: None)
    monkeypatch.setattr(ing, "check_corpus_versions", lambda *a, **k: None)
    monkeypatch.setattr(ing.fastf1, "get_event_schedule", lambda year, include_testing: pd.DataFrame([{}]))
    monkeypatch.setattr(ing, "extract_due_candidates", fake_extract)
    monkeypatch.setattr(ing, "load_session", fake_load_session)
    monkeypatch.setattr(ing, "build_session_result", lambda session, request: make_result(round_number=request.round_number))
    monkeypatch.setattr(ing, "enable_cache", lambda *_: None)

    rc = ing.main(["--results-dir", str(tmp_path), "--cache-dir", str(tmp_path / "cache"), "--years", "2026", "--pace-seconds", "0"])
    out = capsys.readouterr().out
    assert rc == 3
    assert "3 session(s)" in out                              # rounds 2, 3, 4 remain due (round 1 already completed)
    assert "RATE LIMITED" in out and "next run" in out


def test_pacing_sleeps_between_sessions_but_not_before_the_first(tmp_path, monkeypatch):
    sleeps = []

    def fake_extract(schedule):
        return [candidate(NOW - timedelta(hours=48), round_number=n) for n in (1, 2, 3)]

    monkeypatch.setattr(ing, "check_fastf1_version", lambda: None)
    monkeypatch.setattr(ing, "check_corpus_versions", lambda *a, **k: None)
    monkeypatch.setattr(ing.fastf1, "get_event_schedule", lambda year, include_testing: pd.DataFrame([{}]))
    monkeypatch.setattr(ing, "extract_due_candidates", fake_extract)
    monkeypatch.setattr(ing, "load_session", lambda request, allow_missing_lap1_times: NS())
    monkeypatch.setattr(ing, "build_session_result", lambda session, request: make_result(round_number=request.round_number))
    monkeypatch.setattr(ing, "enable_cache", lambda *_: None)
    monkeypatch.setattr(ing.time, "sleep", lambda s: sleeps.append(s))

    ing.main(["--results-dir", str(tmp_path), "--cache-dir", str(tmp_path / "cache"), "--years", "2026", "--pace-seconds", "2.5"])
    assert sleeps == [2.5, 2.5]                               # 3 sessions -> 2 gaps, none before the first


def test_pace_seconds_zero_disables_pacing_entirely(tmp_path, monkeypatch):
    sleeps = []

    def fake_extract(schedule):
        return [candidate(NOW - timedelta(hours=48), round_number=n) for n in (1, 2, 3)]

    monkeypatch.setattr(ing, "check_fastf1_version", lambda: None)
    monkeypatch.setattr(ing, "check_corpus_versions", lambda *a, **k: None)
    monkeypatch.setattr(ing.fastf1, "get_event_schedule", lambda year, include_testing: pd.DataFrame([{}]))
    monkeypatch.setattr(ing, "extract_due_candidates", fake_extract)
    monkeypatch.setattr(ing, "load_session", lambda request, allow_missing_lap1_times: NS())
    monkeypatch.setattr(ing, "build_session_result", lambda session, request: make_result(round_number=request.round_number))
    monkeypatch.setattr(ing, "enable_cache", lambda *_: None)
    monkeypatch.setattr(ing.time, "sleep", lambda s: sleeps.append(s))

    ing.main(["--results-dir", str(tmp_path), "--cache-dir", str(tmp_path / "cache"), "--years", "2026", "--pace-seconds", "0"])
    assert sleeps == []


def test_main_isolates_one_failing_session_and_still_processes_others(tmp_path, monkeypatch):
    calls = []

    def fake_extract(schedule):
        return [candidate(NOW - timedelta(hours=48), round_number=1), candidate(NOW - timedelta(hours=48), round_number=2)]

    def fake_load_session(request, allow_missing_lap1_times):
        assert allow_missing_lap1_times is False           # the Ergast guard must never be overridden here
        calls.append(request.round_number)
        if request.round_number == 1:
            raise ing.SAIF1Error("boom")
        return NS()

    def fake_build(session, request):
        return make_result(round_number=request.round_number)

    monkeypatch.setattr(ing, "check_fastf1_version", lambda: None)
    monkeypatch.setattr(ing, "check_corpus_versions", lambda *a, **k: None)
    monkeypatch.setattr(ing.fastf1, "get_event_schedule", lambda year, include_testing: pd.DataFrame([{}]))
    monkeypatch.setattr(ing, "extract_due_candidates", fake_extract)
    monkeypatch.setattr(ing, "load_session", fake_load_session)
    monkeypatch.setattr(ing, "build_session_result", fake_build)
    monkeypatch.setattr(ing, "enable_cache", lambda *_: None)

    rc = ing.main(["--results-dir", str(tmp_path), "--cache-dir", str(tmp_path / "cache"), "--years", "2026", "--pace-seconds", "0"])
    assert rc == 1                                          # non-zero: one session failed
    assert calls == [1, 2]                                  # round 2 still ran despite round 1 failing
    assert (tmp_path / "2026_02_test-gp_R.json").exists()   # round 2's result was actually written


def test_main_summary_separates_bookkeeping_from_data_updates(tmp_path, monkeypatch, capsys):
    """Two due (second-pass) sessions: round 1's underlying data is unchanged -
    only the pass number moves 1 -> 2 (bookkeeping); round 3's classification
    actually changed (data). Note there is no reachable "none" case through
    main()'s normal flow: pass 1 always writes a brand-new file (kind "data",
    "<new file>"), and a session already at pass 2 is never re-due (see
    test_pass_two_is_never_re_flagged) - "none" only occurs re-running the
    identical pass twice, exercised directly against classify_change() above.
    The summary must count the two real buckets separately, and the data one
    must be named explicitly - the whole point of the fix, not an internal
    detail."""
    write_result(tmp_path, make_result(round_number=1, ingestion_pass=1))
    write_result(tmp_path, make_result(round_number=3, ingestion_pass=1))

    def fake_extract(schedule):
        return [candidate(NOW - timedelta(days=8), round_number=n) for n in (1, 3)]

    def fake_build(session, request):
        if request.round_number == 1:
            return make_result(round_number=1)                                               # only ingestion_pass differs -> bookkeeping
        return make_result(round_number=3, extra={"drivers": [{"driver": "AAA", "finish_position": 2}]})  # -> data

    monkeypatch.setattr(ing, "check_fastf1_version", lambda: None)
    monkeypatch.setattr(ing, "check_corpus_versions", lambda *a, **k: None)
    monkeypatch.setattr(ing.fastf1, "get_event_schedule", lambda year, include_testing: pd.DataFrame([{}]))
    monkeypatch.setattr(ing, "extract_due_candidates", fake_extract)
    monkeypatch.setattr(ing, "load_session", lambda request, allow_missing_lap1_times: NS())
    monkeypatch.setattr(ing, "build_session_result", fake_build)
    monkeypatch.setattr(ing, "enable_cache", lambda *_: None)

    rc = ing.main(["--results-dir", str(tmp_path), "--cache-dir", str(tmp_path / "cache"), "--years", "2026", "--pace-seconds", "0"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Updated (bookkeeping only): 1" in out
    assert "Updated (data changed): 1" in out
    assert "Unchanged: 0" in out
    assert "data changed: drivers" in out                    # the changed top-level key is named in the per-session line
    assert "R3" in out and "review these" in out              # the round-3 session is called out for review, not buried


def test_main_dry_run_never_writes(tmp_path, monkeypatch):
    def fake_extract(schedule):
        return [candidate(NOW - timedelta(hours=48), round_number=1)]

    monkeypatch.setattr(ing, "check_fastf1_version", lambda: None)
    monkeypatch.setattr(ing, "check_corpus_versions", lambda *a, **k: None)
    monkeypatch.setattr(ing.fastf1, "get_event_schedule", lambda year, include_testing: pd.DataFrame([{}]))
    monkeypatch.setattr(ing, "extract_due_candidates", fake_extract)
    monkeypatch.setattr(ing, "load_session", lambda request, allow_missing_lap1_times: NS())
    monkeypatch.setattr(ing, "build_session_result", lambda session, request: make_result(round_number=request.round_number))
    monkeypatch.setattr(ing, "enable_cache", lambda *_: None)

    rc = ing.main(["--results-dir", str(tmp_path), "--cache-dir", str(tmp_path / "cache"), "--years", "2026", "--dry-run"])
    assert rc == 0
    # dry-run writes no SESSION result file - the status file is metadata about the run, not a result, and is
    # written even in dry-run (see the status-file tests below).
    assert [p for p in tmp_path.glob("*.json") if p.name != ing.DEFAULT_STATUS_FILENAME] == []


def test_main_exits_nonzero_and_writes_no_session_file_on_a_version_guard_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(ing, "check_fastf1_version", lambda: (_ for _ in ()).throw(ing.VersionGuardError("mismatch")))
    rc = ing.main(["--results-dir", str(tmp_path), "--cache-dir", str(tmp_path / "cache"), "--years", "2026", "--pace-seconds", "0"])
    assert rc == 1
    assert [p for p in tmp_path.glob("*.json") if p.name != ing.DEFAULT_STATUS_FILENAME] == []


def test_nothing_due_is_a_clean_zero_exit(tmp_path, monkeypatch):
    monkeypatch.setattr(ing, "check_fastf1_version", lambda: None)
    monkeypatch.setattr(ing, "check_corpus_versions", lambda *a, **k: None)
    monkeypatch.setattr(ing.fastf1, "get_event_schedule", lambda year, include_testing: pd.DataFrame([{}]))
    monkeypatch.setattr(ing, "extract_due_candidates", lambda schedule: [])
    monkeypatch.setattr(ing, "enable_cache", lambda *_: None)
    rc = ing.main(["--results-dir", str(tmp_path), "--cache-dir", str(tmp_path / "cache"), "--years", "2026", "--pace-seconds", "0"])
    assert rc == 0


# ---------------------------------------------------------------- status file (local-run failure visibility)

def _status(tmp_path):
    return json.loads((tmp_path / ing.DEFAULT_STATUS_FILENAME).read_text(encoding="utf-8"))


def test_status_file_is_written_on_a_clean_run_with_nothing_due(tmp_path, monkeypatch):
    monkeypatch.setattr(ing, "check_fastf1_version", lambda: None)
    monkeypatch.setattr(ing, "check_corpus_versions", lambda *a, **k: None)
    monkeypatch.setattr(ing.fastf1, "get_event_schedule", lambda year, include_testing: pd.DataFrame([{}]))
    monkeypatch.setattr(ing, "extract_due_candidates", lambda schedule: [])
    monkeypatch.setattr(ing, "enable_cache", lambda *_: None)
    ing.main(["--results-dir", str(tmp_path), "--cache-dir", str(tmp_path / "cache"), "--years", "2026", "--pace-seconds", "0"])
    s = _status(tmp_path)
    assert s["outcome"] == "ok" and s["sessions"]["due"] == 0 and s["error_summary"] == []
    assert s["fastf1_version"] and s["methodology_version"] and s["timestamp"]


def test_status_file_reports_ok_with_session_counts_on_a_successful_run(tmp_path, monkeypatch):
    def fake_extract(schedule):
        return [candidate(NOW - timedelta(hours=48), round_number=1)]

    monkeypatch.setattr(ing, "check_fastf1_version", lambda: None)
    monkeypatch.setattr(ing, "check_corpus_versions", lambda *a, **k: None)
    monkeypatch.setattr(ing.fastf1, "get_event_schedule", lambda year, include_testing: pd.DataFrame([{}]))
    monkeypatch.setattr(ing, "extract_due_candidates", fake_extract)
    monkeypatch.setattr(ing, "load_session", lambda request, allow_missing_lap1_times: NS())
    monkeypatch.setattr(ing, "build_session_result", lambda session, request: make_result(round_number=request.round_number))
    monkeypatch.setattr(ing, "enable_cache", lambda *_: None)
    ing.main(["--results-dir", str(tmp_path), "--cache-dir", str(tmp_path / "cache"), "--years", "2026", "--pace-seconds", "0"])
    s = _status(tmp_path)
    assert s["outcome"] == "ok"
    assert s["sessions"] == {"due": 1, "updated_bookkeeping": 0, "updated_data": 1, "unchanged": 0, "failed": 0, "awaiting_fetch": 0, "still_due": 0}
    assert s["data_changed_sessions"] and "R1" in s["data_changed_sessions"][0]


def test_status_file_reports_failed_with_error_summary_on_a_per_session_failure(tmp_path, monkeypatch):
    def fake_extract(schedule):
        return [candidate(NOW - timedelta(hours=48), round_number=1)]

    monkeypatch.setattr(ing, "check_fastf1_version", lambda: None)
    monkeypatch.setattr(ing, "check_corpus_versions", lambda *a, **k: None)
    monkeypatch.setattr(ing.fastf1, "get_event_schedule", lambda year, include_testing: pd.DataFrame([{}]))
    monkeypatch.setattr(ing, "extract_due_candidates", fake_extract)
    monkeypatch.setattr(ing, "load_session", lambda request, allow_missing_lap1_times: (_ for _ in ()).throw(ing.SAIF1Error("boom")))
    monkeypatch.setattr(ing, "enable_cache", lambda *_: None)
    rc = ing.main(["--results-dir", str(tmp_path), "--cache-dir", str(tmp_path / "cache"), "--years", "2026", "--pace-seconds", "0"])
    assert rc == 1
    s = _status(tmp_path)
    assert s["outcome"] == "failed" and s["sessions"]["failed"] == 1
    assert s["error_summary"] and "boom" in s["error_summary"][0]["error"]


def test_status_file_reports_rate_limited_with_remaining_count(tmp_path, monkeypatch):
    def fake_extract(schedule):
        return [candidate(NOW - timedelta(hours=48), round_number=n) for n in (1, 2, 3)]

    def fake_load_session(request, allow_missing_lap1_times):
        if request.round_number == 2:
            raise ing.RateLimitExceededError("any API: 500 calls/h")
        return NS()

    monkeypatch.setattr(ing, "check_fastf1_version", lambda: None)
    monkeypatch.setattr(ing, "check_corpus_versions", lambda *a, **k: None)
    monkeypatch.setattr(ing.fastf1, "get_event_schedule", lambda year, include_testing: pd.DataFrame([{}]))
    monkeypatch.setattr(ing, "extract_due_candidates", fake_extract)
    monkeypatch.setattr(ing, "load_session", fake_load_session)
    monkeypatch.setattr(ing, "build_session_result", lambda session, request: make_result(round_number=request.round_number))
    monkeypatch.setattr(ing, "enable_cache", lambda *_: None)
    rc = ing.main(["--results-dir", str(tmp_path), "--cache-dir", str(tmp_path / "cache"), "--years", "2026", "--pace-seconds", "0"])
    assert rc == 3
    s = _status(tmp_path)
    assert s["outcome"] == "rate_limited" and s["sessions"]["still_due"] == 2
    assert s["error_summary"][0]["remaining_due"] == 2


def test_status_file_is_written_on_a_version_guard_failure_with_both_versions_present(tmp_path, monkeypatch):
    monkeypatch.setattr(ing, "check_fastf1_version", lambda: (_ for _ in ()).throw(ing.VersionGuardError("3.9.0 vs 3.8.3")))
    rc = ing.main(["--results-dir", str(tmp_path), "--cache-dir", str(tmp_path / "cache"), "--years", "2026", "--pace-seconds", "0"])
    assert rc == 1
    s = _status(tmp_path)
    assert s["outcome"] == "failed"
    assert s["error_summary"][0]["stage"] == "version_guard" and "3.9.0" in s["error_summary"][0]["error"]
    assert s["fastf1_version"] and s["methodology_version"]


def test_status_file_path_defaults_under_results_dir_and_is_overridable(tmp_path, monkeypatch):
    monkeypatch.setattr(ing, "check_fastf1_version", lambda: None)
    monkeypatch.setattr(ing, "check_corpus_versions", lambda *a, **k: None)
    monkeypatch.setattr(ing.fastf1, "get_event_schedule", lambda year, include_testing: pd.DataFrame([{}]))
    monkeypatch.setattr(ing, "extract_due_candidates", lambda schedule: [])
    monkeypatch.setattr(ing, "enable_cache", lambda *_: None)
    custom = tmp_path / "elsewhere" / "status.json"
    ing.main(["--results-dir", str(tmp_path / "results"), "--cache-dir", str(tmp_path / "cache"), "--years", "2026",
             "--pace-seconds", "0", "--status-file", str(custom)])
    assert custom.exists()
    assert not (tmp_path / "results" / ing.DEFAULT_STATUS_FILENAME).exists()


# ---------------------------------------------------------------- no secrets

def test_the_script_reads_no_credential_shaped_environment_variable():
    src = (ROOT / "scripts" / "ingest_due_sessions.py").read_text(encoding="utf-8")
    assert not re.search(r"os\.environ.*(KEY|TOKEN|SECRET|PASSWORD)", src, re.IGNORECASE)
    assert "getenv" not in src and "os.environ" not in src


def test_the_workflow_yaml_references_no_secrets():
    path = ROOT / ".github" / "workflows" / "ingest.yml"
    assert path.exists(), "workflow file is required by this milestone"
    text = path.read_text(encoding="utf-8")
    assert "secrets." not in text
    assert "GITHUB_TOKEN" not in text or "secrets.GITHUB_TOKEN" not in text   # default token only, never referenced as a secret


def test_the_diagnostic_workflow_yaml_references_no_secrets():
    path = ROOT / ".github" / "workflows" / "diagnose-livetiming.yml"
    if not path.exists():
        pytest.skip("diagnostic workflow removed once the reachability question is settled")
    text = path.read_text(encoding="utf-8")
    assert "secrets." not in text


def test_the_workflow_schedule_trigger_is_not_enabled():
    text = (ROOT / ".github" / "workflows" / "ingest.yml").read_text(encoding="utf-8")
    assert "workflow_dispatch" in text
    # a live (uncommented) `schedule:` trigger key must not be present yet
    assert not re.search(r"^\s*schedule:\s*$", text, re.MULTILINE)


# ------------------------------------------------------------ awaiting_fetch: a session whose data is not cached

from saif1.exceptions import SessionNotFetched  # noqa: E402


def _run_main(tmp_path, monkeypatch, loader, rounds=(1, 2, 3)):
    monkeypatch.setattr(ing, "check_fastf1_version", lambda: None)
    monkeypatch.setattr(ing, "check_corpus_versions", lambda *a, **k: None)
    monkeypatch.setattr(ing.fastf1, "get_event_schedule", lambda year, include_testing: pd.DataFrame([{}]))
    monkeypatch.setattr(ing, "extract_due_candidates", lambda schedule: [candidate(NOW - timedelta(hours=48), round_number=n) for n in rounds])
    monkeypatch.setattr(ing, "load_session", loader)
    monkeypatch.setattr(ing, "build_session_result", lambda session, request: make_result(round_number=request.round_number))
    monkeypatch.setattr(ing, "enable_cache", lambda *_: None)
    rc = ing.main(["--results-dir", str(tmp_path), "--cache-dir", str(tmp_path / "cache"), "--years", "2026", "--pace-seconds", "0"])
    return rc, json.loads((tmp_path / "_ingest_status.json").read_text(encoding="utf-8"))


def _loader_not_fetching(*not_cached):
    def load(request, allow_missing_lap1_times):
        if request.round_number in not_cached:
            raise SessionNotFetched("not cached")
        return NS()
    return load


def test_an_uncached_session_is_awaiting_fetch_not_failed_and_the_others_still_ingest(tmp_path, monkeypatch):
    rc, status = _run_main(tmp_path, monkeypatch, _loader_not_fetching(2))
    assert rc == 0                                            # nothing is broken, so the scheduled task's last result is success
    assert status["outcome"] == "awaiting_fetch"
    assert status["sessions"]["awaiting_fetch"] == 1 and status["sessions"]["failed"] == 0 and status["sessions"]["updated_data"] == 2
    assert len(status["awaiting_fetch"]) == 1 and "R2" in status["awaiting_fetch"][0]
    assert status["error_summary"] == []
    assert (tmp_path / "2026_01_test-gp_R.json").exists() and (tmp_path / "2026_03_test-gp_R.json").exists()
    assert not (tmp_path / "2026_02_test-gp_R.json").exists()                  # nothing invented for the missing one


def test_awaiting_fetch_is_not_counted_as_still_due_and_a_real_failure_outranks_it(tmp_path, monkeypatch):
    def load(request, allow_missing_lap1_times):
        if request.round_number == 1:
            raise SessionNotFetched("not cached")
        if request.round_number == 2:
            raise ing.SAIF1Error("a real failure")
        return NS()
    rc, status = _run_main(tmp_path, monkeypatch, load)
    assert rc == 1 and status["outcome"] == "failed"                            # a failure is never hidden behind "waiting"
    assert status["sessions"]["awaiting_fetch"] == 1 and status["sessions"]["failed"] == 1 and status["sessions"]["still_due"] == 0
    assert len(status["awaiting_fetch"]) == 1 and len(status["error_summary"]) == 1


def test_with_nothing_uncached_the_outcome_is_ok_and_the_list_is_empty(tmp_path, monkeypatch):
    rc, status = _run_main(tmp_path, monkeypatch, _loader_not_fetching())
    assert rc == 0 and status["outcome"] == "ok" and status["awaiting_fetch"] == [] and status["sessions"]["awaiting_fetch"] == 0


def test_nothing_due_still_reports_a_zero_awaiting_count(tmp_path, monkeypatch):
    rc, status = _run_main(tmp_path, monkeypatch, _loader_not_fetching(), rounds=())
    assert status["outcome"] == "ok" and status["sessions"]["awaiting_fetch"] == 0 and status["awaiting_fetch"] == []


def test_an_identical_awaiting_fetch_status_is_a_suppressible_repeat_for_the_wrapper():
    """The wrapper commits the FIRST awaiting_fetch status and suppresses identical repeats (non-ok), so a session waiting
    a week for a fetch does not add a commit a day to the public repository."""
    spec = importlib.util.spec_from_file_location("ingest_status_repeat", ROOT / "scripts" / "ingest_status_repeat.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    doc = {"outcome": "awaiting_fetch", "awaiting_fetch": ["2026 R19 R"], "sessions": {"awaiting_fetch": 1}, "timestamp": "a"}
    assert mod.is_identical_failure_repeat(doc, {**doc, "timestamp": "b"})
    assert not mod.is_identical_failure_repeat(doc, {**doc, "awaiting_fetch": ["2026 R19 R", "2026 R20 R"], "timestamp": "b"})
    assert not mod.is_identical_failure_repeat(doc, {**doc, "outcome": "ok", "timestamp": "b"})


def test_the_ingest_status_endpoint_passes_awaiting_fetch_through_and_defaults_it_for_old_files(tmp_path):
    from saif1.api.app import read_ingest_status

    now = datetime.now(timezone.utc).isoformat()
    (tmp_path / "_ingest_status.json").write_text(json.dumps({"timestamp": now, "outcome": "ok", "sessions": {}}), encoding="utf-8")
    assert read_ingest_status(tmp_path)["awaiting_fetch"] == []                 # a file written before the field existed
    (tmp_path / "_ingest_status.json").write_text(json.dumps({"timestamp": now, "outcome": "awaiting_fetch",
                                                              "awaiting_fetch": ["2026 R19 R"], "sessions": {}}), encoding="utf-8")
    got = read_ingest_status(tmp_path)
    assert got["outcome"] == "awaiting_fetch" and got["awaiting_fetch"] == ["2026 R19 R"]
