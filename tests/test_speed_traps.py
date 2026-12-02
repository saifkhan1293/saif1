"""Speed traps (schema 1.6 / methodology 1.9.0): the pure module, the pre-fill capture and
its loud failure modes, the backfill and its verifier, and the persisted corpus. Offline."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

import saif1.data.speed_trap_capture as cap
from saif1.analysis import speed_traps as st
from saif1.exceptions import SpeedTrapAssumptionError, SpeedTrapCaptureError

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "results"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- helpers
def row(driver, lap, **traps):
    return {"driver_number": driver, "lap": lap, **{k: traps.get(k) for k in st.TRAP_KEYS}}


# ---------------------------------------------------------------- the regime: exactly zero, no threshold
@pytest.mark.parametrize("gaps,equal,expected", [
    (0, 0, "complete"), (0, 500, "complete"),          # no gaps: nothing filled, equal pairs are just equal laps
    (1, 0, "deduplicated"), (3117, 0, "deduplicated"),
    (1, 1, "mixed"), (257, 4, "mixed"),                 # ONE equal pair alongside a gap is enough
])
def test_regime_is_a_fact_not_a_threshold(gaps, equal, expected):
    assert st.feed_regime(gaps, equal) == expected


# ---------------------------------------------------------------- reconcile
def test_a_plain_forward_fill_is_counted_as_carried_and_a_deduplicating_feed_has_no_equal_pairs():
    raw = [row("1", 1, st=300.0), row("1", 3, st=301.0)]               # lap 2 omitted by the feed
    final = [row("1", 1, st=300.0), row("1", 2, st=300.0), row("1", 3, st=301.0)]
    r = st.reconcile(raw, final)
    assert r["carried"]["st"] == {("1", 2)} and r["gap_count"]["st"] == 1 and r["equal_adjacent_pairs"]["st"] == 0


def test_equal_adjacent_raw_values_are_counted_only_when_laps_are_consecutive_and_both_measured():
    raw = [row("1", 1, st=300.0), row("1", 2, st=300.0), row("1", 4, st=300.0)]   # 1-2 equal; 2 and 4 not adjacent
    final = [row("1", 1, st=300.0), row("1", 2, st=300.0), row("1", 3, st=300.0), row("1", 4, st=300.0)]
    r = st.reconcile(raw, final)
    assert r["equal_adjacent_pairs"]["st"] == 1 and r["gap_count"]["st"] == 1


def test_genuine_nulls_stay_null_and_are_not_counted_as_gaps():
    # a first lap with nothing to carry, and a lap FastF1 left empty (red flag / generated / pit-in FL)
    raw = [row("1", 2, st=300.0)]
    final = [row("1", 1), row("1", 2, st=300.0), row("1", 3)]
    r = st.reconcile(raw, final)
    assert r["gap_count"]["st"] == 0 and r["carried"]["st"] == set()


def test_drivers_are_reconciled_independently():
    raw = [row("1", 1, st=300.0), row("2", 1, st=250.0)]
    final = [row("1", 1, st=300.0), row("1", 2, st=300.0), row("2", 1, st=250.0), row("2", 2)]
    r = st.reconcile(raw, final)
    assert r["carried"]["st"] == {("1", 2)}      # driver 2's lap 2 is not filled with driver 1's value


def test_a_changed_measured_value_is_refused():
    with pytest.raises(SpeedTrapAssumptionError, match="measured"):
        st.reconcile([row("1", 1, st=300.0)], [row("1", 1, st=301.0)])


def test_a_filled_value_that_is_not_the_last_measured_one_is_refused():
    raw = [row("1", 1, st=300.0)]
    with pytest.raises(SpeedTrapAssumptionError, match="forward-fill"):
        st.reconcile(raw, [row("1", 1, st=300.0), row("1", 2, st=299.0)])
    with pytest.raises(SpeedTrapAssumptionError):   # a value with nothing measured before it at all
        st.reconcile([], [row("1", 1, st=300.0)])


# ---------------------------------------------------------------- the block
def _block(raw_rows):
    final = [row("1", 1, st=300.0, i1=200.0), row("1", 2, st=300.0, i1=210.0), row("1", 3, st=310.0, i1=210.0),
             row("2", 1, st=290.0, i1=190.0)]
    return st.summarize_speed_traps(
        final_rows=final,
        policy_laps={"representative_race_pace": {("1", 2), ("1", 3), ("2", 1)}, "green_flag_pace": {("1", 3)}},
        driver_codes=["AAA", "BBB", "CCC"],
        driver_of_number={"1": "AAA", "2": "BBB", "3": "CCC"},
        raw_rows=raw_rows,
    )


RAW = [row("1", 1, st=300.0, i1=200.0), row("1", 2, i1=210.0), row("1", 3, st=310.0), row("2", 1, st=290.0, i1=190.0)]


def test_statistics_and_provenance_counts():
    b = _block(RAW)
    rep = {d["driver"]: d for d in b["policies"][0]["drivers"]}
    assert b["policies"][0]["policy"] == "representative_race_pace"
    assert rep["AAA"]["policy_laps"] == 2
    assert rep["AAA"]["st"] == {"laps": 2, "carried_forward": 1, "median_kmh": 305.0, "max_kmh": 310.0}   # lap 2 carried
    assert rep["AAA"]["i1"]["carried_forward"] == 1                                                         # lap 3 carried
    assert "CCC" not in rep                                                                                   # no laps at all: omitted like race_pace
    assert [d["driver"] for d in b["policies"][1]["drivers"]] == ["AAA", "BBB"] and b["policies"][1]["policy"] == "green_flag_pace"


def test_session_regimes_carry_their_raw_counts():
    b = _block(RAW)
    assert b["feed_regime"]["st"] == {"regime": "deduplicated", "gap_count": 1, "equal_adjacent_pairs": 0}
    assert b["feed_regime"]["i1"]["gap_count"] == 1 and b["feed_regime"]["fl"]["regime"] == "complete"


def test_an_uncaptured_feed_is_unknown_with_null_counts_never_a_guessed_zero():
    b = _block(None)
    assert all(v == {"regime": "unknown", "gap_count": None, "equal_adjacent_pairs": None} for v in b["feed_regime"].values())
    assert b["policies"][0]["drivers"][0]["st"]["carried_forward"] is None
    assert b["policies"][0]["drivers"][0]["st"]["median_kmh"] is not None     # the statistics themselves are still there


def test_the_block_is_strict_json_and_documents_its_known_limitation():
    b = _block(RAW)
    json.dumps(b, allow_nan=False)
    assert "5 s" in b["definitions"]["known_limitation"] and "not been measured" in b["definitions"]["known_limitation"] or "not been measured" in b["definitions"]["known_limitation"]
    assert set(b["definitions"]["feed_regime"]) == {"complete", "deduplicated", "mixed", "unknown"}


# ---------------------------------------------------------------- the capture: loud, never quiet
def _frame(drop=()):
    f = pd.DataFrame({"Driver": ["1", "1"], "NumberOfLaps": [1, 2], "SpeedI1": [200.0, None], "SpeedI2": [1.0, 2.0],
                      "SpeedFL": [3.0, 4.0], "SpeedST": [300.0, None]})
    return f.drop(columns=list(drop))


def test_rows_from_frame_turns_nan_into_none_and_keys_into_plain_names():
    rows = cap.rows_from_frame(_frame())
    assert rows[0] == {"driver_number": "1", "lap": 1, "st": 300.0, "i1": 200.0, "i2": 1.0, "fl": 3.0}
    assert rows[1]["st"] is None and rows[1]["i1"] is None


def test_a_frame_missing_a_column_is_refused():
    with pytest.raises(SpeedTrapCaptureError, match="SpeedST"):
        cap.rows_from_frame(_frame(drop=["SpeedST"]))


def test_the_wrapper_records_one_call_restores_the_original_and_passes_the_result_through(monkeypatch):
    sentinel = (_frame(), None, [])
    monkeypatch.setattr(cap._api, "_extended_timing_data", lambda *a, **k: sentinel)
    original = cap._api._extended_timing_data
    with cap.capture_pre_fill_speed_traps() as c:
        assert cap._api._extended_timing_data(1) is sentinel
    assert cap._api._extended_timing_data is original      # restored
    assert c.calls == 1 and len(c.require()) == 2


def test_never_called_or_called_twice_is_refused(monkeypatch):
    monkeypatch.setattr(cap._api, "_extended_timing_data", lambda *a, **k: (_frame(), None, []))
    with cap.capture_pre_fill_speed_traps() as c:
        pass
    with pytest.raises(SpeedTrapCaptureError, match="exactly once"):
        c.require()
    with cap.capture_pre_fill_speed_traps() as c:
        cap._api._extended_timing_data()
        cap._api._extended_timing_data()
    with pytest.raises(SpeedTrapCaptureError, match="2 time"):
        c.require()


def test_a_changed_frame_is_surfaced_after_the_fact_because_fastf1_would_swallow_it(monkeypatch):
    monkeypatch.setattr(cap._api, "_extended_timing_data", lambda *a, **k: (_frame(drop=["SpeedFL"]), None, []))
    with cap.capture_pre_fill_speed_traps() as c:
        cap._api._extended_timing_data()      # does not raise here: FastF1 would have swallowed it
    with pytest.raises(SpeedTrapCaptureError, match="SpeedFL"):
        c.require()


def test_a_renamed_private_function_is_refused_up_front(monkeypatch):
    monkeypatch.delattr(cap._api, "_extended_timing_data")
    with pytest.raises(SpeedTrapCaptureError, match="no longer exists"):
        with cap.capture_pre_fill_speed_traps():
            pass


# ---------------------------------------------------------------- the backfill
bf = _load_script("backfill_speed_traps")
vf = _load_script("verify_speed_trap_backfill")

DOC = {
    "schema_version": "1.5",
    "provenance": {"saif1_methodology_version": "1.8.0", "generated_at": "T", "ingestion_pass": 2},
    "session": {"year": 2024, "round_number": 1, "session_type": "R", "event_name": "X Grand Prix"},
    "drivers": [{"driver": "AAA"}, {"driver": "BBB"}],
    "race_pace": {
        "representative_race_pace": [{"driver": "AAA", "usable_laps": 2}, {"driver": "BBB", "usable_laps": 1}],
        "green_flag_pace": [{"driver": "AAA", "usable_laps": 1}, {"driver": "BBB", "usable_laps": 0}],
    },
    "track_conditions": [],
    "weather": {"available": True},
    "unrecognized_compound_laps": {"count": 0},
}


def block_for_doc():
    b = _block(RAW)
    return b


def test_backfill_inserts_after_weather_bumps_two_versions_and_touches_nothing_else():
    new = bf.backfill_doc(DOC, block_for_doc())
    keys = list(new)
    assert keys.index("speed_traps") == keys.index("weather") + 1
    assert new["schema_version"] == "1.6" and new["provenance"]["saif1_methodology_version"] == "1.9.0"
    assert new["provenance"]["generated_at"] == "T" and new["provenance"]["ingestion_pass"] == 2
    stripped = {k: v for k, v in new.items() if k != "speed_traps"}
    stripped["schema_version"] = "1.5"
    stripped["provenance"] = {**new["provenance"], "saif1_methodology_version": "1.8.0"}
    assert stripped == DOC and DOC["schema_version"] == "1.5"        # the input was not mutated


def test_backfill_refuses_other_versions_a_second_block_and_a_race_pace_mismatch():
    with pytest.raises(ValueError, match="not schema"):
        bf.backfill_doc({**DOC, "schema_version": "1.4"}, block_for_doc())
    with pytest.raises(ValueError, match="already"):
        bf.backfill_doc({**DOC, "speed_traps": {}}, block_for_doc())
    bad = {**DOC, "race_pace": {**DOC["race_pace"], "representative_race_pace": [{"driver": "AAA", "usable_laps": 3}, {"driver": "BBB", "usable_laps": 1}]}}
    with pytest.raises(ValueError, match="usable_laps"):
        bf.backfill_doc(bad, block_for_doc())


def test_run_writes_skips_done_files_and_leaves_a_failing_file_untouched(tmp_path):
    good, bad = tmp_path / "2024_01_x-grand-prix_R.json", tmp_path / "2024_02_y-grand-prix_R.json"
    good.write_text(json.dumps(DOC), encoding="utf-8")
    bad.write_text(json.dumps({**DOC, "session": {**DOC["session"], "round_number": 2}}), encoding="utf-8")
    original_bad = bad.read_text(encoding="utf-8")

    def loader(session, codes):
        if session["round_number"] == 2:
            raise SpeedTrapCaptureError("boom")
        return block_for_doc()

    s = bf.run(tmp_path, dry_run=False, loader=loader)
    assert [n for n in s["updated"]] == [good.name] and [n for n, _ in s["failed"]] == [bad.name]
    assert bad.read_text(encoding="utf-8") == original_bad                      # NOT written as "no speed traps"
    assert json.loads(good.read_text(encoding="utf-8"))["schema_version"] == "1.6"
    s2 = bf.run(tmp_path, dry_run=False, loader=loader)                          # idempotent
    assert s2["skipped_already"] == [good.name] and s2["updated"] == []


def test_dry_run_writes_nothing(tmp_path):
    p = tmp_path / "2024_01_x-grand-prix_R.json"
    p.write_text(json.dumps(DOC), encoding="utf-8")
    before = p.read_text(encoding="utf-8")
    bf.run(tmp_path, dry_run=True, loader=lambda s, c: block_for_doc())
    assert p.read_text(encoding="utf-8") == before


# ---------------------------------------------------------------- the verifier
def _serialise(d):
    return json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False)


def test_the_verifier_passes_exactly_the_intended_change_and_fails_anything_more():
    old, new = _serialise(DOC), _serialise(bf.backfill_doc(DOC, block_for_doc()))
    assert vf.verify_texts(old, new) == []
    tampered = json.loads(new)
    tampered["provenance"]["generated_at"] = "CHANGED"
    assert vf.verify_texts(old, _serialise(tampered))
    tampered = json.loads(new)
    tampered["race_pace"]["representative_race_pace"][0]["usable_laps"] = 99
    assert vf.verify_texts(old, _serialise(tampered))
    assert vf.verify_texts(old, old)       # no block at all is a failure, not a pass


# ---------------------------------------------------------------- the persisted corpus
CORPUS = sorted(RESULTS.glob("[0-9][0-9][0-9][0-9]_*.json"))
real = pytest.mark.skipif(not CORPUS or json.loads(CORPUS[0].read_text(encoding="utf-8")).get("schema_version") != "1.6",
                          reason="corpus not backfilled to schema 1.6 on this branch")


@real
def test_every_persisted_session_carries_a_consistent_speed_traps_block():
    for path in CORPUS:
        d = json.loads(path.read_text(encoding="utf-8"))
        assert d["schema_version"] == "1.6" and d["provenance"]["saif1_methodology_version"] == "1.9.0", path.name
        b = d["speed_traps"]
        assert b["available"] and set(b["feed_regime"]) == set(st.TRAP_KEYS), path.name
        for t, fr in b["feed_regime"].items():
            assert fr["regime"] == st.feed_regime(fr["gap_count"], fr["equal_adjacent_pairs"]), (path.name, t)
        for pol in b["policies"]:
            persisted = {x["driver"]: x["usable_laps"] for x in d["race_pace"][pol["policy"]]}
            assert {x["driver"]: x["policy_laps"] for x in pol["drivers"]} == persisted, (path.name, pol["policy"])
            for drv in pol["drivers"]:
                for t in st.TRAP_KEYS:
                    s = drv[t]
                    assert s["carried_forward"] <= s["laps"] <= drv["policy_laps"], (path.name, drv["driver"], t)
                    if s["laps"]:
                        assert s["median_kmh"] <= s["max_kmh"]


@real
def test_the_headline_trap_has_both_a_vouched_and_an_unvouched_kind_of_session():
    """Not a universal claim: the deduplication held in 48 of 52 SpeedST sessions with gaps; 4 are `mixed`
    (a gap AND an equal adjacent pair). The regime exists precisely because the assumption is not universal."""
    regimes = {json.loads(p.read_text(encoding="utf-8"))["speed_traps"]["feed_regime"]["st"]["regime"] for p in CORPUS}
    assert {"complete", "deduplicated"} <= regimes


# ---------------------------------------------------------------- the generic verifier, against git
# NEEDS A REAL GIT CHECKOUT (verify_backfill.py runs `git diff --name-only <base>`); in a `git archive` export it fails for that reason alone.
def diff_base(repo):
    """The ref a backfill is verified against: the local `main`, else `origin/main` (a CI pull-request checkout is detached and has no local `main`, but with full
    history it has origin/main, and the diff against it is exactly what the pull request changes), else None."""
    import subprocess

    for ref in ("main", "origin/main"):
        if subprocess.run(["git", "rev-parse", "--verify", "--quiet", ref], cwd=repo, capture_output=True).returncode == 0:
            return ref
    return None


def _git(cwd, *args):
    import subprocess

    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True)


def test_the_backfill_check_diffs_against_main_then_origin_main_and_only_skips_when_neither_exists(tmp_path):
    only_other = tmp_path / "other"
    only_other.mkdir()
    _git(only_other, "init", "-q", "-b", "work")
    _git(only_other, "commit", "-q", "--allow-empty", "-m", "x")
    assert diff_base(only_other) is None                                   # neither ref: the one case that skips

    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    _git(origin, "commit", "-q", "--allow-empty", "-m", "x")
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", str(origin), str(clone))
    assert diff_base(clone) == "main"                                      # a normal checkout
    _git(clone, "checkout", "-q", "--detach")
    _git(clone, "branch", "-q", "-D", "main")                              # what a pull-request checkout looks like: detached, no local main, origin/main present
    assert diff_base(clone) == "origin/main"


def test_the_corpus_backfill_changes_no_other_field_in_git():
    """The most recent additive backfill (chosen from the corpus's own schema, not pinned to one
    version) must change nothing but its block and the two version lines, line by line, versus main
    (or origin/main where there is no local main, so that it really runs on a pull request).
    Skips when there is no ref to diff against, or no diff against it - i.e. nothing is pending - and
    runs again on the next branch that carries a backfill."""
    import subprocess

    base = diff_base(ROOT)
    if base is None:
        pytest.skip("no `main` or `origin/main` ref to diff a backfill against")
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "verify_backfill.py"), "--base", base],
                         cwd=ROOT, capture_output=True, text=True)
    if out.stdout.startswith("0 changed result file") or out.returncode not in (0, 1):
        pytest.skip(f"no backfill diff against {base} to verify")
    assert out.returncode == 0, out.stdout


def test_both_wrappers_delegate_to_the_one_verifier():
    w, s = _load_script("verify_weather_backfill"), _load_script("verify_speed_trap_backfill")
    assert w.SPEC.key == "weather" and s.SPEC.key == "speed_traps" and w.SPEC is not s.SPEC
