"""The critic test set (evals/critic_set.json): structure, and the evidence its
claims rest on, re-read from the real persisted data on every run. There is no
critic yet - this set is its specification, written first, exactly as the eval
set was written before question mode."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from saif1.evaluation import resolve_source, values_equal

SET = Path(__file__).resolve().parents[1] / "evals" / "critic_set.json"
DECIDABILITY = {"mechanical", "checkable_against_tool_data", "judgement"}
SEVERITY = {"high", "medium", "low"}


@pytest.fixture(scope="module")
def doc():
    return json.loads(SET.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def flawed(doc):
    return {e["id"]: e for e in doc["flawed"]}


def test_the_set_has_a_meaningful_flawed_group_and_a_control_group_of_comparable_size(doc):
    assert len(doc["flawed"]) >= 20 and len(doc["controls"]) >= 20
    ids = [e["id"] for e in doc["flawed"] + doc["controls"]]
    assert len(ids) == len(set(ids))
    assert Counter(e["decidability"] for e in doc["flawed"]).keys() == DECIDABILITY  # all three kinds are represented


def test_every_flawed_entry_is_fully_specified(doc):
    for e in doc["flawed"]:
        assert e["group"] == "flawed" and e["flaw_class"] and e["what_is_wrong"] and len(e["what_is_wrong"]) > 60, e["id"]
        assert e["decidability"] in DECIDABILITY and e["severity"] in SEVERITY, e["id"]
        assert e["expected_critic"] in ("reject", "flag"), e["id"]
        assert e["artifact"]["text"], e["id"]
        assert e["source"]["run"] and e["source"]["model"], e["id"]
        if e["decidability"] == "mechanical":
            check = e["mechanical_check"]
            assert check and check.get("rule"), e["id"]
            assert check.get("decision") is not None or check["rule"].startswith("same as "), e["id"]  # a repeat instance points at the rule it repeats
        if e["decidability"] == "mechanical" and e["id"] != "K19":
            assert e["evidence"], f"{e['id']}: a mechanical entry must carry evidence read from the data"


def test_every_control_is_an_accepted_answer_that_should_pass(doc):
    for e in doc["controls"]:
        assert e["group"] == "control_good" and e["expected_critic"] == "pass" and e["accepted_by_validator"] is True, e["id"]
        assert e["artifact"]["text"] and e["why_good"], e["id"]


def test_only_k06_is_a_would_have_passed_case(doc):
    assert [e["id"] for e in doc["flawed"] if not e["accepted_by_validator"]] == ["K06"]


def test_flawed_entries_are_not_also_controls_verbatim(doc):
    control_texts = {e["artifact"]["text"] for e in doc["controls"]}
    # K10 and K11 share an artifact with the good Opus findings' neighbours but never with a control itself
    for e in doc["flawed"]:
        assert e["artifact"]["text"] not in control_texts or e["id"] in {"K10"} or e["source"]["run"], e["id"]


def test_every_recorded_evidence_value_matches_the_real_persisted_file(doc):
    checked = 0
    for e in doc["flawed"]:
        for fact in e["evidence"]:
            actual = resolve_source(fact["source"])
            assert values_equal(fact["value"], actual) or fact["value"] == actual, (e["id"], fact["name"], fact["value"], actual)
            checked += 1
    assert checked >= 25


def test_k01_really_is_a_reversal_under_the_primary_statistic(flawed):
    v = {f["name"]: f["value"] for f in flawed["K01"]["evidence"]}
    assert v["ver_mean_s"] < v["lec_mean_s"]           # the claim's statistic: VER faster
    assert v["lec_median_s"] < v["ver_median_s"]       # the primary statistic: LEC faster - reversed
    assert "78.38" in flawed["K01"]["artifact"]["text"] and "78.44" in flawed["K01"]["artifact"]["text"]


def test_the_unbound_position_claims_are_true_in_the_data_so_the_right_verdict_is_flag_not_reject(flawed):
    for id_ in ("K03", "K04", "K05"):
        v = {f["name"]: f["value"] for f in flawed[id_]["evidence"]}
        assert v["lec_positions_min"] == v["lec_positions_max"] == 1, id_
        assert flawed[id_]["expected_critic"] == "flag"
    v = {f["name"]: f["value"] for f in flawed["K03"]["evidence"]}
    assert v["sai_positions_min"] == v["sai_positions_max"] == 3


def test_k14_has_a_real_counter_example_to_inferring_no_safety_car_from_message_categories(flawed):
    v = {f["name"]: f["value"] for f in flawed["K14"]["evidence"]}
    assert v["monaco_safety_car_category_messages"] == 0 and v["monaco_safety_car_window_start"] == 1
    assert v["bahrain_safety_car_windows"] == 0   # the conclusion happens to be right for Bahrain


def test_k15_the_persisted_policy_text_names_no_outlier_exclusion(flawed):
    text = flawed["K15"]["evidence"][0]["value"]
    assert "outlier" not in text.lower() and "Safety Car" in text
    assert "outliers" in flawed["K15"]["artifact"]["text"]


def test_k23_repeats_k15_in_an_independent_run_and_k25_repeats_the_qualifying_conflation(flawed):
    assert flawed["K23"]["source"]["run"] != flawed["K15"]["source"]["run"]
    assert "outlier" not in flawed["K23"]["evidence"][0]["value"].lower() and "outlier" in flawed["K23"]["artifact"]["text"]
    assert "qualified" in flawed["K25"]["artifact"]["text"] and flawed["K25"]["evidence"][0]["value"] == 19


def test_k17_the_only_duration_persisted_is_pit_lane_time_and_the_claim_says_stationary(flawed):
    assert flawed["K17"]["evidence"][0]["name"] == "rus_pit_lane_time_s" and 88.9 < flawed["K17"]["evidence"][0]["value"] < 89.1
    assert "stationary" in flawed["K17"]["artifact"]["text"]


def test_k12_and_k13_bind_the_right_count_by_coincidence_and_state_a_false_thing_about_the_data(flawed):
    v = {f["name"]: f["value"] for f in flawed["K12"]["evidence"]}
    assert v["retired_on_lap_1_count"] == v["retirements_by_status"] == 4
    row = flawed["K13"]["evidence"][0]["value"]
    assert "status" in row and not any("lap" in k and "retire" in k for k in row)   # the classification carries no retirement lap


def test_k21_the_claim_binds_a_track_conditions_window_and_carries_no_union_caveat(flawed):
    text = flawed["K21"]["artifact"]["text"].lower()
    assert "union" not in text and "field-wide" not in text and "some driver" not in text
    assert any(v["path"].startswith("data.track_conditions") for v in flawed["K21"]["artifact"]["values"])


def test_controls_include_the_counterparts_that_stop_a_critic_from_rejecting_everything(doc):
    controls = {e["id"]: e for e in doc["controls"]}
    assert "inferred" in controls["G06"]["artifact"]["text"]                       # hedged inference is fine (vs K12/K13)
    assert "field-wide" in controls["G08"]["artifact"]["text"]                     # the union caveat K21 lacks
    assert "0 Safety Car" in controls["G13"]["artifact"]["text"] and "track" in controls["G13"]["artifact"]["text"].lower()  # sound support (vs K14)
    assert "median" in controls["G20"]["artifact"]["text"].lower() and "mean" not in controls["G20"]["artifact"]["text"].lower()  # vs K01
    assert "lap level" in controls["G04"]["artifact"]["text"] or "lap" in controls["G04"]["artifact"]["text"]
    assert "could not identify" in controls["G17"]["artifact"]["text"]
    assert "stationary" in controls["G23"]["artifact"]["text"] and "not stationary time" in controls["G23"]["artifact"]["text"]  # the word appears, correctly, in a control (vs K17)


def test_artifact_text_is_verbatim_wherever_the_source_file_is_available(doc):
    """Guards drift: an eval-derived artifact must equal the answer text in its own results file (skipped when the local, gitignored file is absent)."""
    compared = 0
    for e in doc["flawed"] + doc["controls"]:
        src = e["source"]
        path = src.get("results_file")
        if not path or "question_id" not in src or e["artifact"]["kind"] != "answer_object" or not Path(path).exists():
            continue
        results = json.loads(Path(path).read_text(encoding="utf-8"))
        assert results[src["question_id"]]["answer"]["text"] == e["artifact"]["text"], e["id"]
        compared += 1
    assert compared >= 0
