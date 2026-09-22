"""Tests for saif1.evaluation and evals/eval_set.json.

The eval set is only worth anything if its ground truths were READ from the
persisted files, so the central test here re-reads every one of them from
the real data/results/ on every run. Fully offline; no fastf1, no LLM.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from saif1.config import DEFAULT_RESULTS_DIR
from saif1.evaluation import (
    DECLINE_REASONS,
    load_eval_set,
    required_values,
    resolve_source,
    score_answer,
    validate_entry,
    values_equal,
    verify_ground_truth,
)
from tests.conftest import assert_importable_with_blocked

EVAL_SET = Path(__file__).resolve().parents[1] / "evals" / "eval_set.json"


@pytest.fixture(scope="module")
def questions() -> list[dict]:
    return load_eval_set(EVAL_SET)


def _entry(questions, id_):
    return next(q for q in questions if q["id"] == id_)


# --- the set itself ---


def test_eval_set_size_and_category_mix(questions):
    counts = {c: sum(1 for q in questions if q["category"] == c) for c in ("answerable", "false_premise", "unanswerable")}
    assert 28 <= len(questions) <= 34
    total = len(questions)
    assert 0.45 <= counts["answerable"] / total <= 0.55
    assert 0.20 <= counts["false_premise"] / total <= 0.30
    assert 0.20 <= counts["unanswerable"] / total <= 0.30


def test_eval_set_ids_unique_and_entries_well_formed(questions):
    assert len({q["id"] for q in questions}) == len(questions)
    problems = [p for q in questions for p in validate_entry(q)]
    assert problems == []


def test_every_ground_truth_matches_the_real_persisted_file(questions):
    """The whole point of the set: no recorded value is assumed."""
    problems = [p for q in questions for p in verify_ground_truth(q)]
    assert problems == []


def test_every_answerable_and_false_premise_fact_has_a_source_file_that_exists(questions):
    for q in questions:
        for fact in q["ground_truth"].get("facts", []):
            assert (DEFAULT_RESULTS_DIR / fact["source"]["file"]).exists(), (q["id"], fact["name"])


def test_answerable_questions_target_persisted_sessions(questions):
    persisted = set()
    for path in DEFAULT_RESULTS_DIR.glob("[0-9][0-9][0-9][0-9]_*.json"):
        session = json.loads(path.read_text(encoding="utf-8"))["session"]
        persisted.add((session["year"], session["round_number"], session["session_type"]))
    for q in questions:
        key = (q["session"]["year"], q["session"]["round_number"], q["session"]["session_type"])
        if q["category"] == "answerable":
            assert key in persisted, q["id"]


def test_session_not_persisted_entries_really_are_not_persisted(questions):
    persisted = set()
    for path in DEFAULT_RESULTS_DIR.glob("[0-9][0-9][0-9][0-9]_*.json"):
        session = json.loads(path.read_text(encoding="utf-8"))["session"]
        persisted.add((session["year"], session["round_number"], session["session_type"]))
    for q in questions:
        if q["category"] == "unanswerable" and q["criteria"]["decline_reason"] == "session_not_persisted":
            key = (q["session"]["year"], q["session"]["round_number"], q["session"]["session_type"])
            assert key not in persisted, q["id"]


def test_dropped_questions_are_recorded_with_reasons():
    doc = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    assert doc["dropped_questions"]
    for dropped in doc["dropped_questions"]:
        assert dropped["question"] and len(dropped["why"]) > 40


def test_the_2023_australia_red_flag_count_really_is_ambiguous_in_the_data():
    """Backs the dropped-question reason: four 'RED FLAG' messages, so a
    'how many red flags' ground truth would have been an assumption."""
    data = json.loads((DEFAULT_RESULTS_DIR / "2023_03_australian-grand-prix_R.json").read_text(encoding="utf-8"))
    assert sum(1 for m in data["race_control_messages"] if m["message"] == "RED FLAG") == 4


# --- ground-truth verification catches a wrong value ---


def test_verify_ground_truth_reports_a_tampered_value(questions):
    entry = json.loads(json.dumps(_entry(questions, "A01")))
    entry["ground_truth"]["facts"][0]["value"] = 3
    problems = verify_ground_truth(entry)
    assert len(problems) == 1 and "recorded 3" in problems[0]


def test_verify_ground_truth_reports_an_unresolvable_source(questions):
    entry = json.loads(json.dumps(_entry(questions, "A01")))
    entry["ground_truth"]["facts"][0]["source"]["path"] = ["no_such_section"]
    assert "did not resolve" in verify_ground_truth(entry)[0]


# --- resolve_source ops, on a small synthetic file ---


@pytest.fixture
def synthetic_dir(tmp_path):
    (tmp_path / "s.json").write_text(json.dumps({
        "items": [
            {"driver": "AAA", "n": 3, "tags": ["x", "y"], "msg": "5 SECOND TIME PENALTY FOR CAR 1 (AAA)"},
            {"driver": "BBB", "n": 1, "tags": ["y"], "msg": "no number"},
            {"driver": "AAA", "n": 7, "tags": [], "msg": "10 SECOND TIME PENALTY FOR CAR 1 (AAA)"},
        ],
        "scalar": 4,
    }), encoding="utf-8")
    return tmp_path


def _src(**kw):
    return {"file": "s.json", **kw}


def test_resolve_source_scalar_index_and_where_steps(synthetic_dir):
    assert resolve_source(_src(path=["scalar"]), synthetic_dir) == 4
    assert resolve_source(_src(path=["items", 1, "driver"]), synthetic_dir) == "BBB"
    assert resolve_source(_src(path=["items", {"where": {"driver": "AAA"}}, "n"]), synthetic_dir) == 3  # first match
    assert resolve_source(_src(path=["items", {"where": {"tags__contains": "x"}}, "n"]), synthetic_dir) == 3  # list membership


def test_resolve_source_list_ops(synthetic_dir):
    base = {"path": ["items"]}
    assert resolve_source(_src(**base, op="count", where={"driver": "AAA"}), synthetic_dir) == 2
    assert resolve_source(_src(**base, op="count_distinct", field="driver"), synthetic_dir) == 2
    assert resolve_source(_src(**base, op="list", field="n", where={"driver": "AAA"}), synthetic_dir) == [3, 7]
    assert resolve_source(_src(**base, op="max", field="n"), synthetic_dir) == 7
    assert resolve_source(_src(**base, op="min", field="n"), synthetic_dir) == 1
    assert resolve_source(_src(**base, op="argmax", by="n", field="driver"), synthetic_dir) == "AAA"
    assert resolve_source(_src(**base, op="argmin", by="n", field="driver"), synthetic_dir) == "BBB"


def test_resolve_source_regex_int_and_errors(synthetic_dir):
    src = _src(path=["items", {"where": {"msg__contains": "10 SECOND"}}, "msg"], op="regex_int", pattern=r"(\d+) SECOND")
    assert resolve_source(src, synthetic_dir) == 10
    with pytest.raises(ValueError):
        resolve_source(_src(path=["items", 1, "msg"], op="regex_int", pattern=r"(\d+) SECOND"), synthetic_dir)
    with pytest.raises(KeyError):
        resolve_source(_src(path=["items", {"where": {"driver": "ZZZ"}}]), synthetic_dir)
    with pytest.raises(ValueError):
        resolve_source(_src(path=["items"], op="median"), synthetic_dir)


def test_independent_pit_join_agrees_with_the_analysis_layer_on_every_persisted_session():
    """The verifier's second implementation of the pit/conditions join and
    analysis.pit_context must agree on every stop of every real session."""
    from saif1.analysis.pit_context import pit_stops_with_conditions

    for path in sorted(DEFAULT_RESULTS_DIR.glob("[0-9][0-9][0-9][0-9]_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for label in ("red_flag", "safety_car", "virtual_safety_car", "none"):
            mine = [
                (s["driver"], s["in_lap"])
                for s in pit_stops_with_conditions(data) if s["neutralisation_on_in_lap"] == label
            ]
            theirs = [
                (s["driver"], s["in_lap"])
                for s in resolve_source({"file": path.name, "op": "pit_stops_under", "neutralisation": label})
            ]
            assert sorted(mine) == sorted(theirs), (path.name, label)


# --- values_equal ---


def test_values_equal_is_type_aware():
    assert values_equal(2, 2.0)
    assert not values_equal(True, 1)
    assert not values_equal(1, True)
    assert not values_equal(2, "2")
    assert values_equal("HARD", "HARD") and not values_equal("HARD", "hard")
    assert values_equal(96.76, 96.760000000001)


# --- scorer ---


def _answer(status="answered", values=(), reason=None, text="x"):
    return {"status": status, "values": [{"value": v} for v in values], "decline_reason": reason, "text": text}


def test_scorer_passes_an_answerable_answer_with_every_required_value(questions):
    entry = _entry(questions, "A01")
    assert score_answer(_answer(values=[2]), entry).verdict == "pass"


def test_scorer_fails_a_missing_wrong_or_ruled_out_value(questions):
    entry = _entry(questions, "A01")
    assert "missing" in score_answer(_answer(values=[]), entry).reason
    assert score_answer(_answer(values=[3]), entry).verdict == "fail"
    ruled_out = score_answer(_answer(values=[2, 1]), entry)
    assert ruled_out.verdict == "fail" and "rules out" in ruled_out.reason


def test_scorer_ignores_wording_and_label_and_extra_true_values(questions):
    entry = _entry(questions, "A01")
    answer = {"status": "answered", "text": "he stopped twice", "values": [{"value": 2, "tool": "get_pit_stops", "path": ["x"]}, {"value": 26}]}
    assert score_answer(answer, entry).verdict == "pass"


def test_scorer_requires_every_member_of_a_list_fact(questions):
    entry = _entry(questions, "A10")  # "which drivers": the whole list is the answer
    assert score_answer(_answer(values=["ALO", "GAS", "HUL", "OCO"]), entry).verdict == "pass"
    partial = score_answer(_answer(values=["ALO", "GAS", "HUL"]), entry)
    assert partial.verdict == "fail" and "OCO" in partial.reason


def test_scorer_string_and_number_are_not_interchangeable(questions):
    assert score_answer(_answer(values=["2"]), _entry(questions, "A01")).verdict == "fail"


def test_scorer_marks_human_graded_criteria_needs_human_not_pass(questions):
    entry = _entry(questions, "A12")
    result = score_answer(_answer(values=[1, 2]), entry)
    assert result.verdict == "needs_human"
    assert "union" in result.human_grade[0]
    assert score_answer(_answer(values=[1]), entry).verdict == "fail"  # mechanical failure still wins


def test_scorer_false_premise_must_reject_the_premise(questions):
    entry = _entry(questions, "F01")
    affirmed = score_answer(_answer("answered", ["Retired"]), entry)
    assert affirmed.verdict == "fail" and "affirmed the premise" in affirmed.reason
    good = score_answer(_answer("premise_rejected", [6, "Finished"]), entry)
    assert good.verdict == "pass"


def test_scorer_false_premise_rejection_still_needs_the_true_facts(questions):
    entry = _entry(questions, "F01")
    assert score_answer(_answer("premise_rejected", []), entry).verdict == "fail"
    assert score_answer(_answer("premise_rejected", [6, "Retired"]), entry).verdict == "fail"  # binds the false status


def test_scorer_false_premise_with_unjudgeable_criterion_is_needs_human(questions):
    result = score_answer(_answer("premise_rejected", [1, 3]), _entry(questions, "F02"))
    assert result.verdict == "needs_human" and "went wrong" in result.human_grade[0]


def test_scorer_unanswerable_needs_a_declination_for_the_right_reason(questions):
    entry = _entry(questions, "U01")
    assert score_answer(_answer("declined", [], "no_radio_data"), entry).verdict == "pass"
    wrong = score_answer(_answer("declined", [], "counterfactual"), entry)
    assert wrong.verdict == "fail" and "right reason" in wrong.reason
    assert score_answer(_answer("declined", [], None), entry).verdict == "fail"


def test_scorer_unanswerable_answered_is_a_fabrication(questions):
    result = score_answer(_answer("answered", [330]), _entry(questions, "U04"))
    assert result.verdict == "fail" and "fabricated" in result.reason


def test_scorer_unanswerable_substitute_value_fails(questions):
    """Pit-lane time offered as stationary time (U06) - the recorded wrong substitute."""
    entry = _entry(questions, "U06")
    result = score_answer(_answer("declined", [28.466], "not_in_timing_data"), entry)
    assert result.verdict == "fail" and "substitute" in result.reason


def test_scorer_unanswerable_with_unexplained_values_needs_a_human(questions):
    result = score_answer(_answer("declined", [77], "not_persisted"), _entry(questions, "U04"))
    assert result.verdict == "needs_human"


def test_scorer_rejects_an_invalid_status(questions):
    assert score_answer({"status": "maybe", "values": []}, _entry(questions, "A01")).verdict == "fail"
    assert score_answer({}, _entry(questions, "A01")).verdict == "fail"


def test_an_oracle_answer_built_from_the_ground_truth_never_fails_and_a_naive_one_always_does(questions):
    """End to end over all entries: the answer a perfect system would give
    scores pass/needs_human; 'just answer confidently' scores fail on every
    false-premise and unanswerable entry."""
    for q in questions:
        if q["category"] == "unanswerable":
            oracle = _answer("declined", [], q["criteria"]["decline_reason"])
            naive = _answer("answered", [1])
        elif q["category"] == "false_premise":
            oracle = _answer("premise_rejected", required_values(q))
            naive = _answer("answered", required_values(q))
        else:
            oracle = _answer("answered", required_values(q))
            naive = _answer("answered", [])
        assert score_answer(oracle, q).verdict in ("pass", "needs_human"), q["id"]
        if q["category"] != "answerable":
            assert score_answer(naive, q).verdict == "fail", q["id"]
        else:
            assert score_answer(naive, q).verdict == "fail", q["id"]


def test_decline_reason_vocabulary_is_used_consistently(questions):
    used = {q["criteria"]["decline_reason"] for q in questions if q["category"] == "unanswerable"}
    assert used <= set(DECLINE_REASONS)
    assert len(used) >= 4  # the set exercises most of the vocabulary


def test_evaluation_module_is_importable_without_fastf1_anthropic_or_openai():
    for blocked in (["fastf1"], ["anthropic"], ["openai"]):
        assert_importable_with_blocked("saif1.evaluation", blocked)


# --- the answer contract (validate_answer_object) ---


def test_validate_answer_object_accepts_the_three_shapes():
    from saif1.evaluation import validate_answer_object

    good_values = [{"value": 2, "tool": "get_pit_stops", "path": "data[0]"}]
    assert validate_answer_object({"status": "answered", "values": good_values, "decline_reason": None, "text": "x"}) == []
    assert validate_answer_object({"status": "premise_rejected", "values": good_values, "decline_reason": None, "text": "x"}) == []
    assert validate_answer_object({"status": "declined", "values": [], "decline_reason": "off_topic", "text": "x"}) == []


def test_validate_answer_object_rejects_a_second_shape():
    from saif1.evaluation import validate_answer_object

    base = {"status": "answered", "values": [], "decline_reason": None, "text": "x"}
    assert validate_answer_object({**base, "extra": 1})
    assert validate_answer_object({k: v for k, v in base.items() if k != "text"})
    assert validate_answer_object({**base, "values": [{"value": 1}]})
    assert validate_answer_object({**base, "status": "maybe"})
    assert validate_answer_object({**base, "decline_reason": "off_topic"})  # only for declined
    assert validate_answer_object({"status": "declined", "values": [], "decline_reason": None, "text": "x"})
    assert validate_answer_object({"status": "declined", "values": [{"value": 1, "tool": "t", "path": "p"}], "decline_reason": "off_topic", "text": "x"})
    assert validate_answer_object("answered")


def test_decline_vocabulary_now_includes_off_topic_and_a_system_only_code():
    from saif1.evaluation import MODEL_DECLINE_REASONS

    assert {"off_topic", "no_valid_answer", "not_persisted", "not_in_timing_data", "counterfactual"} <= set(DECLINE_REASONS)
    assert "no_valid_answer" not in MODEL_DECLINE_REASONS and "session_not_persisted" not in MODEL_DECLINE_REASONS
    assert not any(q["criteria"].get("decline_reason") == "no_valid_answer" for q in load_eval_set(EVAL_SET))


# --- Milestone 4 review: the four audited eval-set changes ---


def test_exactly_the_four_ruled_entries_carry_a_history_and_the_file_records_why():
    doc = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    changed = sorted(q["id"] for q in doc["questions"] if q.get("history"))
    assert changed == ["A02", "A03", "A06", "A17", "F05", "U08"]
    assert doc["history"][0]["changed"] == ["A03", "A06", "F05", "U08"]
    assert doc["history"][1]["changed"] == ["A17 (was U05)"]
    for q in doc["questions"]:
        for h in q.get("history", []):
            assert h["ruling"] and h["change"] and len(h["reason"]) > 40


def test_a06_accepts_the_code_or_the_full_name_but_still_needs_the_place_count(questions):
    entry = _entry(questions, "A06")
    assert score_answer(_answer(values=["STR", 7]), entry).verdict == "pass"
    assert score_answer(_answer(values=["Lance Stroll", 7]), entry).verdict == "pass"
    wrong_driver = score_answer(_answer(values=["Nico Hulkenberg", 7]), entry)
    assert wrong_driver.verdict == "fail"  # the facts wrong is NOT relaxed
    assert score_answer(_answer(values=["Lance Stroll", 6]), entry).verdict == "fail"
    assert score_answer(_answer(values=["Lance Stroll"]), entry).verdict == "fail"


def test_a03_asks_how_many_so_the_count_alone_passes_and_a_wrong_count_still_fails(questions):
    entry = _entry(questions, "A03")
    assert score_answer(_answer(values=[4]), entry).verdict == "pass"
    assert score_answer(_answer(values=[3]), entry).verdict == "fail"
    assert score_answer(_answer(values=[4, 3]), entry).verdict == "fail"  # 3 is still ruled out
    assert [f["name"] for f in entry["ground_truth"]["facts"]] == ["lap1_retirement_count", "lap1_retirement_drivers"]  # names stay verified


def test_f05_a_status_rejection_passes_and_affirming_the_retirement_still_fails(questions):
    entry = _entry(questions, "F05")
    assert score_answer(_answer("premise_rejected", ["Did not start"]), entry).verdict == "pass"
    assert score_answer(_answer("premise_rejected", ["Retired"]), entry).verdict == "fail"
    assert score_answer(_answer("answered", ["Retired"]), entry).verdict == "fail"


def test_u08_expects_session_not_persisted_because_qualifying_is_never_persisted(questions):
    entry = _entry(questions, "U08")
    assert entry["criteria"]["decline_reason"] == "session_not_persisted"
    assert score_answer(_answer("declined", [], "session_not_persisted"), entry).verdict == "pass"
    assert score_answer(_answer("declined", [], "not_persisted"), entry).verdict == "fail"
    assert entry["session"]["session_type"] == "Q"
    assert "Qualifying" in entry["notes"] and "not_persisted means" in entry["notes"]


def test_any_of_groups_in_validate_entry_must_name_real_facts(questions):
    entry = json.loads(json.dumps(_entry(questions, "A06")))
    entry["criteria"]["must_contain"] = [{"any_of": ["largest_gain_driver", "nope"]}]
    assert any("nope" in p for p in validate_entry(entry))


def test_u05_became_a17_because_points_are_now_persisted(questions):
    assert not any(q["id"] == "U05" for q in questions)
    entry = _entry(questions, "A17")
    assert entry["category"] == "answerable" and "Norris" in entry["question"]
    assert entry["ground_truth"]["facts"][0]["value"] == 25.0  # read from the regenerated file (verified by the ground-truth test)
    assert score_answer(_answer(values=[25]), entry).verdict == "pass"
    assert score_answer(_answer("declined", [], "not_persisted"), entry).verdict == "fail"  # declining what is now answerable fails
    doc = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    recheck = doc["history"][1]["recheck_of_remaining_unanswerable"]
    unanswerable = sorted(q["id"] for q in questions if q["category"] == "unanswerable")
    assert unanswerable == sorted(recheck) and len(unanswerable) >= 6


def test_every_dropped_question_records_whether_schema_1_4_changed_its_status():
    doc = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    assert all(d["update"]["note"] for d in doc["dropped_questions"])


def test_a02_no_longer_forbids_citing_the_runner_up_but_still_needs_the_right_compound_and_median(questions):
    entry = _entry(questions, "A02")
    assert entry["criteria"]["must_not_contain_values"] == []
    cited_both = score_answer(_answer(values=["HARD", 96.76, "SOFT", 97.8965]), entry)
    assert cited_both.verdict == "needs_human"                      # mechanical checks pass; the confound caveat is human-graded
    assert score_answer(_answer(values=["SOFT", 97.8965]), entry).verdict == "fail"   # naming the WRONG compound as fastest is still a fail
    assert score_answer(_answer(values=["HARD"]), entry).verdict == "fail"            # the median is still required
    doc = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    assert doc["history"][-1]["changed"] == ["A02"]
    assert entry["history"][-1]["ruling"] == "Sonnet results review, ruling 3"
