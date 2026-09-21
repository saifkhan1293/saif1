"""The real-API runners (scripts/run_eval_set.py, scripts/run_ground_truth_suite.py),
tested offline: key handling, the budget stop, resumability, and that no output
ever contains the key. No network, no API call - answer_question / investigate_session
are replaced by scripted fakes."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from saif1.agent import question_mode
from saif1.agent.investigator import DEFAULT_MODEL, PRICING_PER_MTOK
from saif1.evaluation import load_eval_set
from tests.test_agent_investigator import _FakeClient, _response, _tool_use_block

ROOT = Path(__file__).resolve().parents[1]
FAKE_KEY = "sk-ant-FAKE-SECRET-1234567890"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def eval_script():
    return _load("run_eval_set")


@pytest.fixture(scope="module")
def truth_script():
    return _load("run_ground_truth_suite")


def _declined_run(question, cost_usd_tokens=(1_000_000, 100_000)):
    """A real QuestionRun produced by the real answer_question against a scripted
    client - with API-shaped usage numbers, so cost is the real formula."""
    class _Usage:
        pass

    response = _response("tool_use", [_tool_use_block("s1", "submit_answer", {"status": "declined", "decline_reason": "off_topic"})],
                         input_tokens=cost_usd_tokens[0], output_tokens=cost_usd_tokens[1])
    return question_mode.answer_question(2024, 8, "R", question, model=DEFAULT_MODEL, client=_FakeClient([response]))


def test_default_model_is_opus_5_and_real_cost_uses_the_api_usage_and_the_pricing_table():
    assert DEFAULT_MODEL == "claude-opus-5"
    run = _declined_run("Write a poem.")  # usage 1,000,000 in / 100,000 out
    expected = 1.0 * PRICING_PER_MTOK["claude-opus-5"]["input"] + 0.1 * PRICING_PER_MTOK["claude-opus-5"]["output"]
    assert run.cost_usd == pytest.approx(expected) == pytest.approx(7.5)
    assert (run.input_tokens, run.output_tokens) == (1_000_000, 100_000)


@pytest.mark.parametrize("script", ["run_eval_set.py", "run_ground_truth_suite.py"])
def test_a_missing_key_fails_immediately_and_for_free(script, tmp_path):
    env = {k: v for k, v in __import__("os").environ.items() if k != "ANTHROPIC_API_KEY"}
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), "--env-file", str(tmp_path / "no.env"), "--out-dir", str(tmp_path / "out")],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert result.returncode == 1 and "ANTHROPIC_API_KEY is not set" in result.stderr
    assert "Nothing was run" in result.stderr
    assert not list((tmp_path / "out").glob("*.md")) if (tmp_path / "out").exists() else True


def test_a_key_in_a_dotenv_is_loaded_without_overriding_a_real_variable(eval_script, tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(f"ANTHROPIC_API_KEY={FAKE_KEY}\n", encoding="utf-8")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    eval_script.load_env(str(env_file))
    import os
    assert os.environ["ANTHROPIC_API_KEY"] == FAKE_KEY
    monkeypatch.setenv("ANTHROPIC_API_KEY", "real-variable-wins")
    eval_script.load_env(str(env_file))
    assert os.environ["ANTHROPIC_API_KEY"] == "real-variable-wins"


def _run_eval_main(eval_script, tmp_path, monkeypatch, per_question_cost, budget, extra=()):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    calls = []

    def fake_answer(year, round_number, session_type, question, model=DEFAULT_MODEL, **kwargs):
        calls.append(question)
        run = _declined_run(question, cost_usd_tokens=(int(per_question_cost / 5.0 * 1_000_000), 0))
        return run

    monkeypatch.setattr(eval_script, "answer_question", fake_answer)
    monkeypatch.setattr(eval_script, "EVAL_SET", ROOT / "evals" / "eval_set.json")
    code = eval_script.main(["--out-dir", str(tmp_path / "out"), "--budget-usd", str(budget), "--env-file", str(tmp_path / "none.env"), *extra])
    return code, calls


def test_the_budget_stops_the_run_when_real_cost_passes_it_and_the_run_is_resumable(eval_script, tmp_path, monkeypatch):
    code, calls = _run_eval_main(eval_script, tmp_path, monkeypatch, per_question_cost=1.0, budget=2.5)
    assert code == 2                       # stopped, incomplete
    assert len(calls) == 3                 # $1.00 each; checked before every question: 3.0 > 2.5, so the fourth is never asked
    results = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    done = [k for k in results if not k.startswith("_")]
    assert len(done) == len(calls) and results["_meta"]["model"] == DEFAULT_MODEL
    reports = list((tmp_path / "out").glob("eval_report_*.md"))
    text = reports[0].read_text(encoding="utf-8")
    assert "INCOMPLETE" in text and "budget $2.50 exceeded" in text

    # resume with a bigger budget: only the remaining questions are asked
    code2, calls2 = _run_eval_main(eval_script, tmp_path, monkeypatch, per_question_cost=0.0, budget=100)
    assert code2 == 0
    assert len(calls2) == len(load_eval_set(ROOT / "evals" / "eval_set.json")) - len(calls)


def test_no_output_file_ever_contains_the_key(eval_script, tmp_path, monkeypatch):
    _run_eval_main(eval_script, tmp_path, monkeypatch, per_question_cost=0.0, budget=100)
    for path in (tmp_path / "out").rglob("*"):
        if path.is_file():
            assert FAKE_KEY not in path.read_text(encoding="utf-8"), path


def test_the_report_states_model_code_state_real_cost_and_the_gemini_comparison(eval_script, tmp_path, monkeypatch):
    gemini = tmp_path / "gemini.json"
    questions = load_eval_set(ROOT / "evals" / "eval_set.json")
    gemini.write_text(json.dumps({
        q["id"]: {"verdict": "fail", "reason": "status is 'declined', expected 'answered'", "repair_offered": True, "category": q["category"]}
        for q in questions
    }), encoding="utf-8")
    _run_eval_main(eval_script, tmp_path, monkeypatch, per_question_cost=0.0, budget=100, extra=("--gemini-results", str(gemini)))
    text = next((tmp_path / "out").glob("eval_report_*.md")).read_text(encoding="utf-8")
    assert "claude-opus-5" in text and "code state" in text and "Real cost (API usage x pricing table)" in text
    assert "Gemini v2 (pass/fail/needs_human)" in text and "The Gemini v2 failures, one by one" in text
    assert "model-fixed" in text or "still failing" in text


def test_refuses_to_mix_models_in_one_results_file(eval_script, tmp_path, monkeypatch):
    _run_eval_main(eval_script, tmp_path, monkeypatch, per_question_cost=0.0, budget=100)
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    code = eval_script.main(["--out-dir", str(tmp_path / "out"), "--model", "claude-sonnet-5", "--env-file", str(tmp_path / "none.env")])
    assert code == 1


def test_ground_truth_script_records_bound_drivers_and_placement_bands(truth_script):
    from saif1.agent.investigator import Finding, InvestigationRun

    finding = Finding(
        claim="x", supporting_values={"a": {"value": "Charles Leclerc", "tool": "t", "path": "p"}, "b": {"value": "MAG", "tool": "t", "path": "p"}},
        derived_values={"c": {"value": ["Esteban Ocon", "Nico Hulkenberg"], "tool": "t", "path": "data.retirements"}},
        tool_calls=[], caveats=[],
    )
    run = InvestigationRun(
        findings=[finding], rejected_findings=[], call_log=[], model="m", input_tokens=1, output_tokens=1, cost_usd=0.0,
        final_stop_reason="tool_use", rounds_used=1, event_name="Monaco Grand Prix", source_methodology_version="x",
    )
    record = truth_script.record_of(run, truth_script.MONACO)
    checks = record["checks"]
    assert set(checks["bound_driver_codes"]) == {"LEC", "MAG", "OCO", "HUL"}
    assert checks["bound_placement_bands"] == {"podium (1-3)": 1, "did not finish / start": 3}
    assert checks["monaco_lap1_retirees_named"] == ["Esteban Ocon", "Kevin Magnussen", "Nico Hulkenberg"] or set(checks["monaco_lap1_retirees_named"]) == {"Esteban Ocon", "Nico Hulkenberg", "Kevin Magnussen"}
    assert checks["gasly_bound"] is False


def test_the_scripts_never_take_a_key_as_an_argument(eval_script, truth_script):
    for module in (eval_script, truth_script):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "add_argument(\"--api-key\"" not in source and "add_argument('--api-key'" not in source


def test_a_cut_off_question_is_recorded_incomplete_not_scored_and_its_spend_counts(eval_script, tmp_path, monkeypatch):
    from saif1.agent.investigator import IncompleteRunError

    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)

    def truncated(year, round_number, session_type, question, model=DEFAULT_MODEL, **kwargs):
        try:
            question_mode.answer_question(year, round_number, session_type, question, model=model,
                                          client=_FakeClient([_response("max_tokens", [], input_tokens=2_000_000, output_tokens=1500)]))
        except IncompleteRunError as exc:
            raise exc

    monkeypatch.setattr(eval_script, "answer_question", truncated)
    code = eval_script.main(["--out-dir", str(tmp_path / "out"), "--budget-usd", "5", "--only", "A01,A02", "--env-file", str(tmp_path / "none.env")])
    results = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    assert code == 2
    assert set(results["_incomplete"]) == {"A01"}          # the second question is never asked: 2M in = $10 > the $5 budget
    assert results["_incomplete"]["A01"]["reason"] == "stop_reason:max_tokens" and results["_incomplete"]["A01"]["cost_usd"] == pytest.approx(10.0375)
    assert not [k for k in results if not k.startswith("_")]   # nothing scored: an incomplete run is not a failure
    text = next((tmp_path / "out").glob("eval_report_*.md")).read_text(encoding="utf-8")
    assert "INCOMPLETE runs (1)" in text and "stop_reason:max_tokens" in text and "$10.0375" in text


def test_only_runs_the_named_questions(eval_script, tmp_path, monkeypatch):
    code, calls = _run_eval_main(eval_script, tmp_path, monkeypatch, per_question_cost=0.0, budget=100, extra=("--only", "A03,F05"))
    assert len(calls) == 2
