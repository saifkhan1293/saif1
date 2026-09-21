"""The critic runner spends real money: key handling, the budget stop, resume, and
incomplete-run handling, all with review_with_model replaced (no API calls)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from saif1.agent.investigator import IncompleteRunError
from saif1.critic.types import Review

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_critic_eval", ROOT / "scripts" / "run_critic_eval.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

SECRET = "sk-ant-TESTSENTINEL-0000"
ONLY = "K04,K05,K06,K07,G01,G02"   # none of these is flagged by Layer 1, so each needs a Layer 2 call


def fake_review(cost, calls, fail_ids=()):
    def _fn(ci, *, model, prior_issues=None, **_):
        calls.append(ci.text)
        if len(calls) in fail_ids:
            raise IncompleteRunError("stop_reason:end_turn", Review(verdict="accept", issues=(), layers_run=(2,), cost_usd=cost, rounds_used=3))
        return Review(verdict="accept", issues=(), layers_run=(2,), model=model, cost_usd=cost, rounds_used=1)
    return _fn


def run(tmp_path, *extra):
    return runner.main(["--only", ONLY, "--out-dir", str(tmp_path), "--env-file", str(tmp_path / "no.env"), *extra])


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)


def store(tmp_path):
    return json.loads((tmp_path / "critic_results.json").read_text(encoding="utf-8"))


def test_missing_key_runs_nothing_at_layer2_but_saves_layer1(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    calls = []
    monkeypatch.setattr(runner, "review_with_model", fake_review(0.1, calls))
    assert run(tmp_path) == 1 and calls == [] and store(tmp_path)["records"]


def test_budget_stop_halts_the_run_and_reports_it(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "review_with_model", fake_review(1.0, calls))
    rc = run(tmp_path, "--budget-usd", "2.5")
    assert rc == 2 and len(calls) == 3            # 1.0 x 3 = 3.0 >= 2.5: the fourth call is never made
    report = next(tmp_path.glob("critic_report_*.md")).read_text(encoding="utf-8")
    assert "INCOMPLETE - budget" in report


def test_budget_zero_makes_no_calls(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "review_with_model", fake_review(1.0, calls))
    assert run(tmp_path, "--budget-usd", "0") == 2 and calls == []


def test_resume_does_not_redo_completed_reviews_and_spend_carries_over(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "review_with_model", fake_review(1.0, calls))
    run(tmp_path, "--budget-usd", "2.5")
    first = len(calls)
    assert run(tmp_path, "--budget-usd", "100") == 0
    assert len(calls) == 6                                  # the distinct artifacts among ONLY, each reviewed exactly once
    assert len(set(calls)) == len(calls)                    # no artifact reviewed twice
    assert first == 3
    assert run(tmp_path, "--budget-usd", "100") == 0 and len(calls) == 6   # a third run adds nothing
    n = len(calls)
    run(tmp_path, "--budget-usd", "100")
    assert len(calls) == n


def test_spend_carries_across_runs_into_the_guard(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "review_with_model", fake_review(1.0, calls))
    run(tmp_path, "--budget-usd", "2.5")                    # spends 3.0
    before = len(calls)
    assert run(tmp_path, "--budget-usd", "3.0") == 2 and len(calls) == before   # already at the guard: nothing more


def test_incomplete_is_recorded_not_accepted_and_is_not_retried_by_default(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "review_with_model", fake_review(0.5, calls, fail_ids=(1,)))
    assert run(tmp_path) == 2
    st = store(tmp_path)
    assert len(st["incomplete"]) == 1
    (key,) = st["incomplete"]
    assert st["records"][key]["layers_run"] == [1]         # still a Layer-1-only record: never turned into an accept
    n = len(calls)
    run(tmp_path)
    assert len(calls) == n                                  # not silently retried


def test_retry_incomplete_reruns_only_that_review_and_keeps_its_spend(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "review_with_model", fake_review(0.5, calls, fail_ids=(1,)))
    run(tmp_path, "--budget-usd", "100")
    n = len(calls)
    assert run(tmp_path, "--retry-incomplete", "--budget-usd", "100") == 0
    assert len(calls) == n + 1
    st = store(tmp_path)
    assert st["incomplete"] == {} and st["meta"]["retried_incomplete_usd"] == 0.5
    assert "$" in next(iter(sorted(tmp_path.glob("critic_report_*.md")))).read_text(encoding="utf-8")


def test_the_api_key_never_appears_in_any_output(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(runner, "review_with_model", fake_review(0.1, calls))
    run(tmp_path)
    out = capsys.readouterr()
    assert SECRET not in out.out and SECRET not in out.err
    for f in tmp_path.iterdir():
        assert SECRET not in f.read_text(encoding="utf-8"), f.name


def test_unknown_model_is_refused_before_any_call(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "review_with_model", fake_review(0.1, calls))
    assert run(tmp_path, "--model", "no-such-model") == 1 and calls == []
