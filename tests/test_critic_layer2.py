"""Layer 2 (model critic) and the pipeline, with a scripted client - no API calls."""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from saif1.agent.investigator import IncompleteRunError
from saif1.critic import pipeline
from saif1.critic.layer2 import review_with_model
from saif1.critic.types import CriticInput, Issue

SESSION = {"year": 2024, "round_number": 1, "session_type": "R"}
TEXT = "The winner was first. He held position throughout."


def ci(text=TEXT, status="answered"):
    return CriticInput(kind="answer_object", session=SESSION, text=text, status=status, question="Who won?")


def use(name, inp, id="t1"):
    return NS(type="tool_use", name=name, input=inp, id=id)


def resp(blocks, stop="tool_use"):
    return NS(content=blocks, stop_reason=stop, usage=NS(input_tokens=100, output_tokens=10))


class Client:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        return self.responses.pop(0)


def submit(verdict, issues=()):
    return use("submit_review", {"verdict": verdict, "issues": list(issues)}, "s1")


def issue(excerpt, cat="unbound_claim"):
    return {"claim_excerpt": excerpt, "category": cat, "severity": "medium", "evidence": "checked", "remedy": "bind it"}


def run(client, c=None, **kw):
    return review_with_model(c or ci(), client=client, model="claude-sonnet-5", cost_per_mtok={"input": 2, "output": 10}, **kw)


def test_accept_with_no_issues():
    r = run(Client([resp([submit("accept")])]))
    assert r.verdict == "accept" and r.issues == () and r.cost_usd > 0


def test_verbatim_issue_is_kept_and_invented_quote_is_discarded():
    r = run(Client([resp([submit("revise", [issue("held position throughout"), issue("never said this")])])]))
    assert [i.claim_excerpt for i in r.issues] == ["held position throughout"]
    assert len(r.discarded_issues) == 1 and r.verdict == "revise"


def test_only_invented_quotes_never_silently_accepts():
    r = run(Client([resp([submit("revise", [issue("never said this")])])]))
    assert r.issues == () and r.verdict == "revise"


def test_invalid_submission_gets_one_repair_turn():
    c = Client([resp([submit("accept", [issue("held position")])]), resp([submit("revise", [issue("held position")])])])
    r = run(c)
    assert r.repair_offered and r.verdict == "revise" and len(c.calls) == 2


def test_second_invalid_submission_is_final_not_looped():
    bad = lambda: resp([submit("revise", [])])
    c = Client([bad(), bad()])
    r = run(c)
    assert len(c.calls) == 2 and r.verdict == "accept"  # nothing usable quoted, nothing discarded


@pytest.mark.parametrize("responses,reason", [
    ([resp([], stop="max_tokens")], "stop_reason:max_tokens"),
    ([resp([], stop="end_turn")], "stop_reason:end_turn"),
])
def test_run_without_a_submission_raises_incomplete_never_accept(responses, reason):
    with pytest.raises(IncompleteRunError) as e:
        run(Client(responses))
    assert reason in str(e.value.reason) or e.value.reason == reason


def test_running_out_of_rounds_raises_incomplete():
    lookups = [resp([use("get_session_summary", dict(SESSION), f"t{n}")]) for n in range(20)]
    with pytest.raises(IncompleteRunError):
        run(Client(lookups))


def test_tools_are_scoped_to_the_answers_session():
    other = {"year": 2023, "round_number": 5, "session_type": "R"}
    c = Client([resp([use("get_session_summary", other)]), resp([submit("accept")])])
    r = run(c)
    assert r.verdict == "accept"
    result = next(x for m in c.calls[1]["messages"] if isinstance(m["content"], list) for x in m["content"]
                  if isinstance(x, dict) and x.get("tool_use_id") == "t1")
    assert result.get("is_error") or "session" in str(result["content"]).lower()


def test_critic_has_no_terminal_answer_tools_and_a_submit_tool():
    c = Client([resp([submit("accept")])])
    run(c)
    names = {t["name"] for t in c.calls[0]["tools"]}
    assert "submit_review" in names and not any(n.startswith("submit_answer") or n == "decline" for n in names)


def test_prior_issues_are_shown_and_answer_is_framed_as_data():
    c = Client([resp([submit("accept")])])
    prior = [Issue("x_check", 1, "primary_statistic", "high", "t", "MSG-PRIOR", "r")]
    run(c, prior_issues=prior)
    msg = c.calls[0]["messages"][0]["content"]
    assert "MSG-PRIOR" in msg and "<answer>" in msg and "DATA" in c.calls[0]["system"]


# ---- pipeline

def test_pipeline_layer1_flag_short_circuits_layer2(monkeypatch):
    fl = Issue("primary_statistic_reversal", 1, "primary_statistic", "high", "x", "m", "r")
    monkeypatch.setattr(pipeline, "run_layer1", lambda c: [fl])
    monkeypatch.setattr(pipeline, "review_with_model", lambda *a, **k: pytest.fail("layer 2 must not run"))
    r = pipeline.review(ci())
    assert r.verdict == "revise" and r.layers_run == (1,)


def test_pipeline_declined_answers_are_skipped(monkeypatch):
    monkeypatch.setattr(pipeline, "review_with_model", lambda *a, **k: pytest.fail("no"))
    assert pipeline.review(ci(status="declined")).verdict == "accept"


def test_pipeline_runs_layer2_on_survivors_and_takes_worst_verdict(monkeypatch):
    monkeypatch.setattr(pipeline, "run_layer1", lambda c: [])
    l2 = pipeline.Review(verdict="reject", issues=(), layers_run=(2,), cost_usd=0.1)
    monkeypatch.setattr(pipeline, "review_with_model", lambda *a, **k: l2)
    r = pipeline.review(ci())
    assert r.verdict == "reject" and r.layers_run == (1, 2)


# ---- matching rules

def test_matching_rules():
    entry = {"critic_input": {"text": TEXT}, "anchor": "held position throughout", "l1_checks": ["c1"], "whole_answer_categories": ["status_mismatch"]}
    m = pipeline.issue_matches_entry
    assert m(Issue("model_review", 2, "unbound_claim", "low", "He held position throughout.", "", ""), entry)
    assert not m(Issue("model_review", 2, "unbound_claim", "low", TEXT, "", ""), entry)         # quoting everything targets nothing
    assert not m(Issue("model_review", 2, "overclaim", "low", "The winner", "", ""), entry)
    assert m(Issue("model_review", 2, "status_mismatch", "low", "The winner", "", ""), entry)   # whole-answer category
    assert m(Issue("c1", 1, "x", "low", TEXT, "", ""), entry) and not m(Issue("other", 1, "x", "low", TEXT, "", ""), entry)
