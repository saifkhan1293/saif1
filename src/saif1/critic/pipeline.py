"""The two-layer critic pipeline and its scoring.

    review(input)  ->  Layer 1 (deterministic, free) -> Layer 2 (model) ONLY on
                       what survives Layer 1.

If Layer 1 raises any issue the review is decided there (`revise`, with the
deterministic remedies) and Layer 2 is not run - "Layer 2 only sees what
survives" - unless `layer2_on_flagged` is set (used to measure what the model
would have added). The critic reviews an answer that has ALREADY passed the
validator: it is the second gate, and its output is advisory metadata.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Optional

from saif1.critic.layer1 import run_layer1
from saif1.critic.layer2 import review_with_model
from saif1.critic.types import CriticInput, Issue, Review

_VERDICT_ORDER = {"accept": 0, "revise": 1, "reject": 2}


def review(ci: CriticInput, *, client: Any = None, model: Optional[str] = None, run_layer2: bool = True,
           layer2_on_flagged: bool = False, cost_per_mtok: Optional[dict] = None) -> Review:
    layer1 = run_layer1(ci)
    if ci.status == "declined":
        return Review(verdict="accept", issues=(), layers_run=(1,))
    l1_verdict = "revise" if layer1 else "accept"
    if layer1 and not layer2_on_flagged:
        return Review(verdict=l1_verdict, issues=tuple(layer1), layers_run=(1,))
    if not run_layer2:
        return Review(verdict=l1_verdict, issues=tuple(layer1), layers_run=(1,))
    kwargs = {"client": client, "cost_per_mtok": cost_per_mtok, "prior_issues": layer1}
    if model:
        kwargs["model"] = model
    l2 = review_with_model(ci, **kwargs)
    verdict = max(l1_verdict, l2.verdict, key=lambda v: _VERDICT_ORDER[v])
    return Review(verdict=verdict, issues=tuple(layer1) + l2.issues, layers_run=(1, 2), model=l2.model, input_tokens=l2.input_tokens,
                  output_tokens=l2.output_tokens, cost_usd=l2.cost_usd, rounds_used=l2.rounds_used, tool_calls=l2.tool_calls,
                  discarded_issues=l2.discarded_issues, repair_offered=l2.repair_offered)


# --------------------------------------------------------------------- scoring

def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", text.lower()))


def issue_matches_entry(issue: Issue, entry: dict[str, Any]) -> bool:
    """Does this critic issue address THIS flaw? A non-accept verdict about
    something else is not a catch.
      - Layer 1: only if the issue comes from one of the entry's l1_checks (a
        deterministic issue quotes the whole answer, so overlap says nothing).
      - Whole-answer flaws (K02, K21): the issue carries one of the entry's
        whole_answer_categories.
      - Otherwise the issue must QUOTE the flawed phrase: its excerpt contains,
        or is contained in, the entry's `anchor`, or at least 60% of the anchor's
        words are in the excerpt - and the excerpt must not simply be the whole
        answer (quoting everything targets nothing)."""
    if issue.layer == 1:
        return issue.check in entry.get("l1_checks", [])
    if issue.category in entry.get("whole_answer_categories", []):
        return True
    anchor = entry.get("anchor")
    if not anchor:
        return False
    whole = re.sub(r"\s+", " ", entry["critic_input"]["text"]).strip().lower()
    e = re.sub(r"\s+", " ", issue.claim_excerpt).strip().lower()
    if e == whole or len(e) > 350:
        return False
    a = anchor.lower()
    if a in e or e in a:
        return True
    at = _tokens(anchor)
    return bool(at) and len(at & _tokens(issue.claim_excerpt)) / len(at) >= 0.6


def score_flawed(entry: dict[str, Any], rev: Review) -> dict[str, Any]:
    matching = [i for i in rev.issues if issue_matches_entry(i, entry)]
    return {
        "id": entry["id"], "flaw_class": entry["flaw_class"], "decidability": entry["decidability"], "severity": entry["severity"],
        "verdict": rev.verdict, "expected_verdict": entry["expected_verdict"],
        "flagged": rev.verdict != "accept",                       # the answer was not waved through
        "caught": bool(matching),                                 # ...and the critic named THIS flaw
        "caught_by_layer": sorted({i.layer for i in matching}),
        "verdict_matches": rev.verdict == entry["expected_verdict"],
    }


def score_control(entry: dict[str, Any], rev: Review) -> dict[str, Any]:
    return {"id": entry["id"], "verdict": rev.verdict, "false_positive": rev.verdict != "accept",
            "layer1_false_positive": any(i.layer == 1 for i in rev.issues),
            "issues": [{"check": i.check, "category": i.category, "excerpt": i.claim_excerpt[:120]} for i in rev.issues]}


def summarise(flawed_scores: list[dict], control_scores: list[dict]) -> dict[str, Any]:
    by_class: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "caught": 0, "flagged": 0})
    by_dec: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "caught": 0, "flagged": 0})
    for s in flawed_scores:
        for table, key in ((by_class, s["flaw_class"]), (by_dec, s["decidability"])):
            table[key]["n"] += 1
            table[key]["caught"] += s["caught"]
            table[key]["flagged"] += s["flagged"]
    return {
        "flawed": {"n": len(flawed_scores), "caught": sum(s["caught"] for s in flawed_scores), "flagged": sum(s["flagged"] for s in flawed_scores),
                   "verdict_matches": sum(s["verdict_matches"] for s in flawed_scores)},
        "controls": {"n": len(control_scores), "false_positives": sum(s["false_positive"] for s in control_scores),
                     "layer1_false_positives": sum(s["layer1_false_positive"] for s in control_scores)},
        "by_flaw_class": dict(by_class), "by_decidability": dict(by_dec),
    }
