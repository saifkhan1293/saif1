"""Types for the Phase 3 critic: the second gate, after the structural validator.

The critic reviews an answer that has ALREADY passed the validator. Its output
is ADVISORY METADATA attached to the answer - never a silent edit: a revised
claim is produced by the answering model, not by the critic.

Verdicts:
    accept - the claim stands as written.
    revise - the claim is true (or its core stands) but improperly expressed;
             each issue's `remedy` names what to do (bind this value, add this
             caveat, lead with the median, drop this sentence).
    reject - the answer must not stand (false, unsound or unsupportable at its
             core, e.g. an answer to a question the data cannot answer).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

VERDICTS = ("accept", "revise", "reject")

# What an issue can be about. Fixed vocabulary, defined in general terms (see
# layer2._SYSTEM_PROMPT); Layer 1 issues use the same names.
ISSUE_CATEGORIES = (
    "unsupported_addition",        # asserts a circumstance/intent/condition no tool can support
    "unbound_claim",               # checkable against tool data but bound to no cited value
    "status_mismatch",             # answered although the data cannot answer (or a mislabelled status)
    "methodology_misdescription",  # misstates how a SAIF1 field or metric is computed
    "unsound_inference",           # the conclusion may be true but the reasoning does not establish it
    "causal_narrative",            # implies a cause or sequence the data does not establish
    "conflation",                  # treats one measured quantity as another
    "overclaim",                   # asserts more (or the negative) than the data support
    "vacuous_caveat",              # a caveat that only restates the claim
    "missing_caveat",              # a known limit of a cited field is not stated
    "misleading_phrasing",         # correct facts phrased to imply something unsupported
    "false_statement",             # says something false about what the persisted data records
    "primary_statistic",           # leads with the secondary statistic where the primary reverses it
)
SEVERITIES = ("high", "medium", "low")


@dataclass(frozen=True)
class CriticInput:
    """What the critic reviews: one answer (or finding), its bound values, and
    the session it is about. `values` are records {value, tool, path[, arguments]}
    - the validator's audit trail, exactly as an accepted answer carries it."""

    kind: str
    session: dict[str, Any]
    text: str
    status: str = "answered"
    question: Optional[str] = None
    values: list[dict[str, Any]] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CriticInput":
        return cls(
            kind=data.get("kind", "answer_object"), session=data["session"], text=data["text"],
            status=data.get("status", "answered"), question=data.get("question"),
            values=list(data.get("values", [])), caveats=list(data.get("caveats", [])),
        )


@dataclass(frozen=True)
class Issue:
    check: str              # e.g. "primary_statistic_reversal" (Layer 1) or "model_review" (Layer 2)
    layer: int              # 1 = deterministic, 2 = model judgement
    category: str           # one of ISSUE_CATEGORIES
    severity: str           # one of SEVERITIES
    claim_excerpt: str      # verbatim text of the answer the issue is about
    message: str            # what is wrong
    remedy: str             # what to do about it - never a rewritten answer
    evidence: dict[str, Any] = field(default_factory=dict)  # what was checked (tool results, canonical text)


@dataclass(frozen=True)
class Review:
    verdict: str
    issues: tuple[Issue, ...]
    layers_run: tuple[int, ...]
    model: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    rounds_used: int = 0
    tool_calls: tuple[dict[str, Any], ...] = ()
    discarded_issues: tuple[dict[str, Any], ...] = ()   # model issues dropped because they quoted text not in the answer
    repair_offered: bool = False
