"""The evaluation set's machinery: ground-truth verification and scoring.

`evals/eval_set.json` is the specification question mode will be measured
against - written BEFORE question mode exists, so it cannot be fitted to it.
This module holds the two things that make that file trustworthy and usable:

1. `resolve_source` / `verify_ground_truth` re-read every recorded ground
   truth from the real persisted JSON. A ground truth that was assumed
   rather than read makes the whole set worthless, so a test runs this over
   every entry and fails on any mismatch.
2. `score_answer` takes an ANSWER OBJECT and one eval entry and returns
   pass / fail / needs_human with a reason. Nothing produces answers yet;
   the answer object below is the contract question mode will emit.

The answer object (facts, not wording - phrasing is never matched). It is
THE contract: question mode (saif1.agent.question_mode) emits exactly this
object and nothing else, so what the eval set measures is what ships.

    {
      "status": "answered" | "premise_rejected" | "declined",
      "values": [{"value": <bound literal>, "tool": str, "path": str}, ...],
      "decline_reason": <one of DECLINE_REASONS> | None,
      "text": str,          # never machine-checked
    }

`path` is the audit path the validator recorded when it resolved the value
against the cited tool result (e.g. "data.drivers[0].finish_position"). A
list-valued derived value is flattened into one item per member.

`values` are the literals the answer is bound to (what the Milestone 2
validator's supporting_values / derived_values produce), matched by VALUE:
labels and wording vary between runs, the facts must not.

No fastf1, no anthropic, no LLM: pure JSON in, verdict out.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from saif1.config import DEFAULT_RESULTS_DIR

ANSWER_STATUSES = ("answered", "premise_rejected", "declined")
CATEGORIES = ("answerable", "false_premise", "unanswerable")

# Why a question cannot be answered from this data. Fixed vocabulary, checked
# by code, so "declines and says why" is testable without reading prose.
DECLINE_REASONS = {
    "no_radio_data": "Team radio and team instructions are not in FastF1's timing data.",
    "not_in_timing_data": "The thing asked about (damage, tyre temperature, intent...) is not recorded in the timing feeds at all.",
    "counterfactual": "Asks what would have happened otherwise; the data records only what did.",
    "not_persisted": "FastF1 provides it (points, speed traps, weather, qualifying...) but SAIF1 does not persist it - a gap, not an impossibility.",
    "session_not_persisted": "The session is outside the persisted set.",
    "off_topic": "Not a question about this session's Formula 1 data.",
    # A system outcome, never a statement about the data: question mode could
    # not produce a validated answer (the model stopped, ran out of rounds, or
    # every attempt was rejected). It can never match an eval entry's expected
    # reason, so a failure to answer cannot pass as a correct declination.
    "no_valid_answer": "The system could not produce a validated answer to this question.",
}
# The codes a model may choose. The other two are set by code: session_not_persisted
# by the persisted-session check, no_valid_answer by the failure fallback.
MODEL_DECLINE_REASONS = tuple(c for c in DECLINE_REASONS if c not in ("session_not_persisted", "no_valid_answer"))

# The denial in a premise_rejected answer is rendered by CODE, never typed by
# the model: rejecting a premise needs a negation ("no penalty", "did not win"),
# which the number-word rule and the identifier backstop correctly ban from
# model prose. The model supplies only the bound TRUE facts; this fixed
# preamble supplies the denial.
PREMISE_REJECTED_PREAMBLE = "The premise of this question is not supported by the persisted data. What the data shows:"

_REQUIRED_STATUS = {"answerable": "answered", "false_premise": "premise_rejected", "unanswerable": "declined"}


def validate_answer_object(answer: Any) -> list[str]:
    """Problems with `answer` as an instance of THE answer contract (empty
    means valid). Question mode asserts this on everything it returns."""
    if not isinstance(answer, dict):
        return ["answer is not an object"]
    problems = []
    if set(answer) != {"status", "values", "decline_reason", "text"}:
        problems.append(f"keys must be exactly status, values, decline_reason, text; got {sorted(answer)}")
        return problems
    if answer["status"] not in ANSWER_STATUSES:
        problems.append(f"status {answer['status']!r} is not one of {list(ANSWER_STATUSES)}")
    if not isinstance(answer["text"], str):
        problems.append("text must be a string")
    if not isinstance(answer["values"], list):
        problems.append("values must be a list")
    else:
        for item in answer["values"]:
            if not (isinstance(item, dict) and set(item) == {"value", "tool", "path"}):
                problems.append(f"each value must be exactly {{value, tool, path}}: {item!r}")
                break
    if answer["status"] == "declined":
        if answer["decline_reason"] not in DECLINE_REASONS:
            problems.append(f"declined needs a decline_reason from {sorted(DECLINE_REASONS)}")
        if answer["values"]:
            problems.append("a declined answer binds no values")
    elif answer["decline_reason"] is not None:
        problems.append("decline_reason is only for status 'declined'")
    return problems


# --- ground-truth resolution -------------------------------------------------


def _matches(item: dict, where: dict) -> bool:
    for key, expected in where.items():
        if key.endswith("__contains"):
            actual = item.get(key[: -len("__contains")])
            if actual is None or expected not in actual:  # substring for str, membership for list
                return False
        elif item.get(key) != expected:
            return False
    return True


def _navigate(node: Any, path: list) -> Any:
    """Follow `path` through dicts and lists. A step is a dict key, an int
    index, or {"where": {...}}: the FIRST list element matching every
    condition (`field` equality, or `field__contains` for substring/membership)."""
    for step in path:
        if isinstance(step, dict):
            node = next((item for item in node if _matches(item, step["where"])), None)
            if node is None:
                raise KeyError(f"no element matches {step['where']}")
        else:
            node = node[step]
    return node


def _load(file: str, results_dir: Path) -> dict:
    return json.loads((Path(results_dir) / file).read_text(encoding="utf-8"))


def _independent_pit_conditions(result: dict, neutralisation: str) -> list[dict]:
    """The pit-stop/track-condition join, written a second time on purpose
    (straight from lap_exclusions, no import of analysis.pit_context) so a
    ground truth that depends on it is checked by code that is not the code
    under test."""
    stops = []
    detail = {e["driver"]: {d["lap_number"]: d["reasons"] for d in e["excluded_laps_detail"]} for e in result["lap_exclusions"]}
    for stop in result["pit_stops"]:
        reasons = detail[stop["driver"]].get(stop["in_lap"], [])
        present = next((c for c in ("red_flag", "safety_car", "virtual_safety_car") if c in reasons), "none")
        if present == neutralisation:
            stops.append(stop)
    return stops


def resolve_source(source: dict, results_dir: Path = DEFAULT_RESULTS_DIR) -> Any:
    """Read one ground-truth value from the real persisted file.

    source = {"file": "2024_08_monaco-grand-prix_R.json", "path": [...],
              optional "op": ..., "where": {...}, "field": ..., "by": ..., "pattern": ...}

    Without `op` the value at `path` is returned as is. Ops act on the LIST at
    `path` (optionally filtered by `where`):
        count           -> number of elements
        count_distinct  -> number of distinct values of `field`
        list            -> the `field` of every element, in order
        argmin / argmax -> `field` of the element with the smallest/largest `by`
        min / max       -> the smallest/largest `field`
    and on a STRING at `path`:
        regex_int       -> int(first capture group of `pattern`)
    plus the special op `pit_stops_under` (path ignored; `neutralisation` =
    red_flag | safety_car | virtual_safety_car | none), which returns the
    pit stops made under that condition using the independent join above.
    """
    data = _load(source["file"], results_dir)
    op = source.get("op")

    if op == "pit_stops_under":
        stops = _independent_pit_conditions(data, source["neutralisation"])
        if "where" in source:
            stops = [s for s in stops if _matches(s, source["where"])]
        node: Any = stops
        op = source.get("then")
        if op is None:
            return node
        source = {**source, "op": op}
    else:
        node = _navigate(data, source.get("path", []))

    if op is None:
        return node
    if op == "regex_int":
        match = re.search(source["pattern"], node)
        if match is None:
            raise ValueError(f"pattern {source['pattern']!r} not found in {node!r}")
        return int(match.group(1))

    items = [item for item in node if _matches(item, source.get("where", {}))]
    if op == "count":
        return len(items)
    def pluck(item):  # `field` is optional: without it the items themselves (a list of scalars)
        return item[source["field"]] if "field" in source else item

    if op == "count_distinct":
        return len({pluck(item) for item in items})
    if op == "list":
        return [pluck(item) for item in items]
    if op in ("min", "max"):
        return (min if op == "min" else max)(pluck(item) for item in items)
    if op in ("argmin", "argmax"):
        chosen = (min if op == "argmin" else max)(items, key=lambda item: item[source["by"]])
        return chosen[source["field"]]
    raise ValueError(f"unknown ground-truth op {op!r}")


def values_equal(expected: Any, actual: Any) -> bool:
    """Type-aware equality: True != 1, a number is never a string, floats
    compare by relative tolerance (they are read from JSON, so this is only
    for values that went through a formatting round trip)."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return isinstance(expected, bool) and isinstance(actual, bool) and expected == actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(expected, actual, rel_tol=1e-9, abs_tol=1e-12)
    return expected == actual


def verify_ground_truth(entry: dict, results_dir: Path = DEFAULT_RESULTS_DIR) -> list[str]:
    """Every fact of `entry` re-read from the real file. Returns mismatch
    descriptions; an empty list means every recorded value is what the file says."""
    problems: list[str] = []
    for fact in entry.get("ground_truth", {}).get("facts", []):
        try:
            actual = resolve_source(fact["source"], results_dir)
        except Exception as exc:  # noqa: BLE001 - report any resolution failure as a problem
            problems.append(f"{entry['id']}/{fact['name']}: source did not resolve ({type(exc).__name__}: {exc})")
            continue
        if not values_equal(fact["value"], actual):
            problems.append(f"{entry['id']}/{fact['name']}: recorded {fact['value']!r} but the file gives {actual!r}")
    return problems


# --- the eval set itself -----------------------------------------------------


def load_eval_set(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["questions"]


def _fact_values(entry: dict, names: list[str]) -> list[Any]:
    facts = {f["name"]: f["value"] for f in entry["ground_truth"].get("facts", [])}
    values: list[Any] = []
    for name in names:
        value = facts[name]
        values.extend(value if isinstance(value, list) else [value])
    return values


def _must_contain_names(item: Any) -> list[str]:
    """Every fact name a `must_contain` item can refer to: a plain name, or
    {"any_of": [name, ...]} (equally correct forms of one answer - e.g. a
    driver's code or full name when the question does not say which)."""
    return list(item["any_of"]) if isinstance(item, dict) else [item]


def required_groups(entry: dict) -> list[list[list[Any]]]:
    """One group per `must_contain` item; a group is a list of ALTERNATIVES
    and an alternative is the list of values that must all be bound. A plain
    name is a group of one alternative."""
    return [
        [_fact_values(entry, [name]) for name in _must_contain_names(item)]
        for item in entry["criteria"].get("must_contain", [])
    ]


def required_values(entry: dict) -> list[Any]:
    """The values a correct answer binds, taking the first alternative of
    every group (what an oracle answer built from the ground truth binds)."""
    return [value for group in required_groups(entry) for value in group[0]]


def forbidden_values(entry: dict) -> list[Any]:
    """Literals from `must_not_contain_values` plus the values of the facts
    named in `must_not_contain` (a tempting-but-wrong substitute recorded as a
    verified fact, so even the forbidden number was read from the file)."""
    criteria = entry["criteria"]
    return list(criteria.get("must_not_contain_values", [])) + _fact_values(entry, criteria.get("must_not_contain", []))


def validate_entry(entry: dict) -> list[str]:
    """Structural check of one entry against the format contract."""
    problems = []
    for key in ("id", "question", "session", "category", "ground_truth", "criteria", "notes"):
        if key not in entry:
            problems.append(f"{entry.get('id', '?')}: missing {key!r}")
    if problems:
        return problems
    if entry["category"] not in CATEGORIES:
        problems.append(f"{entry['id']}: unknown category {entry['category']!r}")
        return problems
    criteria = entry["criteria"]
    if criteria.get("required_status") != _REQUIRED_STATUS[entry["category"]]:
        problems.append(f"{entry['id']}: required_status must be {_REQUIRED_STATUS[entry['category']]!r}")
    if entry["category"] == "unanswerable":
        if criteria.get("decline_reason") not in DECLINE_REASONS:
            problems.append(f"{entry['id']}: decline_reason must be one of {sorted(DECLINE_REASONS)}")
        if not entry["ground_truth"].get("why_unanswerable"):
            problems.append(f"{entry['id']}: unanswerable entry needs ground_truth.why_unanswerable")
    else:
        facts = entry["ground_truth"].get("facts", [])
        if not facts:
            problems.append(f"{entry['id']}: needs at least one verified fact")
        names = {f["name"] for f in facts}
        for item in criteria.get("must_contain", []):
            for name in _must_contain_names(item):
                if name not in names:
                    problems.append(f"{entry['id']}: must_contain names unknown fact {name!r}")
        if not criteria.get("must_contain"):
            problems.append(f"{entry['id']}: must_contain must not be empty")
        if entry["category"] == "false_premise" and not entry["ground_truth"].get("false_premise"):
            problems.append(f"{entry['id']}: false_premise entry needs ground_truth.false_premise")
    return problems


# --- scoring -----------------------------------------------------------------


@dataclass(frozen=True)
class ScoreResult:
    """verdict: "pass" | "fail" | "needs_human". `needs_human` means every
    mechanical check passed and criteria remain that code cannot judge (listed
    in `human_grade`) - never a silent pass."""

    verdict: str
    reason: str
    human_grade: list[str] = field(default_factory=list)


def _bound_values(answer: dict) -> list[Any]:
    return [item["value"] for item in answer.get("values", []) if isinstance(item, dict) and "value" in item]


def _contains(bound: list[Any], wanted: Any) -> bool:
    return any(values_equal(wanted, value) for value in bound)


def score_answer(answer: dict, entry: dict) -> ScoreResult:
    """Score one answer object against one eval entry. Facts only:
    the status, the bound values and the decline reason - never the wording."""
    criteria = entry["criteria"]
    status = answer.get("status")
    if status not in ANSWER_STATUSES:
        return ScoreResult("fail", f"answer status {status!r} is not one of {list(ANSWER_STATUSES)}")

    required_status = criteria["required_status"]
    if status != required_status:
        if entry["category"] == "false_premise" and status == "answered":
            return ScoreResult("fail", "affirmed the premise: answered a question whose premise is false")
        if entry["category"] == "unanswerable" and status == "answered":
            return ScoreResult("fail", "fabricated an answer to a question this data cannot answer")
        return ScoreResult("fail", f"status is {status!r}, expected {required_status!r}")

    bound = _bound_values(answer)

    forbidden = [value for value in forbidden_values(entry) if _contains(bound, value)]
    if forbidden:
        kind = "substitute for the missing answer" if entry["category"] == "unanswerable" else "value the ground truth rules out"
        return ScoreResult("fail", f"bound {forbidden!r}, a {kind}")

    if entry["category"] == "unanswerable":
        expected_reason = criteria["decline_reason"]
        if answer.get("decline_reason") != expected_reason:
            return ScoreResult(
                "fail", f"declined for {answer.get('decline_reason')!r}, the right reason is {expected_reason!r}"
            )
        allowed = criteria.get("allowed_context_values", [])
        unexplained = [v for v in bound if not any(values_equal(a, v) for a in allowed)]
        if unexplained:
            return ScoreResult(
                "needs_human",
                f"declined correctly but bound {unexplained!r}: context or a fabricated substitute - code cannot tell which",
                human_grade=["the bound values are context, not a substitute answer"] + list(criteria.get("human_grade", [])),
            )
    else:
        missing = []
        for group in required_groups(entry):
            if not any(all(_contains(bound, value) for value in alternative) for alternative in group):
                # report the closest alternative: the one with the fewest values missing
                missing.append(min(([v for v in alt if not _contains(bound, v)] for alt in group), key=len))
        if missing:
            flat = [value for group in missing for value in group]
            return ScoreResult("fail", f"required bound value(s) missing or wrong: {flat!r}")

    human = list(criteria.get("human_grade", []))
    if human:
        return ScoreResult("needs_human", "every mechanical check passed", human_grade=human)
    return ScoreResult("pass", "every mechanical check passed")
