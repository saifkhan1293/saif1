"""Layer 1 of the critic: DETERMINISTIC pre-checks. No LLM, no cost.

Each check decides exactly what code can decide - the project's principle is
deterministic where possible and a model only where judgement is genuinely
required. Every check reads the answer's own bound values and text, plus data
that is already persisted (tool results, the file's quality_policy_definitions);
none guesses.

The bar is ZERO false positives on good answers. A check that fires on a good
answer is a wrong check: it is fixed, never given a threshold - and if a rule
cannot reach zero it belongs in Layer 2. tests/test_critic_layer1.py runs every
check over every control in evals/critic_set.json.

Deliberately imports no fastf1/anthropic/openai: it runs on persisted data via
the tool registry.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Optional

from saif1.agent.investigator import _navigate
from saif1.agent.tools import TOOLS, _find_session
from saif1.critic.types import CriticInput, Issue


# --------------------------------------------------------------------- helpers

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")
_NEGATIONS = ("not", "no", "never", "cannot", "can't", "isn't", "aren't", "without", "neither", "nor", "rather than", "instead of", "unavailable")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


def _negated(text: str, start: int, window: int = 3) -> bool:
    """A negation word within `window` words before `start` IN THE SAME CLAUSE
    (\"not stationary time\", \"no qualifying data\"). The clause is cut at the
    last punctuation mark, so an earlier, unrelated \"did not start\" cannot
    negate a later word."""
    clause = re.split(r"[.;:,()\[\]]", text[:start])[-1]
    words = re.findall(r"[A-Za-z']+", clause.lower())[-window:]
    joined = " ".join(words)
    return any(re.search(rf"\b{re.escape(n)}\b", joined) for n in _NEGATIONS)


def _call(tool: str, arguments: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Run a registry tool the way the agent did; the payload has the same
    {status, data, reason} shape the recorded audit paths (\"data.drivers[0]...\")
    were resolved against. None if the call is refused."""
    try:
        result = TOOLS[tool].func(**arguments)
    except (TypeError, ValueError, KeyError):
        return None
    return {"status": result.status, "data": result.data, "reason": result.reason}


def _session_args(ci: CriticInput) -> dict[str, Any]:
    s = ci.session
    return {"year": s["year"], "round_number": s["round_number"], "session_type": s["session_type"]}


def _record_args(ci: CriticInput, record: dict[str, Any]) -> dict[str, Any]:
    """The arguments a bound value's call was made with. An accepted question-mode
    answer carries only {value, tool, path}; the un-parameterised call for the
    session is then the one its path indexes into."""
    return dict(record.get("arguments") or _session_args(ci))


# ------------------------------------------------------- 1. primary statistic

_MEAN_WORDS = re.compile(r"\b(mean|average)\b", re.IGNORECASE)
_MEDIAN_WORDS = re.compile(r"\bmedian\b", re.IGNORECASE)


def check_primary_statistic_reversal(ci: CriticInput) -> list[Issue]:
    """A claim whose ordering REVERSES under SAIF1's primary statistic (the
    median - README "Analytical methodology") must not lead with the secondary
    one (the mean). Both figures are in the same tool result, so the comparison
    is exact: for every pair of bound `mean_lap_time_s` values the drivers'
    medians are read from the same result and the two orderings compared."""
    means = [v for v in ci.values if v.get("tool") == "get_race_pace" and re.search(r"\.mean_lap_time_s$", str(v.get("path", "")))]
    if len(means) < 2:
        return []
    lead = _sentences(ci.text)[0] if ci.text.strip() else ""
    if not _MEAN_WORDS.search(lead) or _MEDIAN_WORDS.search(lead):
        return []  # the claim does not lead with the mean (or already leads with the median)

    rows: dict[str, dict[str, Any]] = {}
    for record in means:
        payload = _call("get_race_pace", _record_args(ci, record))
        if payload is None or payload["status"] != "ok":
            continue
        data = payload["data"]
        ok, row = _navigate({"data": data}, re.sub(r"^data", "data", str(record["path"])).rsplit(".", 1)[0])
        if ok and isinstance(row, dict) and "driver" in row:
            rows[row["driver"]] = row
    drivers = sorted(rows)
    issues: list[Issue] = []
    for i, a in enumerate(drivers):
        for b in drivers[i + 1:]:
            ma, mb = rows[a].get("mean_lap_time_s"), rows[b].get("mean_lap_time_s")
            da, db = rows[a].get("median_lap_time_s"), rows[b].get("median_lap_time_s")
            if None in (ma, mb, da, db) or ma == mb or da == db:
                continue
            if (ma < mb) != (da < db):
                faster_median, slower_median = (a, b) if da < db else (b, a)
                issues.append(Issue(
                    check="primary_statistic_reversal", layer=1, category="primary_statistic", severity="high",
                    claim_excerpt=lead,
                    message=(f"The claim leads with the mean lap time, but under SAIF1's primary statistic (the median) the ordering "
                             f"reverses: {faster_median} is faster than {slower_median} on the median "
                             f"({rows[faster_median]['median_lap_time_s']:.3f}s vs {rows[slower_median]['median_lap_time_s']:.3f}s)."),
                    remedy=("Lead with the median - it is the project's designated representative statistic, far less sensitive to the outlier laps "
                            "that survive filtering - and give the mean only as the secondary figure."),
                    evidence={"drivers": {d: {"mean_lap_time_s": rows[d]["mean_lap_time_s"], "median_lap_time_s": rows[d]["median_lap_time_s"]} for d in (a, b)}},
                ))
    return issues


# -------------------------------------------------- 2. methodology description

_POLICY_WORDS = re.compile(r"representative|green[- ]flag|all[- ]usable|\bpolicy\b|filtered", re.IGNORECASE)
_EXCLUDE_VERBS = re.compile(r"exclud|filter|remov|discard|ignor|drop", re.IGNORECASE)


def check_methodology_misdescription(ci: CriticInput) -> list[Issue]:
    """A description of what a named quality policy excludes must match the
    persisted `quality_policy_definitions` text. Two contradictions are decided
    exactly: (1) an exclusion of statistical OUTLIERS - no policy excludes any
    (the median, not filtering, handles outliers); (2) yellow-flagged laps said
    to be excluded under representative_race_pace, whose definition says they
    are kept."""
    result = _find_session(ci.session["year"], ci.session["round_number"], ci.session["session_type"])
    if result is None:
        return []
    definitions: dict[str, str] = result.get("quality_policy_definitions", {})
    canonical_all = " ".join(definitions.values()).lower()
    issues: list[Issue] = []
    for sentence in _sentences(ci.text):
        if not (_POLICY_WORDS.search(sentence) and _EXCLUDE_VERBS.search(sentence)):
            continue
        if re.search(r"outlier", sentence, re.IGNORECASE) and "outlier" not in canonical_all:
            issues.append(Issue(
                check="methodology_misdescription", layer=1, category="methodology_misdescription", severity="medium",
                claim_excerpt=sentence,
                message="The answer says the pace policy excludes outlier laps. No quality policy excludes outliers: the persisted definitions name deleted, inaccurate, pit in/out and Safety Car / VSC / red-flag laps.",
                remedy="Describe the policy as its persisted definition does; outliers are handled by using the median, not by excluding laps.",
                evidence={"canonical": definitions},
            ))
        if (re.search(r"representative", sentence, re.IGNORECASE) and re.search(r"yellow", sentence, re.IGNORECASE)
                and re.search(r"exclud|remov|discard", sentence, re.IGNORECASE) and not re.search(r"\b(kept|retain|includ)", sentence, re.IGNORECASE)
                and "yellow-flagged laps are kept" in definitions.get("representative_race_pace", "").lower()):
            issues.append(Issue(
                check="methodology_misdescription", layer=1, category="methodology_misdescription", severity="medium",
                claim_excerpt=sentence,
                message="The answer says yellow-flagged laps are excluded under representative_race_pace; its definition says they are kept.",
                remedy="Say yellow-flagged laps are kept under representative_race_pace (only green_flag_pace excludes them).",
                evidence={"canonical": definitions.get("representative_race_pace")},
            ))
    return issues


# --------------------------------------------- 3. pit-lane time vs stationary time

_STATIONARY = re.compile(r"\b(stationary|box time|time in the box|in the box|stood still)\b", re.IGNORECASE)


def check_stationary_conflation(ci: CriticInput) -> list[Issue]:
    """`pit_lane_time_s` is pit-LANE time (entry line to exit line); stationary
    time is in no feed. If a pit_lane_time_s value is bound and the prose says
    stationary / box time (not negated - "not stationary time" is exactly the
    right sentence), the answer presents one quantity as the other."""
    if not any("pit_lane_time_s" in str(v.get("path", "")) for v in ci.values):
        return []
    issues: list[Issue] = []
    for m in _STATIONARY.finditer(ci.text):
        if _negated(ci.text, m.start()):
            continue
        sentence = next((s for s in _sentences(ci.text) if m.group(0).lower() in s.lower()), ci.text)
        issues.append(Issue(
            check="stationary_conflation", layer=1, category="conflation", severity="high",
            claim_excerpt=sentence,
            message=f"The prose says '{m.group(0)}' while the only bound duration is pit_lane_time_s, the time from pit entry to pit exit. Stationary time is not in any feed.",
            remedy="Call the figure pit-lane time (entry to exit, including queueing and lane travel); do not compare it to a stationary time.",
            evidence={"bound_paths": [v["path"] for v in ci.values if "pit_lane_time_s" in str(v.get("path", ""))]},
        ))
        break
    return issues


# ------------------------------------------------------- 4. qualifying claims

_QUALIFYING = re.compile(r"\bqualif(?:y|ies|ied|ying|ication|ications)\b", re.IGNORECASE)


def check_qualifying_conflation(ci: CriticInput) -> list[Issue]:
    """No qualifying session is persisted, and grid_position is the RACE grid
    (which reflects penalties and can differ from the qualifying result). Prose
    asserting a qualifying result (not negated) has nothing that can support it."""
    if ci.status == "declined":
        return []
    for m in _QUALIFYING.finditer(ci.text):
        if _negated(ci.text, m.start()):
            continue
        sentence = next((s for s in _sentences(ci.text) if m.group(0).lower() in s.lower()), ci.text)
        return [Issue(
            check="qualifying_conflation", layer=1, category="misleading_phrasing", severity="low",
            claim_excerpt=sentence,
            message=f"The answer says '{m.group(0)}'. Qualifying is not persisted; grid_position is the race grid, which can differ from the qualifying result.",
            remedy="Say 'started from grid position N' (the race grid) and leave qualifying out.",
            evidence={"note": "no qualifying session is persisted"},
        )]
    return []


# ------------------------------------------------- 5. required caveats (code-owned)

_UNION_WORDS = re.compile(
    r"union|field[- ]wide|across the (?:whole |entire )?field|whole field|some driver|any driver|every driver|all drivers|per[- ]driver|not (?:necessarily )?(?:every|all)",
    re.IGNORECASE,
)
_LAP_LEVEL_WORDS = re.compile(r"lap[- ]level|in-lap|instant|own (?:in-)?lap|driver's own|at the lap level", re.IGNORECASE)


_SC_CONDITIONS = {"safety_car", "virtual_safety_car"}


def check_missing_union_caveat(ci: CriticInput) -> list[Issue]:
    """`track_conditions` is a UNION across the whole field: a Safety Car window
    means the condition was present on SOME driver's lap in that range, not on
    every driver's. An answer that asserts a Safety Car / VSC WINDOW - binds both
    the start_lap and the end_lap of one safety_car or virtual_safety_car entry -
    must say so (the README says the deterministic layer hands this caveat; the
    agent must not forget it). A single bound lap, or a red-flag or yellow-flag
    entry, is not a window claim about which the caveat governs, so it is not
    required there (that scoping is what keeps this check at zero false
    positives on good answers)."""
    if _UNION_WORDS.search(ci.text):
        return []
    entries: dict[tuple[str, str, str], set[str]] = {}
    for v in ci.values:
        m = re.match(r"^data\.(track_conditions|severe_track_conditions)\[(\d+)\]\.(start_lap|end_lap)$", str(v.get("path", "")))
        if m and v.get("tool") in ("get_session_summary", "get_notable_candidates"):
            entries.setdefault((v["tool"], m.group(1), m.group(2)), set()).add(m.group(3))
    issues: list[Issue] = []
    for (tool, key, index), leaves in entries.items():
        if leaves != {"start_lap", "end_lap"}:
            continue
        payload = _call(tool, _session_args(ci))
        entry = None
        if payload and payload["status"] == "ok":
            ok, entry = _navigate(payload, f"data.{key}[{index}]")
            entry = entry if ok else None
        if entry and entry.get("condition") in _SC_CONDITIONS:
            issues.append(Issue(
                check="missing_union_caveat", layer=1, category="missing_caveat", severity="medium",
                claim_excerpt=ci.text,
                message=f"The answer states a {entry['condition']} window (laps {entry['start_lap']}-{entry['end_lap']}) from track_conditions without saying it is a union across the field (present on some driver's lap in that range, not on every driver's).",
                remedy="Add the field-wide-union caveat.",
                evidence={"entry": entry, "tool": tool},
            ))
            break
    return issues


def check_missing_lap_level_caveat(ci: CriticInput) -> list[Issue]:
    """A pit-stop condition (Safety Car, VSC, red flag, green) is lap-level: it
    was present at some point on the driver's own in-lap, not necessarily at the
    instant of pit entry. An answer that binds one must say so."""
    bound = [v for v in ci.values if v.get("tool") == "get_pit_stop_conditions" or re.search(r"conditions_on_(in|out)_lap|neutralisation_on_in_lap", str(v.get("path", "")))]
    if not bound or _LAP_LEVEL_WORDS.search(ci.text):
        return []
    return [Issue(
        check="missing_lap_level_caveat", layer=1, category="missing_caveat", severity="medium",
        claim_excerpt=ci.text,
        message="The answer binds a pit-stop track condition but does not say it is lap-level (present on the driver's in-lap, not necessarily at the instant of pit entry).",
        remedy="Add the lap-level caveat.",
        evidence={"bound_paths": [v["path"] for v in bound]},
    )]


LAYER1_CHECKS: dict[str, Callable[[CriticInput], list[Issue]]] = {
    "primary_statistic_reversal": check_primary_statistic_reversal,
    "methodology_misdescription": check_methodology_misdescription,
    "stationary_conflation": check_stationary_conflation,
    "qualifying_conflation": check_qualifying_conflation,
    "missing_union_caveat": check_missing_union_caveat,
    "missing_lap_level_caveat": check_missing_lap_level_caveat,
}


def run_layer1(ci: CriticInput) -> list[Issue]:
    """Every deterministic check, in a fixed order. A declined answer is a fixed
    sentence with nothing to review."""
    if ci.status == "declined":
        return []
    issues: list[Issue] = []
    for check in LAYER1_CHECKS.values():
        issues.extend(check(ci))
    return issues
