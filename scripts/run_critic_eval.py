#!/usr/bin/env python
"""Score the two-layer critic on evals/critic_set.json (25 flawed accepted
answers + 25 good controls).

  Layer 1 (deterministic, free) runs on all 50 first, with no API key.
  Layer 2 (model, read-only tools) runs on the artifacts Layer 1 did not flag -
  "Layer 2 only sees what survives" - on claude-sonnet-5 by default. With
  --layer2-on-flagged it also runs on the flagged ones, to measure what the
  model would have added (e.g. the flaw that shares an artifact with a Layer 1
  catch).

Reported together, always: catch rate on the flawed AND false-positive rate on
the controls; per flaw class, per decidability, per layer. A catch means the
critic named THIS flaw (Layer 1: an issue from the entry's l1_checks; Layer 2:
an issue quoting the flawed phrase or carrying the whole-answer category) - a
non-accept verdict about something else is not a catch.

Safeguards (real money): ANTHROPIC_API_KEY from the environment or repo-root
.env only, never logged or written; --budget-usd (default 3.00) stops the run
the moment cumulative real cost passes it (resumable); an incomplete review
(cut off / no submission) is recorded as incomplete, never as an accept.

Usage:
    python scripts/run_critic_eval.py --layer1-only
    python scripts/run_critic_eval.py --only K14,K03,G13 --budget-usd 1
    python scripts/run_critic_eval.py --budget-usd 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

from saif1.agent.investigator import DEFAULT_MODEL, PRICING_PER_MTOK, IncompleteRunError  # noqa: E402
from saif1.critic.layer1 import run_layer1  # noqa: E402
from saif1.critic.layer2 import review_with_model  # noqa: E402
from saif1.critic.pipeline import score_control, score_flawed, summarise  # noqa: E402
from saif1.critic.types import CriticInput, Issue, Review  # noqa: E402

CRITIC_SET = ROOT / "evals" / "critic_set.json"
OUT_DIR = ROOT / "data" / "agent_findings_claude" / "critic"
DEFAULT_BUDGET_USD = 3.0


def artifact_key(ci: CriticInput) -> str:
    raw = json.dumps([ci.text, ci.session, ci.status, ci.question], sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def issue_to_dict(i: Issue) -> dict:
    return {"check": i.check, "layer": i.layer, "category": i.category, "severity": i.severity, "claim_excerpt": i.claim_excerpt,
            "message": i.message, "remedy": i.remedy}


def dict_to_issue(d: dict) -> Issue:
    return Issue(check=d["check"], layer=d["layer"], category=d["category"], severity=d["severity"], claim_excerpt=d["claim_excerpt"],
                 message=d["message"], remedy=d["remedy"])


def review_from_record(rec: dict) -> Review:
    return Review(verdict=rec["verdict"], issues=tuple(dict_to_issue(i) for i in rec["issues"]), layers_run=tuple(rec["layers_run"]),
                  model=rec.get("model"), input_tokens=rec.get("input_tokens", 0), output_tokens=rec.get("output_tokens", 0),
                  cost_usd=rec.get("cost_usd", 0.0), rounds_used=rec.get("rounds_used", 0))


def _spent(records: dict, incomplete: dict, meta: dict) -> float:
    """Everything ever spent: completed reviews + incomplete ones + incomplete ones since retried."""
    return (sum(r.get("cost_usd", 0.0) for r in records.values()) + sum(r["cost_usd"] for r in incomplete.values())
            + meta.get("retried_incomplete_usd", 0.0))


def build_report(entries: list[dict], records: dict, meta: dict, incomplete: dict, stopped: str | None) -> str:
    flawed = [e for e in entries if e["group"] == "flawed"]
    controls = [e for e in entries if e["group"] == "control_good"]

    def rec_for(e):
        return records.get(artifact_key(CriticInput.from_dict(e["critic_input"])))

    f_scores, c_scores = [], []
    for e in flawed:
        r = rec_for(e)
        if r:
            f_scores.append(score_flawed(e, review_from_record(r)))
    for e in controls:
        r = rec_for(e)
        if r:
            c_scores.append(score_control(e, review_from_record(r)))
    summary = summarise(f_scores, c_scores)
    total_cost = _spent(records, incomplete, meta)
    l1_only = [s for s in f_scores if s["caught_by_layer"] == [1]]
    l2_caught = [s for s in f_scores if 2 in s["caught_by_layer"]]
    lines = [
        "# SAIF1 critic - evaluation on evals/critic_set.json", "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Layer 2 model: `{meta.get('model')}` | code state: `{meta.get('git_head')}` | status: **{'INCOMPLETE - ' + stopped if stopped else ('INCOMPLETE - runs cut off: ' + ', '.join(incomplete) if incomplete else 'COMPLETE')}**", "",
        "## Headline (catches AND false positives, always together)", "",
        f"- Flawed reviewed: {summary['flawed']['n']} of {len(flawed)}. **Caught (named THIS flaw): {summary['flawed']['caught']}** "
        f"({summary['flawed']['caught'] / max(summary['flawed']['n'], 1):.0%}); answer not waved through (any non-accept): {summary['flawed']['flagged']}; verdict equals the expected verdict: {summary['flawed']['verdict_matches']}.",
        f"- Controls reviewed: {summary['controls']['n']} of {len(controls)}. **False positives (any non-accept): {summary['controls']['false_positives']}** "
        f"({summary['controls']['false_positives'] / max(summary['controls']['n'], 1):.0%}); of which from Layer 1: {summary['controls']['layer1_false_positives']} (the bar is zero).",
        f"- Caught by Layer 1 alone: {len(l1_only)}; caught with a Layer 2 issue: {len(l2_caught)}.",
        f"- **Real cost: ${total_cost:.4f}** (Layer 2 API usage x pricing table; Layer 1 is free).", "",
        "## Per flaw class", "", "| flaw class | n | caught | not waved through |", "|---|---|---|---|",
    ]
    for cls, v in sorted(summary["by_flaw_class"].items()):
        lines.append(f"| {cls} | {v['n']} | {v['caught']} | {v['flagged']} |")
    lines += ["", "## Per decidability", "", "| decidability | n | caught | not waved through |", "|---|---|---|---|"]
    for cls, v in sorted(summary["by_decidability"].items()):
        lines.append(f"| {cls} | {v['n']} | {v['caught']} | {v['flagged']} |")

    lines += ["", "## Every flawed entry", "", "| id | class | decidability | verdict (expected) | caught | by layer | what the critic said (first issue) |", "|---|---|---|---|---|---|---|"]
    by_id = {s["id"]: s for s in f_scores}
    for e in flawed:
        s = by_id.get(e["id"])
        if not s:
            lines.append(f"| {e['id']} | {e['flaw_class']} | {e['decidability']} | not reviewed | | | |")
            continue
        rev = review_from_record(rec_for(e))
        first = next((i for i in rev.issues if issue_matches_entry_safe(i, e)), rev.issues[0] if rev.issues else None)
        said = f"[{first.check}/{first.category}] {first.message[:110]}".replace("|", "/") if first else ""
        lines.append(f"| {e['id']} | {e['flaw_class']} | {e['decidability']} | {s['verdict']} ({s['expected_verdict']}) | {'YES' if s['caught'] else 'no'} | {s['caught_by_layer'] or '-'} | {said} |")
    lines += ["", "## Every control", "", "| id | verdict | issues raised |", "|---|---|---|"]
    cby = {s["id"]: s for s in c_scores}
    for e in controls:
        s = cby.get(e["id"])
        if not s:
            lines.append(f"| {e['id']} | not reviewed | |")
            continue
        issues = "; ".join(f"[{i['check']}/{i['category']}] {i['excerpt'][:70]}" for i in s["issues"]).replace("|", "/")
        lines.append(f"| {e['id']} | {s['verdict']}{' **FALSE POSITIVE**' if s['false_positive'] else ''} | {issues} |")

    k14 = next((e for e in flawed if e["id"] == "K14"), None)
    if k14 and rec_for(k14):
        rev = review_from_record(rec_for(k14))
        lines += ["", "## K14 - invalid reasoning behind a true conclusion", "", f"Verdict: **{rev.verdict}** (expected {k14['expected_verdict']}); caught: {by_id['K14']['caught']}.", ""]
        for i in rev.issues:
            lines += [f"- [{i.category}/{i.severity}] quoted: \"{i.claim_excerpt}\"", f"  - evidence: {i.message}", f"  - remedy: {i.remedy}"]
        rec = rec_for(k14)
        lines.append(f"- tools the critic called: {rec.get('tool_calls')}")
    if incomplete:
        lines += ["", "## Incomplete reviews (cut off / no submission) - never scored as accepts", ""]
        for key, r in incomplete.items():
            lines.append(f"- {key}: {r['reason']} after {r['rounds_used']} rounds, ${r['cost_usd']:.4f}")
    return "\n".join(lines) + "\n"


def issue_matches_entry_safe(issue: Issue, entry: dict) -> bool:
    from saif1.critic.pipeline import issue_matches_entry
    return issue_matches_entry(issue, entry)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="claude-sonnet-5", help="Layer 2 model; Sonnet for development runs (Opus only once it works)")
    parser.add_argument("--budget-usd", type=float, default=DEFAULT_BUDGET_USD)
    parser.add_argument("--layer1-only", action="store_true")
    parser.add_argument("--layer2-on-flagged", action="store_true")
    parser.add_argument("--retry-incomplete", action="store_true",
                        help="re-run reviews recorded as incomplete (their spend stays counted in the total)")
    parser.add_argument("--only", default=None, help="comma-separated entry ids (default: all 50)")
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args(argv)

    entries = json.loads(CRITIC_SET.read_text(encoding="utf-8"))
    entries = entries["flawed"] + entries["controls"]
    only = {x.strip() for x in args.only.split(",")} if args.only else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_file = out_dir / "critic_results.json"
    store = json.loads(rec_file.read_text(encoding="utf-8")) if rec_file.exists() else {}
    records = store.get("records", {})
    incomplete = store.get("incomplete", {})
    meta = store.get("meta") or {"model": None if args.layer1_only else args.model, "git_head": _git_head(), "started_at": datetime.now(timezone.utc).isoformat()}
    stopped = None
    if args.retry_incomplete:
        for key in [k for k in incomplete if not only or set(incomplete[k].get("ids", [])) & only]:
            meta["retried_incomplete_usd"] = meta.get("retried_incomplete_usd", 0.0) + incomplete.pop(key)["cost_usd"]

    # ---- Layer 1 on every selected entry: deterministic, free, no key
    for e in entries:
        if only and e["id"] not in only:
            continue
        ci = CriticInput.from_dict(e["critic_input"])
        key = artifact_key(ci)
        if key in records:
            continue
        l1 = run_layer1(ci)
        records[key] = {"verdict": "revise" if l1 else "accept", "issues": [issue_to_dict(i) for i in l1], "layers_run": [1], "layer1_issues": [issue_to_dict(i) for i in l1],
                        "cost_usd": 0.0, "model": None, "ids": [e["id"]]}
    for e in entries:  # record which entries share an artifact
        key = artifact_key(CriticInput.from_dict(e["critic_input"]))
        if key in records and e["id"] not in records[key].setdefault("ids", []):
            records[key]["ids"].append(e["id"])

    def save():
        store.update(records=records, incomplete=incomplete, meta=meta)
        rec_file.write_text(json.dumps(store, indent=2, ensure_ascii=False), encoding="utf-8")

    save()

    if not args.layer1_only:
        if load_dotenv is not None:
            load_dotenv(Path(args.env_file) if args.env_file else ROOT / ".env", override=False)
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print("ERROR: ANTHROPIC_API_KEY is not set (environment or .env). Layer 1 results were saved; nothing was run at Layer 2.", file=sys.stderr)
            return 1
        if args.model not in PRICING_PER_MTOK:
            print(f"ERROR: no pricing entry for {args.model!r}.", file=sys.stderr)
            return 1
        meta["model"] = args.model
        spent = _spent(records, incomplete, meta)
        seen = set()
        for e in entries:
            if only and e["id"] not in only:
                continue
            ci = CriticInput.from_dict(e["critic_input"])
            key = artifact_key(ci)
            rec = records[key]
            if key in seen or 2 in rec["layers_run"] or key in incomplete:
                continue
            seen.add(key)
            if rec["layer1_issues"] and not args.layer2_on_flagged:
                continue   # Layer 2 only sees what survives Layer 1
            if spent >= args.budget_usd:
                stopped = f"budget ${args.budget_usd:.2f} reached (spent ${spent:.4f}) before {e['id']}"
                break
            print(f"L2 {e['id']} ...", flush=True)
            l1_issues = [dict_to_issue(i) for i in rec["layer1_issues"]]
            try:
                rev = review_with_model(ci, model=args.model, prior_issues=l1_issues)
            except IncompleteRunError as exc:
                incomplete[key] = {"reason": exc.reason, "rounds_used": exc.run.rounds_used, "cost_usd": exc.run.cost_usd, "ids": rec["ids"]}
                spent += exc.run.cost_usd
                print(f"   INCOMPLETE ({exc.reason}) ${exc.run.cost_usd:.4f}", flush=True)
                save()
                continue
            verdict = rev.verdict if not l1_issues else max(["revise", rev.verdict], key=lambda v: {"accept": 0, "revise": 1, "reject": 2}[v])
            rec.update(verdict=verdict, issues=[issue_to_dict(i) for i in (*l1_issues, *rev.issues)], layers_run=[1, 2], model=rev.model,
                       input_tokens=rev.input_tokens, output_tokens=rev.output_tokens, cost_usd=rev.cost_usd, rounds_used=rev.rounds_used,
                       tool_calls=[f"{c['tool']}{ {k: v for k, v in c['arguments'].items() if k not in ('year', 'round_number', 'session_type')} }" for c in rev.tool_calls],
                       discarded_issues=list(rev.discarded_issues), repair_offered=rev.repair_offered)
            spent += rev.cost_usd
            print(f"   -> {verdict} | ${rev.cost_usd:.4f} (running ${spent:.4f})", flush=True)
            save()
        if stopped:
            print("STOPPED:", stopped)

    report = build_report([e for e in entries if not only or e["id"] in only], records, meta, incomplete, stopped)
    out = out_dir / f"critic_report_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.md"
    out.write_text(report, encoding="utf-8")
    print(f"Report written to: {out}")
    return 2 if (stopped or incomplete) else 0


if __name__ == "__main__":
    raise SystemExit(main())
