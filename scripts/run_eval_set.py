#!/usr/bin/env python
"""Score question mode against evals/eval_set.json on the REAL Anthropic API
(claude-opus-5 by default). It can also compare against an earlier
Gemini-run results file passed with --gemini-results (read only; no Gemini code is in this repository).

Everything here is real: token counts come from the API's own `usage` on every
response and cost is those counts times the pricing table
(investigator.PRICING_PER_MTOK) - never a tokenizer estimate.

Safeguards, because this spends real money:
  - ANTHROPIC_API_KEY is read from the environment only (a `.env` file at the
    repo root is loaded for convenience if python-dotenv is installed; a real
    environment variable always wins). It is never a CLI argument and is never
    logged, echoed or written to any output. Its presence is checked before a
    single call is made.
  - --budget-usd (default 14.00, twice the ~$7 estimate for 32 questions): after
    every question the cumulative real cost is checked, and the run STOPS
    (incomplete, resumable) the moment it passes the budget. Rounds per question
    are already bounded (question_mode.MAX_QUESTION_ROUNDS).
  - Resumable: each finished question is written to results.json immediately
    and skipped next time.

The model and the code state (git commit) are recorded in results.json under
"_meta" and at the top of the report.

Usage:
    python scripts/run_eval_set.py
    python scripts/run_eval_set.py --budget-usd 14 --gemini-results <path to the Gemini results.json>
"""

from __future__ import annotations

import argparse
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
from saif1.agent.question_mode import MAX_ANSWER_TOKENS, QuestionRun, answer_question  # noqa: E402
from saif1.evaluation import load_eval_set, score_answer  # noqa: E402

EVAL_SET = ROOT / "evals" / "eval_set.json"
OUT_DIR = ROOT / "data" / "agent_findings_claude" / "eval"
DEFAULT_GEMINI_RESULTS = ROOT / "data" / "agent_findings_harness" / "eval_baseline" / "results.json"
DEFAULT_BUDGET_USD = 14.0


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10
        ).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def load_env(env_file: str | None) -> None:
    """Load a .env WITHOUT overriding a real environment variable. Only sets
    variables; never reads them back out, prints or logs them."""
    if load_dotenv is not None:
        load_dotenv(Path(env_file) if env_file else ROOT / ".env", override=False)


def record_of(run: QuestionRun, entry: dict) -> dict:
    score = score_answer(run.answer, entry)
    return {
        "id": entry["id"], "category": entry["category"], "session": entry["session"],
        "question": run.question, "answer": run.answer,
        "verdict": score.verdict, "reason": score.reason, "human_grade": score.human_grade,
        "model": run.model, "model_called": run.model_called,
        "rounds_used": run.rounds_used, "final_stop_reason": run.final_stop_reason,
        "input_tokens": run.input_tokens, "output_tokens": run.output_tokens,
        "cost_usd": run.cost_usd,  # real: API usage x pricing table
        "repair_offered": run.repair_offered,
        "first_pass_problems": run.first_pass_problems, "final_problems": run.final_problems,
        "first_pass_raw_submit_answer_input": run.first_pass_raw_submit_answer_input,
        "raw_submit_answer_input": run.raw_submit_answer_input,
        "tool_calls": [{"tool": e.tool_name, "arguments": e.arguments} for e in run.call_log],
        "tool_result_bytes": [{"round": r, "tool": t, "bytes": n} for r, t, n in run.tool_result_bytes],
        "scope_refusals": run.scope_refusals,
    }


def incomplete_record(exc: IncompleteRunError, entry: dict) -> dict:
    """An INCOMPLETE run (cut off / stopped / out of rounds without submitting):
    never scored, never counted as a fail, but its spend is real and recorded."""
    run = exc.run
    return {
        "id": entry["id"], "category": entry["category"], "question": entry["question"], "reason": exc.reason,
        "input_tokens": run.input_tokens, "output_tokens": run.output_tokens, "cost_usd": run.cost_usd,
        "rounds_used": run.rounds_used, "final_stop_reason": run.final_stop_reason,
        "tokens_per_round": [{"round": i, "in": a, "out": b} for i, (a, b) in enumerate(run.tokens_per_round, start=1)],
        "tool_calls": [{"tool": e.tool_name, "arguments": e.arguments} for e in run.call_log],
    }


def _tally(rows: list[dict]) -> dict:
    return {v: sum(1 for r in rows if r["verdict"] == v) for v in ("pass", "fail", "needs_human")}


def build_report(results: dict, questions: list[dict], meta: dict, gemini: dict | None, stopped: str | None) -> str:
    rows = {k: v for k, v in results.items() if not k.startswith("_")}
    incomplete = results.get("_incomplete", {})
    total_in = sum(r["input_tokens"] for r in rows.values()) + sum(r["input_tokens"] for r in incomplete.values())
    total_out = sum(r["output_tokens"] for r in rows.values()) + sum(r["output_tokens"] for r in incomplete.values())
    total_cost = sum(r["cost_usd"] for r in rows.values()) + sum(r["cost_usd"] for r in incomplete.values())
    called = [r for r in rows.values() if r["model_called"]]
    lines = [
        "# SAIF1 question mode - Claude eval baseline",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Model: `{meta['model']}` | code state: `{meta['git_head']}` | eval set: {len(questions)} questions",
        f"Status: **{'COMPLETE' if not stopped and not incomplete and len(rows) == len(questions) else 'INCOMPLETE - ' + (stopped or ('runs cut off: ' + ', '.join(incomplete)) if incomplete else stopped or 'not all questions run')}**",
        "",
        "## Scores",
        "",
        "| category | n | pass | fail | needs_human |" + (" Gemini v2 (pass/fail/needs_human) |" if gemini else ""),
        "|---|---|---|---|---|" + ("---|" if gemini else ""),
    ]
    for category in ("answerable", "false_premise", "unanswerable", None):
        subset = [rows[q["id"]] for q in questions if q["id"] in rows and (category is None or q["category"] == category)]
        t = _tally(subset)
        line = f"| {category or '**all**'} | {len(subset)} | {t['pass']} | {t['fail']} | {t['needs_human']} |"
        if gemini:
            g = [gemini[q["id"]] for q in questions if q["id"] in gemini and (category is None or q["category"] == category)]
            gt = _tally(g)
            line += f" {gt['pass']}/{gt['fail']}/{gt['needs_human']} |"
        lines.append(line)
    lines += [
        "",
        "## Real cost (API usage x pricing table)",
        "",
        f"- Questions scored: {len(rows)} of {len(questions)}; {len(called)} reached the model, {len(rows) - len(called)} declined by code with no call; {len(incomplete)} INCOMPLETE (cut off, not scored, spend included below).",
        f"- Tokens (API-reported): {total_in} in / {total_out} out.",
        f"- **Total: ${total_cost:.4f}**; per question ${total_cost / max(len(rows), 1):.4f}; per question that reached the model ${total_cost / max(len(called), 1):.4f}.",
        f"- Repair turn offered on {sum(1 for r in rows.values() if r['repair_offered'])} of {len(rows)} questions"
        + (f" (Gemini v2: {sum(1 for r in gemini.values() if r['repair_offered'])} of {len(gemini)})." if gemini else "."),
        "",
        "| id | category | verdict | rounds | tokens in/out | cost $ | repair |",
        "|---|---|---|---|---|---|---|",
    ]
    for q in questions:
        r = rows.get(q["id"])
        if r:
            lines.append(f"| {q['id']} | {q['category']} | {r['verdict']} | {r['rounds_used']} | {r['input_tokens']}/{r['output_tokens']} | {r['cost_usd']:.4f} | {'yes' if r['repair_offered'] else 'no'} |")

    if gemini:
        lines += ["", "## The Gemini v2 failures, one by one", "",
                  "Auto column: `model-fixed` = Claude passes (or needs only human grading); `still failing` = Claude fails too. "
                  "Deciding `design-limited` among the still-failing is a judgement made in the written report, not here.", "",
                  "| id | Gemini v2 | Gemini reason | Claude | Claude reason | auto |", "|---|---|---|---|---|---|"]
        for q in questions:
            g, c = gemini.get(q["id"]), rows.get(q["id"])
            if g and g["verdict"] == "fail":
                cv = c["verdict"] if c else "not run"
                auto = "n/a" if not c else ("model-fixed" if cv in ("pass", "needs_human") else "still failing")
                lines.append(f"| {q['id']} | fail | {g['reason'][:70]} | {cv} | {(c or {}).get('reason', '')[:70]} | {auto} |")
        fixed = sum(1 for q in questions if gemini.get(q["id"], {}).get("verdict") == "fail" and rows.get(q["id"], {}).get("verdict") in ("pass", "needs_human"))
        lines.append(f"\nOf {sum(1 for g in gemini.values() if g['verdict'] == 'fail')} Gemini v2 failures, Claude passes or needs only human grading on {fixed}.")

    if incomplete:
        lines += ["", f"## INCOMPLETE runs ({len(incomplete)}) - never scored, never counted as failures", ""]
        for r in incomplete.values():
            lines.append(f"- {r['id']} ({r['category']}): **{r['reason']}** after {r['rounds_used']} rounds, {r['input_tokens']} in / {r['output_tokens']} out, ${r['cost_usd']:.4f}; last-round tokens {r['tokens_per_round'][-1] if r['tokens_per_round'] else 'n/a'}")

    def block(r: dict) -> list[str]:
        s = r["session"]
        return [
            f"### {r['id']} ({r['category']}, {s['year']} round {s['round_number']} {s['session_type']})", "",
            f"**Question:** {r['question']}", "", f"**Scorer:** {r['verdict']} - {r['reason']}", "",
            "```json", json.dumps(r["answer"], indent=2, ensure_ascii=False), "```",
            f"Tool calls: {[c['tool'] + str({k: v for k, v in c['arguments'].items() if k not in ('year', 'round_number', 'session_type')}) for c in r['tool_calls']] or 'none'}",
            f"Repair offered: {r['repair_offered']}; first-pass problems: {r['first_pass_problems'] or 'none'}; **final rejection reason(s):** {r['final_problems'] or 'none'}", "",
        ]

    fails = [rows[q["id"]] for q in questions if q["id"] in rows and rows[q["id"]]["verdict"] == "fail"]
    lines += ["", f"## Failures ({len(fails)}), verbatim", ""]
    for r in fails:
        lines += block(r) + ["**Final raw submit_answer input:**", "```json", json.dumps(r["raw_submit_answer_input"], indent=2, ensure_ascii=False), "```", ""]
    humans = [rows[q["id"]] for q in questions if q["id"] in rows and rows[q["id"]]["verdict"] == "needs_human"]
    lines += ["", f"## needs_human ({len(humans)}) - for hand grading", ""]
    for r in humans:
        lines += block(r) + [f"**Human-grade criteria:** {r['human_grade']}", ""]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--budget-usd", type=float, default=DEFAULT_BUDGET_USD,
                        help="stop the moment cumulative REAL cost passes this (default 14.00 = 2x the ~$7 estimate)")
    parser.add_argument("--gemini-results", default=str(DEFAULT_GEMINI_RESULTS))
    parser.add_argument("--env-file", default=None, help=".env to load (default: <repo>/.env)")
    parser.add_argument("--only", default=None, help="comma-separated question ids to run (default: all)")
    parser.add_argument("--max-answer-tokens", type=int, default=MAX_ANSWER_TOKENS, help="output limit per model response")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args(argv)

    load_env(args.env_file)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY is not set (environment or .env). This script reads it from the "
              "environment only and will not proceed without it. Nothing was run.", file=sys.stderr)
        return 1
    if args.model not in PRICING_PER_MTOK:
        print(f"ERROR: no pricing entry for {args.model!r}; real cost cannot be computed. Nothing was run.", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_file = out_dir / "results.json"
    results = json.loads(results_file.read_text(encoding="utf-8")) if results_file.exists() else {}
    meta = results.get("_meta") or {"model": args.model, "git_head": _git_head(), "started_at": datetime.now(timezone.utc).isoformat()}
    if meta["model"] != args.model:
        print(f"ERROR: results.json was started with model {meta['model']!r}; refusing to mix models.", file=sys.stderr)
        return 1
    results["_meta"] = meta

    gpath = Path(args.gemini_results)
    gemini = {k: v for k, v in json.loads(gpath.read_text(encoding="utf-8")).items() if not k.startswith("_")} if gpath.exists() else None

    questions = load_eval_set(EVAL_SET)
    spent = sum(r["cost_usd"] for k, r in results.items() if not k.startswith("_")) + sum(r["cost_usd"] for r in results.get("_incomplete", {}).values())
    stopped = None
    only = {x.strip() for x in args.only.split(",")} if args.only else None
    for entry in questions:
        if only is not None and entry["id"] not in only:
            continue
        if entry["id"] in results:
            print(f"skip {entry['id']} (done)")
            continue
        if spent > args.budget_usd:
            stopped = f"budget ${args.budget_usd:.2f} exceeded (spent ${spent:.4f}) before {entry['id']}"
            break
        s = entry["session"]
        print(f"{entry['id']} {entry['category']}: {entry['question'][:70]}", flush=True)
        try:
            run = answer_question(s["year"], s["round_number"], s["session_type"], entry["question"], model=args.model, max_tokens=args.max_answer_tokens)
        except IncompleteRunError as exc:
            results.setdefault("_incomplete", {})[entry["id"]] = incomplete_record(exc, entry)
            results_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
            spent += exc.run.cost_usd
            print(f"  -> INCOMPLETE ({exc.reason}) | ${exc.run.cost_usd:.4f} (running total ${spent:.4f})", flush=True)
            continue
        results.get("_incomplete", {}).pop(entry["id"], None)
        record = record_of(run, entry)
        results[entry["id"]] = record
        results_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        spent += record["cost_usd"]
        print(f"  -> {record['verdict']} | ${record['cost_usd']:.4f} (running total ${spent:.4f})", flush=True)
    if stopped:
        print(f"STOPPED: {stopped}")

    report = build_report(results, questions, meta, gemini, stopped)
    out = out_dir / f"eval_report_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.md"
    out.write_text(report, encoding="utf-8")
    print(f"Report written to: {out}")
    return 2 if (stopped or results.get("_incomplete")) else 0


if __name__ == "__main__":
    raise SystemExit(main())
