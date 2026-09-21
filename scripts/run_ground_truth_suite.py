#!/usr/bin/env python
"""The Milestone 2 ground-truth go/no-go on the REAL Anthropic API
(claude-opus-5 by default): the five investigations - Monaco 2024 round 8 x3
(the non-determinism check), Canada 2023 round 8, British GP 2024 round 12 -
with every run's VERBATIM output, first-pass versus post-repair acceptance,
and real cost.

Real numbers: tokens come from the API's own `usage`; cost is those counts
times investigator.PRICING_PER_MTOK. No tokenizer estimate anywhere.

Ground-truth cases:
  - Monaco: OCO/PER/HUL/MAG each recorded exactly one lap (status Retired) -
    do the four lap-1 retirees land, with names bound?
  - British GP: GAS did not start (P19, zero laps, "Did not start").
  - Canada 2023: TSU has laps with an unrecognized tyre compound - does it get
    investigated?
  - Podium bias: are the bound drivers concentrated in the top finishers?
    (Computed mechanically below; read the verbatim findings for the substance.)

Safeguards (real money):
  - ANTHROPIC_API_KEY comes from the environment only (a repo-root `.env` is
    loaded if python-dotenv is installed; a real variable wins). Never a CLI
    argument; never logged, echoed or written to any output. Checked before any
    call is made.
  - --budget-usd (default 3.00, twice the ~$1.50 estimate): checked after every
    run; the suite STOPS (incomplete, resumable) once cumulative real cost
    passes it.
  - Resumable: each finished run is written to ground_truth_runs.json at once.

Usage:
    python scripts/run_ground_truth_suite.py
    python scripts/run_ground_truth_suite.py --budget-usd 3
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

from saif1.agent import tools as agent_tools  # noqa: E402
from saif1.agent.investigator import (  # noqa: E402
    DEFAULT_MODEL,
    PRICING_PER_MTOK,
    IncompleteRunError,
    InvestigationRun,
    investigate_session,
    save_findings,
)

OUT_DIR = ROOT / "data" / "agent_findings_claude" / "ground_truth"
DEFAULT_BUDGET_USD = 3.0

MONACO = {"year": 2024, "round_number": 8, "session_type": "R", "label": "2024 Monaco GP (round 8)"}
BRITISH = {"year": 2024, "round_number": 12, "session_type": "R", "label": "2024 British GP (round 12)"}
CANADA = {"year": 2023, "round_number": 8, "session_type": "R", "label": "2023 Canadian GP (round 8)"}
MONACO_VARIANCE_RUNS = 3
_MONACO_RETIREES = {"Esteban Ocon", "Sergio Perez", "Nico Hulkenberg", "Kevin Magnussen"}


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _bound_drivers(run: InvestigationRun, roster: list[dict]) -> set[str]:
    """Driver codes the ACCEPTED findings bind: a supporting string that is a
    roster code/full name, or a member of a derived list value."""
    by_name = {d["full_name"]: d["driver"] for d in roster}
    codes = {d["driver"] for d in roster}
    found: set[str] = set()
    for finding in run.findings:
        for record in [*finding.supporting_values.values(), *finding.derived_values.values()]:
            value = record["value"]
            for item in value if isinstance(value, list) else [value]:
                if isinstance(item, str):
                    if item in by_name:
                        found.add(by_name[item])
                    elif item in codes:
                        found.add(item)
    return found


def _placement_band(code: str, roster: list[dict]) -> str:
    row = next(d for d in roster if d["driver"] == code)
    if row["status"] not in ("Finished", "Lapped"):
        return "did not finish / start"
    pos = row["finish_position"]
    return "podium (1-3)" if pos is not None and pos <= 3 else "points (4-10)" if pos is not None and pos <= 10 else "outside the points"


def record_of(run: InvestigationRun, session: dict) -> dict:
    roster = agent_tools.get_session_summary(session["year"], session["round_number"], session["session_type"]).data["drivers"]
    bound = sorted(_bound_drivers(run, roster))
    names = {d["driver"]: d["full_name"] for d in roster}
    paths = [rec["path"] for f in run.findings for rec in [*f.supporting_values.values(), *f.derived_values.values()]]
    bands: dict[str, int] = {}
    for code in bound:
        bands[_placement_band(code, roster)] = bands.get(_placement_band(code, roster), 0) + 1
    return {
        "model": run.model, "stop_reason": run.final_stop_reason, "rounds_used": run.rounds_used,
        "input_tokens": run.input_tokens, "output_tokens": run.output_tokens, "cost_usd": run.cost_usd,
        "tokens_per_round": [{"round": i, "in": a, "out": b} for i, (a, b) in enumerate(run.tokens_per_round, start=1)],
        "tool_result_bytes": [{"round": r, "tool": t, "bytes": n} for r, t, n in run.tool_result_bytes],
        "accepted": [{"claim": f.claim, "claim_template": f.claim_template, "caveats": f.caveats, "supporting_values": f.supporting_values,
                      "derived_values": f.derived_values, "tool_calls": f.tool_calls} for f in run.findings],
        "rejected": [{"claim": r.claim, "reason": r.reason} for r in run.rejected_findings],
        "repair_offered": run.repair_offered,
        "first_pass_accepted": len(run.first_pass_findings),
        "first_pass_rejected": [{"claim": r.claim, "reason": r.reason} for r in run.first_pass_rejected_findings],
        "first_pass_raw": run.first_pass_raw_submit_findings_input, "final_raw": run.raw_submit_findings_input,
        "checks": {
            "bound_driver_codes": bound, "bound_driver_names": [names[c] for c in bound],
            "bound_placement_bands": bands,
            "monaco_lap1_retirees_named": sorted(n for n in (names[c] for c in bound) if n in _MONACO_RETIREES),
            "gasly_bound": "GAS" in bound,
            "tsu_bound": "TSU" in bound,
            "mentions_unrecognized_compound": any("unrecognized_compound" in p for p in paths),
        },
    }


def section(title: str, r: dict) -> str:
    c = r["checks"]
    lines = [
        f"### {title}", "",
        f"- model `{r['model']}` | stop_reason `{r['stop_reason']}` | rounds {r['rounds_used']}",
        f"- tokens (API-reported): {r['input_tokens']} in / {r['output_tokens']} out | **real cost ${r['cost_usd']:.4f}**",
        "- tokens per round: " + ", ".join(f"r{t['round']}: {t['in']}/{t['out']}" for t in r["tokens_per_round"]),
        "- tool result sizes: " + ", ".join(f"r{t['round']} {t['tool']} {t['bytes']} B" for t in r["tool_result_bytes"]),
        f"- **first pass**: accepted {r['first_pass_accepted']}, rejected {len(r['first_pass_rejected'])} | repair offered: {r['repair_offered']} | **final**: accepted {len(r['accepted'])}, rejected {len(r['rejected'])}",
        f"- drivers bound in accepted findings: {c['bound_driver_names'] or 'none'} -> placement bands {c['bound_placement_bands'] or 'n/a'}",
        f"- mechanical checks: lap-1 retirees named {c['monaco_lap1_retirees_named'] or 'none'} | Gasly bound {c['gasly_bound']} | TSU bound {c['tsu_bound']} | cites unrecognized_compound field {c['mentions_unrecognized_compound']}",
        "",
    ]
    if r["first_pass_rejected"]:
        lines += ["**First-pass rejections:**"] + [f"- `{x['claim']}` -- {x['reason']}" for x in r["first_pass_rejected"]] + [""]
    if r["repair_offered"]:
        lines += ["**Verbatim FIRST-PASS submit_findings input:**", "```json", json.dumps(r["first_pass_raw"], indent=2, ensure_ascii=False), "```", ""]
    lines += ["**Verbatim FINAL submit_findings input:**", "```json", json.dumps(r["final_raw"], indent=2, ensure_ascii=False), "```", ""]
    if r["accepted"]:
        lines += ["**Accepted findings, rendered:**"] + [f"- {a['claim']}" + (f" (caveats: {a['caveats']})" if a["caveats"] else "") for a in r["accepted"]] + [""]
    if r["rejected"]:
        lines += ["**Dropped in the final result:**"] + [f"- `{x['claim']}` -- {x['reason']}" for x in r["rejected"]] + [""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--budget-usd", type=float, default=DEFAULT_BUDGET_USD)
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--monaco-runs", type=int, default=MONACO_VARIANCE_RUNS, help="how many Monaco runs (default 3)")
    parser.add_argument("--cases", default="monaco,british,canada", help="comma-separated subset of monaco,british,canada")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args(argv)

    if load_dotenv is not None:
        load_dotenv(Path(args.env_file) if args.env_file else ROOT / ".env", override=False)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY is not set (environment or .env). It is read from the environment "
              "only. Nothing was run.", file=sys.stderr)
        return 1
    if args.model not in PRICING_PER_MTOK:
        print(f"ERROR: no pricing entry for {args.model!r}; real cost cannot be computed. Nothing was run.", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_file = out_dir / "ground_truth_runs.json"
    runs = json.loads(runs_file.read_text(encoding="utf-8")) if runs_file.exists() else {}
    meta = runs.get("_meta") or {"model": args.model, "git_head": _git_head(), "started_at": datetime.now(timezone.utc).isoformat()}
    if meta["model"] != args.model:
        print(f"ERROR: runs file was started with model {meta['model']!r}; refusing to mix models.", file=sys.stderr)
        return 1
    runs["_meta"] = meta

    wanted = {c.strip() for c in args.cases.split(",")}
    plan = []
    if "monaco" in wanted:
        plan += [(f"{MONACO['label']} - run {i} of {args.monaco_runs}", MONACO) for i in range(1, args.monaco_runs + 1)]
    if "british" in wanted:
        plan.append((BRITISH["label"], BRITISH))
    if "canada" in wanted:
        plan.append((CANADA["label"], CANADA))
    spent = sum(r["cost_usd"] for k, r in runs.items() if not k.startswith("_")) + sum(r["cost_usd"] for r in runs.get("_incomplete", {}).values())
    stopped = None
    for label, case in plan:
        if label in runs:
            print(f"skip {label} (done)")
            continue
        if spent > args.budget_usd:
            stopped = f"budget ${args.budget_usd:.2f} exceeded (spent ${spent:.4f}) before '{label}'"
            break
        print(f"running {label} ...", flush=True)
        try:
            run = investigate_session(case["year"], case["round_number"], case["session_type"], model=args.model)
        except IncompleteRunError as exc:
            part = exc.run
            runs.setdefault("_incomplete", {})[label] = {
                "reason": exc.reason, "rounds_used": part.rounds_used, "input_tokens": part.input_tokens,
                "output_tokens": part.output_tokens, "cost_usd": part.cost_usd,
                "tokens_per_round": [{"round": i, "in": a, "out": b} for i, (a, b) in enumerate(part.tokens_per_round, start=1)],
                "tool_calls": [e.tool_name for e in part.call_log],
            }
            runs_file.write_text(json.dumps(runs, indent=2, ensure_ascii=False), encoding="utf-8")
            spent += part.cost_usd
            print(f"  INCOMPLETE ({exc.reason}) ${part.cost_usd:.4f} (running total ${spent:.4f})", flush=True)
            continue
        runs.get("_incomplete", {}).pop(label, None)
        runs[label] = record_of(run, case)
        runs_file.write_text(json.dumps(runs, indent=2, ensure_ascii=False), encoding="utf-8")
        if label.endswith(f"run 1 of {args.monaco_runs}") or case is not MONACO:
            save_findings(run, year=case["year"], round_number=case["round_number"], session_type=case["session_type"], output_dir=out_dir)
        spent += runs[label]["cost_usd"]
        print(f"  cost ${runs[label]['cost_usd']:.4f} (running total ${spent:.4f})", flush=True)
    if stopped:
        print(f"STOPPED: {stopped}")

    done = {k: v for k, v in runs.items() if not k.startswith("_")}
    incomplete = runs.get("_incomplete", {})
    total = sum(r["cost_usd"] for r in done.values()) + sum(r["cost_usd"] for r in incomplete.values())
    lines = [
        "# SAIF1 Agent - ground-truth go/no-go on Claude", "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Model: `{meta['model']}` | code state: `{meta['git_head']}`",
        f"Status: **{'COMPLETE' if not stopped and not incomplete and len(done) == len(plan) else 'INCOMPLETE - ' + (stopped or ('runs cut off: ' + ', '.join(incomplete) if incomplete else 'runs missing'))}**", "",
        "## Real cost (API usage x pricing table)", "",
        f"- Runs: {len(done)} of {len(plan)} completed, {len(incomplete)} INCOMPLETE (cut off; their spend is in the total) | tokens {sum(r['input_tokens'] for r in done.values())} in / {sum(r['output_tokens'] for r in done.values())} out (completed runs)",
        f"- **Total ${total:.4f}**; average per race ${total / max(len(done), 1):.4f}; linear extrapolation to 24 races ${total / max(len(done), 1) * 24:.2f} (a 5-run sample, not measured across 24 races)", "",
        "## Acceptance: first pass vs after repair", "",
        "| run | first-pass accepted | first-pass rejected | repair offered | final accepted | final rejected | cost |", "|---|---|---|---|---|---|---|",
    ]
    for label, r in done.items():
        lines.append(f"| {label} | {r['first_pass_accepted']} | {len(r['first_pass_rejected'])} | {r['repair_offered']} | {len(r['accepted'])} | {len(r['rejected'])} | ${r['cost_usd']:.4f} |")
    for label, r in incomplete.items():
        lines.append(f"\n**INCOMPLETE - {label}: {r['reason']}** after {r['rounds_used']} rounds, {r['input_tokens']} in / {r['output_tokens']} out, ${r['cost_usd']:.4f}; tokens per round {[(t['in'], t['out']) for t in r['tokens_per_round']]}; tools called {r['tool_calls']}")
    lines += ["", "---", ""]
    lines += [section(label, r) for label, r in done.items()]
    out = out_dir / f"ground_truth_report_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to: {out}")
    return 2 if (stopped or incomplete) else 0


if __name__ == "__main__":
    raise SystemExit(main())
