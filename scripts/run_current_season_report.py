#!/usr/bin/env python
"""One investigator run (Opus by default) on one persisted session, then the
two-layer critic (Sonnet) on each accepted finding. Single run, no retries: a
second attempt is the user's decision. ANTHROPIC_API_KEY from the environment
or repo-root .env only; never logged or written.

    python scripts/run_current_season_report.py --year 2026 --round 13 --session R
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

from saif1.agent.investigator import DEFAULT_MODEL, IncompleteRunError, investigate_session, save_findings  # noqa: E402
from saif1.critic.pipeline import review  # noqa: E402
from saif1.critic.types import CriticInput  # noqa: E402


def critic_input(f, session: dict) -> CriticInput:
    values = []
    for rec in [*f.supporting_values.values(), *f.derived_values.values()]:
        values.append({k: rec[k] for k in ("value", "tool", "path", "arguments") if k in rec})
    text = " ".join([f.claim, *f.caveats])
    return CriticInput(kind="accepted_finding", session=session, text=text, values=values, caveats=list(f.caveats))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--round", type=int, required=True, dest="round_number")
    ap.add_argument("--session", default="R")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--critic-model", default="claude-sonnet-5")
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "agent_findings_claude" / "current_season"))
    args = ap.parse_args()
    load_dotenv(ROOT / ".env", override=False)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY is not set.", file=sys.stderr)
        return 1
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        run = investigate_session(args.year, args.round_number, args.session, model=args.model)
    except IncompleteRunError as exc:
        print(f"INCOMPLETE RUN: {exc.reason} (cost ${exc.run.cost_usd:.4f})")
        return 2
    path = save_findings(run, year=args.year, round_number=args.round_number, session_type=args.session, output_dir=out)
    session = {"year": args.year, "round_number": args.round_number, "session_type": args.session}
    print(f"=== {args.year} {run.event_name} ({args.session}) | {run.model} | rounds {run.rounds_used} | stop {run.final_stop_reason}")
    print(f"tokens {run.input_tokens} in / {run.output_tokens} out | investigator cost ${run.cost_usd:.4f} | saved {path}")
    print(f"\nACCEPTED FINDINGS: {len(run.findings)}")
    reviews, critic_cost = [], 0.0
    for n, f in enumerate(run.findings, 1):
        print(f"\n[{n}] CLAIM: {f.claim}")
        for c in f.caveats:
            print(f"    CAVEAT: {c}")
        try:
            rv = review(critic_input(f, session), model=args.critic_model)
        except IncompleteRunError as exc:
            print(f"    CRITIC INCOMPLETE: {exc.reason} (${exc.run.cost_usd:.4f})")
            critic_cost += exc.run.cost_usd
            reviews.append({"finding": n, "incomplete": exc.reason})
            continue
        critic_cost += rv.cost_usd
        print(f"    CRITIC: {rv.verdict} | layers {list(rv.layers_run)} | ${rv.cost_usd:.4f}")
        for i in rv.issues:
            print(f"      [L{i.layer} {i.check}/{i.category}/{i.severity}] \"{i.claim_excerpt[:160]}\"\n        {i.message[:400]}\n        remedy: {i.remedy[:300]}")
        for d in rv.discarded_issues:
            print(f"      (discarded: {d})")
        reviews.append({"finding": n, "verdict": rv.verdict, "layers": list(rv.layers_run), "cost_usd": rv.cost_usd,
                        "issues": [dataclasses.asdict(i) for i in rv.issues], "discarded": list(rv.discarded_issues)})
    print(f"\nREJECTED FINDINGS: {len(run.rejected_findings)}")
    for r in run.rejected_findings:
        print(f"  DROPPED: {r.claim!r}\n    reason: {r.reason}")
    (out / f"critic_{args.year}_{args.round_number:02d}_{args.session}.json").write_text(json.dumps(reviews, indent=2, default=str), encoding="utf-8")
    print(f"\nCOST: investigator ${run.cost_usd:.4f} + critic ${critic_cost:.4f} = ${run.cost_usd + critic_cost:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
