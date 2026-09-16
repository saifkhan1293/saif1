#!/usr/bin/env python
"""CLI entry point for Phase 2 Milestone 2: investigate one persisted
session with the SAIF1 agent and save structured, citation-backed findings.

Requires the optional agent extra (`pip install -e .[agent]`) and
ANTHROPIC_API_KEY set as an environment variable - never passed as a CLI
argument (a key on the command line ends up in shell history and process
listings; an environment variable does not), never logged, never written
to the output file.

Usage:
    python scripts/investigate_race.py --year 2024 --round 8 --session R
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from saif1.agent.investigator import (  # noqa: E402
    DEFAULT_FINDINGS_DIR,
    DEFAULT_MODEL,
    AgentDependencyError,
    MissingCredentialError,
    investigate_session,
    save_findings,
)
from saif1.exceptions import SAIF1Error  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Investigate one persisted F1 session with the SAIF1 agent."
    )
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--round", type=int, required=True, dest="round_number")
    parser.add_argument("--session", type=str, default="R", help="Session type, e.g. R or S (default: R)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument(
        "--output-dir", type=str, default=str(DEFAULT_FINDINGS_DIR),
        help="Directory to save the findings JSON into (default: data/agent_findings)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        run = investigate_session(args.year, args.round_number, args.session, model=args.model)
    except (AgentDependencyError, MissingCredentialError, SAIF1Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    path = save_findings(
        run,
        year=args.year,
        round_number=args.round_number,
        session_type=args.session,
        output_dir=Path(args.output_dir),
    )

    print(f"\n=== {args.year} {run.event_name} ({args.session}) investigation complete ===")
    print(f"Model: {run.model}  |  stop_reason: {run.final_stop_reason}  |  rounds: {run.rounds_used}")
    print(f"Findings accepted: {len(run.findings)}")
    for finding in run.findings:
        print(f"  - {finding.claim}")
    print(f"Findings rejected (failed the traceability check): {len(run.rejected_findings)}")
    for rejected in run.rejected_findings:
        print(f"  DROPPED: {rejected.claim!r} - {rejected.reason}")
    print(f"Tokens: {run.input_tokens} in / {run.output_tokens} out")
    print(f"Cost: ${run.cost_usd:.4f}")
    print(f"Saved: {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
