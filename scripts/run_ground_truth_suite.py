#!/usr/bin/env python
"""Ground-truth exercise for Phase 2 Milestone 2 (Senior Advisor
requirement): runs the SAIF1 agent against three real, verified persisted
sessions chosen because deterministic tools already know a tricky fact
about each one, and writes every run's VERBATIM output - plus token counts
and cost - to one report file for the user to hand back.

This is a SCRIPT, not a set of manual steps, specifically because verbatim
output transcribed by hand stops being verbatim - one command, one output
file, nothing paraphrased along the way.

Ground-truth cases (see docs/agent_tools.md and the Milestone 2 brief for
the full reasoning behind each):
  - 2024 Monaco GP, round 8, R: OCO/PER/HUL/MAG each have exactly one lap,
    excluded for reasons including inaccurate/red_flag/safety_car/
    yellow_flag - tests whether the agent reports a first-lap incident
    rather than misreading four drivers as merely slow. Run THREE times in
    a row (same session, same model) to also serve as the required
    non-determinism check - re-running a fourth, unrelated race for that
    would spend tokens with no extra signal.
  - 2024 British GP, round 12, R: GAS did not start (roster P19, zero
    laps, status "Did not start") - tests the driver_not_in_session /
    driver_did_not_run refusal-contract split end-to-end.
  - 2023 Canadian GP, round 8, R: TSU has 35 laps with an unrecognized
    tyre compound - tests whether the agent avoids inventing a compound
    for those laps rather than reporting none.

Requires the optional agent extra (`pip install -e .[agent]`) and
ANTHROPIC_API_KEY as an environment variable. Checked up front, before any
of the five API calls this makes, so a missing key fails immediately and
for free rather than partway through a paid run. The key is never logged,
echoed, or written to the report.

Usage:
    python scripts/run_ground_truth_suite.py
    python scripts/run_ground_truth_suite.py --output ground_truth_report.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from saif1.agent.investigator import (  # noqa: E402
    DEFAULT_FINDINGS_DIR,
    DEFAULT_MODEL,
    InvestigationRun,
    investigate_session,
    save_findings,
)

MONACO = {"year": 2024, "round_number": 8, "session_type": "R", "label": "2024 Monaco GP (round 8)"}
BRITISH = {"year": 2024, "round_number": 12, "session_type": "R", "label": "2024 British GP (round 12)"}
CANADA = {"year": 2023, "round_number": 8, "session_type": "R", "label": "2023 Canadian GP (round 8)"}
MONACO_VARIANCE_RUNS = 3


def _run_section(run: InvestigationRun, title: str) -> str:
    lines = [f"### {title}", ""]
    lines.append(
        f"- model: `{run.model}`  |  stop_reason: `{run.final_stop_reason}`  |  rounds used: {run.rounds_used}"
    )
    lines.append(f"- tokens: {run.input_tokens} in / {run.output_tokens} out")
    lines.append(f"- cost: ${run.cost_usd:.4f}")
    lines.append(
        f"- accepted findings: {len(run.findings)}  |  rejected by traceability check: {len(run.rejected_findings)}"
    )
    lines.append("")
    lines.append("**Verbatim submit_findings input (as received from the model, before filtering):**")
    lines.append("```json")
    lines.append(json.dumps(run.raw_submit_findings_input, indent=2, ensure_ascii=False))
    lines.append("```")
    if run.rejected_findings:
        lines.append("")
        lines.append("**Findings dropped by the traceability check:**")
        for rejected in run.rejected_findings:
            lines.append(f"- `{rejected.claim}` -- {rejected.reason}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=str, default=None,
        help="Report file path (default: timestamped, under data/agent_findings/)",
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    args = parser.parse_args(argv)

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "ERROR: ANTHROPIC_API_KEY is not set. This script reads that "
            "environment variable only and will not proceed without it - "
            "set it and retry. Nothing was run.",
            file=sys.stderr,
        )
        return 1

    generated_at = datetime.now(timezone.utc).isoformat()
    sections: list[str] = []
    all_runs: list[tuple[str, InvestigationRun]] = []

    print(f"Running {MONACO['label']} {MONACO_VARIANCE_RUNS}x (ground truth + non-determinism check)...")
    monaco_runs: list[InvestigationRun] = []
    for i in range(1, MONACO_VARIANCE_RUNS + 1):
        print(f"  run {i}/{MONACO_VARIANCE_RUNS}...", flush=True)
        run = investigate_session(MONACO["year"], MONACO["round_number"], MONACO["session_type"], model=args.model)
        monaco_runs.append(run)
        all_runs.append((f"{MONACO['label']} - run {i}", run))
        sections.append(_run_section(run, f"{MONACO['label']} - run {i} of {MONACO_VARIANCE_RUNS}"))

    # Only the first Monaco run is persisted to data/agent_findings/ - the
    # other two exist solely to measure variance for this report. Saving
    # all three would mean the second and third silently overwrite the
    # first under the project's one-file-per-session convention (see
    # persistence.py's save_result), misrepresenting what's actually kept
    # on disk versus what this report captures verbatim.
    monaco_path = save_findings(
        monaco_runs[0], year=MONACO["year"], round_number=MONACO["round_number"],
        session_type=MONACO["session_type"],
    )
    print(f"  saved (run 1 only): {monaco_path}")

    variance_summary = [
        "### Monaco non-determinism summary (3 runs, same session, same model)",
        "",
        "| run | accepted findings | rejected findings | input tokens | output tokens | cost |",
        "|---|---|---|---|---|---|",
    ]
    for i, run in enumerate(monaco_runs, start=1):
        variance_summary.append(
            f"| {i} | {len(run.findings)} | {len(run.rejected_findings)} | "
            f"{run.input_tokens} | {run.output_tokens} | ${run.cost_usd:.4f} |"
        )
    sections.append("\n".join(variance_summary) + "\n")

    for case in (BRITISH, CANADA):
        print(f"Running {case['label']}...", flush=True)
        run = investigate_session(case["year"], case["round_number"], case["session_type"], model=args.model)
        all_runs.append((case["label"], run))
        sections.append(_run_section(run, case["label"]))
        path = save_findings(
            run, year=case["year"], round_number=case["round_number"], session_type=case["session_type"]
        )
        print(f"  saved: {path}")

    total_input_tokens = sum(r.input_tokens for _, r in all_runs)
    total_output_tokens = sum(r.output_tokens for _, r in all_runs)
    total_cost = sum(r.cost_usd for _, r in all_runs)
    avg_cost_per_race = total_cost / len(all_runs)
    season_extrapolation = avg_cost_per_race * 24

    summary = [
        "## Cost summary",
        "",
        f"- Model: `{args.model}`",
        f"- Total runs in this exercise: {len(all_runs)} (3 Monaco + 1 British GP + 1 Canada)",
        f"- Total tokens: {total_input_tokens} in / {total_output_tokens} out",
        f"- Total measured cost for this exercise: ${total_cost:.4f}",
        f"- Average cost per race (this {len(all_runs)}-run sample): ${avg_cost_per_race:.4f}",
        f"- Linear extrapolation to a 24-race season: ${season_extrapolation:.2f} "
        f"(extrapolated from a {len(all_runs)}-run sample, not measured across 24 "
        "distinct races - real races will vary in how much investigation they need)",
        "",
    ]

    report = "\n".join(
        [
            "# SAIF1 Agent - Ground Truth & Non-Determinism Report",
            "",
            f"Generated: {generated_at}",
            "",
            "\n".join(summary),
            "---",
            "",
            "\n".join(sections),
        ]
    )

    output_path = (
        Path(args.output) if args.output
        else DEFAULT_FINDINGS_DIR / f"ground_truth_report_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.md"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")

    print(f"\nReport written to: {output_path}")
    print("Hand this file back verbatim - do not paraphrase its contents.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
