#!/usr/bin/env python
"""TEMPORARY test-harness sibling of scripts/run_ground_truth_suite.py -
runs the same three ground-truth cases and the same 3-run Monaco
non-determinism check, but against a free-tier OpenAI-compatible endpoint
(Google Gemini, by default) instead of Anthropic. See
src/saif1/agent/harness_openai_compat.py's module docstring for why this
exists and when to delete it. DELETE THIS SCRIPT along with that module
once a real Anthropic key exists.

Free-tier daily quotas are real and can run out mid-suite (see the harness
module docstring - Google no longer publishes a fixed number, and the one
concrete figure found, via Google's own developer forum, was as tight as
20 requests/day for the current flagship model). So this script is
RESUMABLE and runs cases INDIVIDUALLY:
  - British GP and Canada are each skipped if data/agent_findings_harness/
    already holds a completed result for them.
  - The 3 Monaco variance runs are tracked in their own file
    (monaco_variance_runs.json under the same directory), appended to as
    each run completes - so a quota cut-off after run 1 or 2 keeps what
    finished and only re-attempts what didn't on the next invocation.
  - A run cut off by ProviderRetriesExhaustedError is marked INCOMPLETE, never
    written as if it were a real result, and never counted toward the
    variance check - see harness_openai_compat.ProviderRetriesExhaustedError.

Configuration is environment variables only (never a CLI argument, never
logged): SAIF1_TEST_LLM_API_KEY, SAIF1_TEST_LLM_BASE_URL, SAIF1_TEST_LLM_MODEL.

Usage:
    python scripts/run_ground_truth_suite_harness.py
    python scripts/run_ground_truth_suite_harness.py --output report.md
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # optional convenience - real env vars still work without it

from saif1.agent.harness_openai_compat import (  # noqa: E402
    HarnessCredentialError,
    HarnessDependencyError,
    OpenAICompatClient,
    ProviderRetriesExhaustedError,
    load_config_from_env,
)
from saif1.agent.investigator import (  # noqa: E402
    PRICING_PER_MTOK,
    IncompleteRunError,
    InvestigationRun,
    investigate_session,
    save_findings,
)

HARNESS_FINDINGS_DIR = Path(__file__).resolve().parents[1] / "data" / "agent_findings_harness"
MONACO_VARIANCE_FILE = HARNESS_FINDINGS_DIR / "monaco_variance_runs.json"

MONACO = {"year": 2024, "round_number": 8, "session_type": "R", "label": "2024 Monaco GP (round 8)"}
BRITISH = {"year": 2024, "round_number": 12, "session_type": "R", "label": "2024 British GP (round 12)"}
CANADA = {"year": 2023, "round_number": 8, "session_type": "R", "label": "2023 Canadian GP (round 8)"}
MONACO_VARIANCE_RUNS = 3

_FREE_TIER_PRICING = {"input": 0.0, "output": 0.0}
# For "what would this have cost on the real production model" - see
# investigate_session's own PRICING_PER_MTOK. Tokenizers differ between
# providers, so this is explicitly an approximation, labeled as such
# everywhere it's shown.
_OPUS_5_PRICING = PRICING_PER_MTOK["claude-opus-5"]


def _run_record(run: InvestigationRun) -> dict:
    """The verbatim, JSON-serializable fields the report needs from one
    run - kept separate from save_findings' on-disk document shape so the
    Monaco variance file (which holds several runs of the SAME session)
    isn't forced through the one-file-per-session convention that shape
    assumes."""
    opus_equivalent_cost = (
        run.input_tokens / 1_000_000 * _OPUS_5_PRICING["input"]
        + run.output_tokens / 1_000_000 * _OPUS_5_PRICING["output"]
    )
    return {
        "model": run.model,
        "final_stop_reason": run.final_stop_reason,
        "rounds_used": run.rounds_used,
        "input_tokens": run.input_tokens,
        "output_tokens": run.output_tokens,
        "tokens_per_round": [{"round": i, "input_tokens": inp, "output_tokens": out} for i, (inp, out) in enumerate(run.tokens_per_round, start=1)],
        "real_cost_usd": run.cost_usd,
        "approx_opus_5_equivalent_cost_usd": opus_equivalent_cost,
        "accepted_findings": [
            {
                "claim": f.claim,
                "claim_template": f.claim_template,
                "caveat_templates": f.caveat_templates,
                "supporting_values": f.supporting_values,
                "derived_values": f.derived_values,
                "tool_calls": f.tool_calls,
                "caveats": f.caveats,
            }
            for f in run.findings
        ],
        "rejected_findings": [{"claim": r.claim, "reason": r.reason} for r in run.rejected_findings],
        "raw_submit_findings_input": run.raw_submit_findings_input,
        "repair_offered": run.repair_offered,
        "first_pass_accepted_count": len(run.first_pass_findings),
        "first_pass_rejected": [{"claim": r.claim, "reason": r.reason} for r in run.first_pass_rejected_findings],
        "first_pass_raw_submit_findings_input": run.first_pass_raw_submit_findings_input,
        "tool_result_bytes": [{"round": r, "tool": t, "bytes": n} for r, t, n in run.tool_result_bytes],
    }


def _run_case(case: dict, client: OpenAICompatClient, model: str) -> dict:
    print(f"  running {case['label']}...", flush=True)
    run = investigate_session(
        case["year"], case["round_number"], case["session_type"],
        model=model, client=client, cost_per_mtok=_FREE_TIER_PRICING,
    )
    return _run_record(run)


def _load_monaco_variance_runs() -> list[dict]:
    if MONACO_VARIANCE_FILE.exists():
        return json.loads(MONACO_VARIANCE_FILE.read_text(encoding="utf-8"))
    return []


def _save_monaco_variance_runs(runs: list[dict]) -> None:
    MONACO_VARIANCE_FILE.write_text(json.dumps(runs, indent=2, ensure_ascii=False), encoding="utf-8")


def _standard_findings_path(case: dict) -> Path | None:
    """A completed run for British/Canada is detectable by the normal
    save_findings filename existing - no separate manifest needed since
    (unlike Monaco) only one completed run is ever kept per case."""
    matches = list(HARNESS_FINDINGS_DIR.glob(f"{case['year']}_{case['round_number']:02d}_*_{case['session_type']}.json"))
    return matches[0] if matches else None


def _run_section_md(title: str, record: dict) -> str:
    lines = [f"### {title}", ""]
    lines.append(
        f"- model: `{record['model']}`  |  stop_reason: `{record['final_stop_reason']}`  |  "
        f"rounds used: {record['rounds_used']}"
    )
    lines.append(f"- tokens: {record['input_tokens']} in / {record['output_tokens']} out")
    if record.get("tokens_per_round"):
        per_round = ", ".join(
            f"r{r['round']}: {r['input_tokens']} in / {r['output_tokens']} out" for r in record["tokens_per_round"]
        )
        lines.append(f"- tokens per round: {per_round}")
    if record.get("tool_result_bytes"):
        sizes = ", ".join(f"r{r['round']} {r['tool']}: {r['bytes']} B" for r in record["tool_result_bytes"])
        lines.append(f"- tool result sizes: {sizes}")
    lines.append(
        f"- cost: ${record['real_cost_usd']:.4f} real (free tier)  |  "
        f"${record['approx_opus_5_equivalent_cost_usd']:.4f} approx. if it were Claude Opus 5 "
        "(same token counts, different tokenizer - approximate)"
    )
    lines.append(
        f"- accepted findings: {len(record['accepted_findings'])}  |  "
        f"rejected by traceability check: {len(record['rejected_findings'])}"
    )
    lines.append(
        f"- repair turn offered: {record.get('repair_offered', False)}  |  "
        f"first-pass accepted: {record.get('first_pass_accepted_count', len(record['accepted_findings']))}  |  "
        f"first-pass rejected: {len(record.get('first_pass_rejected', []))}  |  "
        f"final accepted: {len(record['accepted_findings'])}"
    )
    if record.get("first_pass_rejected"):
        lines.append("")
        lines.append("**First-pass rejections (before the repair turn):**")
        for rejected in record["first_pass_rejected"]:
            lines.append(f"- `{rejected['claim']}` -- {rejected['reason']}")
    lines.append("")
    if record.get("repair_offered") and record.get("first_pass_raw_submit_findings_input"):
        lines.append("**Verbatim FIRST-PASS submit_findings input (before the repair turn):**")
        lines.append("```json")
        lines.append(json.dumps(record["first_pass_raw_submit_findings_input"], indent=2, ensure_ascii=False))
        lines.append("```")
        lines.append("")
    lines.append("**Verbatim FINAL submit_findings input (as received from the model, before filtering):**")
    lines.append("```json")
    lines.append(json.dumps(record["raw_submit_findings_input"], indent=2, ensure_ascii=False))
    lines.append("```")
    if record["rejected_findings"]:
        lines.append("")
        lines.append("**Findings dropped by the traceability check:**")
        for rejected in record["rejected_findings"]:
            lines.append(f"- `{rejected['claim']}` -- {rejected['reason']}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=str, default=None,
        help="Report file path (default: timestamped, under data/agent_findings_harness/)",
    )
    args = parser.parse_args(argv)

    if load_dotenv is not None:
        # Loads .env (if present) into the process environment WITHOUT
        # overriding a variable that's already set for real - a real
        # environment variable always wins. .env is gitignored; this never
        # reads, logs, or echoes its contents, only sets them as env vars
        # exactly as if you'd exported them yourself.
        load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)

    try:
        config = load_config_from_env()
    except HarnessCredentialError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    try:
        client = OpenAICompatClient(config)
    except HarnessDependencyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    HARNESS_FINDINGS_DIR.mkdir(parents=True, exist_ok=True)
    incomplete: list[str] = []
    sections: list[str] = []

    # --- Monaco: 3 runs, ground truth + non-determinism, resumable ---
    monaco_runs = _load_monaco_variance_runs()
    print(f"Monaco variance runs already complete: {len(monaco_runs)}/{MONACO_VARIANCE_RUNS}")
    while len(monaco_runs) < MONACO_VARIANCE_RUNS:
        run_index = len(monaco_runs) + 1
        try:
            record = _run_case(
                {**MONACO, "label": f"{MONACO['label']} - run {run_index} of {MONACO_VARIANCE_RUNS}"},
                client, config.model,
            )
        except (ProviderRetriesExhaustedError, IncompleteRunError) as exc:
            print(f"  INCOMPLETE (rate limit exhausted): {exc}")
            incomplete.append(f"Monaco run {run_index}/{MONACO_VARIANCE_RUNS}")
            break
        monaco_runs.append(record)
        _save_monaco_variance_runs(monaco_runs)  # persisted immediately - a later crash keeps this run
        print(f"  done ({record['input_tokens']} in / {record['output_tokens']} out tokens)")

    for i, record in enumerate(monaco_runs, start=1):
        sections.append(_run_section_md(f"{MONACO['label']} - run {i} of {MONACO_VARIANCE_RUNS}", record))

    if monaco_runs:
        variance_lines = [
            f"### Monaco non-determinism summary ({len(monaco_runs)} of {MONACO_VARIANCE_RUNS} runs complete)",
            "",
            "| run | accepted | rejected | input tokens | output tokens |",
            "|---|---|---|---|---|",
        ]
        for i, record in enumerate(monaco_runs, start=1):
            variance_lines.append(
                f"| {i} | {len(record['accepted_findings'])} | {len(record['rejected_findings'])} | "
                f"{record['input_tokens']} | {record['output_tokens']} |"
            )
        sections.append("\n".join(variance_lines) + "\n")

    # --- British GP, Canada: single run each, resumable by file existence ---
    all_records: list[dict] = list(monaco_runs)
    for case in (BRITISH, CANADA):
        existing_path = _standard_findings_path(case)
        if existing_path is not None:
            print(f"Skipping {case['label']} - already complete ({existing_path.name})")
            document = json.loads(existing_path.read_text(encoding="utf-8"))
            record = {
                "model": document["provenance"]["model"],
                "final_stop_reason": document["provenance"]["final_stop_reason"],
                "rounds_used": document["provenance"]["rounds_used"],
                "input_tokens": document["cost"]["input_tokens"],
                "output_tokens": document["cost"]["output_tokens"],
                "tokens_per_round": document["cost"].get("tokens_per_round", []),
                "real_cost_usd": document["cost"]["usd"],
                "approx_opus_5_equivalent_cost_usd": (
                    document["cost"]["input_tokens"] / 1_000_000 * _OPUS_5_PRICING["input"]
                    + document["cost"]["output_tokens"] / 1_000_000 * _OPUS_5_PRICING["output"]
                ),
                "accepted_findings": document["findings"],
                "rejected_findings": document["rejected_findings"],
                "raw_submit_findings_input": {"findings": document["findings"]},
                "repair_offered": document["provenance"].get("repair_offered", False),
                "first_pass_accepted_count": len(document.get("first_pass", {}).get("findings", document["findings"])),
                "first_pass_rejected": document.get("first_pass", {}).get("rejected_findings", document["rejected_findings"]),
                "first_pass_raw_submit_findings_input": document.get("first_pass", {}).get("raw_submit_findings_input", {}),
                "tool_result_bytes": document["cost"].get("tool_result_bytes", []),
            }
        else:
            try:
                run = investigate_session(
                    case["year"], case["round_number"], case["session_type"],
                    model=config.model, client=client, cost_per_mtok=_FREE_TIER_PRICING,
                )
            except (ProviderRetriesExhaustedError, IncompleteRunError) as exc:
                print(f"  INCOMPLETE (rate limit exhausted): {exc}")
                incomplete.append(case["label"])
                continue
            record = _run_record(run)
            save_findings(
                run, year=case["year"], round_number=case["round_number"], session_type=case["session_type"],
                output_dir=HARNESS_FINDINGS_DIR, harness=True, provider_host=config.provider_host,
            )
            print(f"  done ({record['input_tokens']} in / {record['output_tokens']} out tokens)")
        all_records.append(record)
        sections.append(_run_section_md(case["label"], record))

    total_input_tokens = sum(r["input_tokens"] for r in all_records)
    total_output_tokens = sum(r["output_tokens"] for r in all_records)
    total_opus_equivalent = sum(r["approx_opus_5_equivalent_cost_usd"] for r in all_records)
    n_runs = len(all_records)
    avg_opus_equivalent_per_race = total_opus_equivalent / n_runs if n_runs else 0.0

    status = "COMPLETE" if not incomplete else f"PARTIAL - incomplete: {', '.join(incomplete)}"
    summary = [
        "## Cost summary",
        "",
        f"- Status: **{status}**",
        f"- Model: `{config.model}` via `{config.provider_host}` (OpenAI-compatible endpoint)",
        f"- Runs completed: {n_runs} of {MONACO_VARIANCE_RUNS + 2}",
        f"- Total tokens: {total_input_tokens} in / {total_output_tokens} out",
        "- Real cost: **$0.00** (free tier)",
        f"- Approximate cost if these same token counts had run on Claude Opus 5: "
        f"${total_opus_equivalent:.4f} total, ${avg_opus_equivalent_per_race:.4f} average per race "
        f"(tokenizers differ between providers - this is an approximation, not a measurement)",
        f"- Linear extrapolation of that approximation to a 24-race season: "
        f"${avg_opus_equivalent_per_race * 24:.2f}",
        "",
        "**This run is NOT the Claude go/no-go.** It tests the plumbing and the validator end to end "
        "against a real model; a ground-truth failure here could be the design or could be this free "
        "model, and should be read with that in mind. The Claude go/no-go is re-run once a key exists. "
        "Nothing produced by this harness is published.",
        "",
    ]

    report = "\n".join(
        [
            "# SAIF1 Agent - TEMPORARY Gemini Harness Ground Truth Report",
            "",
            f"Generated: {datetime.now(timezone.utc).isoformat()}",
            "",
            "\n".join(summary),
            "---",
            "",
            "\n".join(sections),
        ]
    )

    output_path = (
        Path(args.output) if args.output
        else HARNESS_FINDINGS_DIR / f"ground_truth_report_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.md"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")

    print(f"\nReport written to: {output_path}")
    if incomplete:
        print(f"INCOMPLETE - re-run this script later to resume: {', '.join(incomplete)}")
    print("Hand this file back verbatim - do not paraphrase its contents.")
    return 1 if incomplete else 0


if __name__ == "__main__":
    raise SystemExit(main())
