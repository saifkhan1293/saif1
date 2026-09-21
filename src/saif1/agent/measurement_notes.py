"""Fixed measurement notes that travel WITH a value into every rendered output.

A value that is easy to misread must never reach a reader without its
definition. Notes are code-rendered (never model prose) and attached AFTER
validation - to a question-mode answer's `text` and to an investigation
finding's `caveats` - whenever a bound value came from the named tool, so an
agent describing "the gap" cannot present it as something it is not.

No fastf1, no anthropic: pure strings.
"""

from __future__ import annotations

# The numbers are the measured agreement of the persisted gap arrays with the raw
# timing stream over all 33 sessions persisted at the time (58,071 numeric cell
# pairs) - see docs/agent_tools.md "Per-lap gaps: how they were verified".
GAP_DEFINITION = (
    "A gap here is a lap-line difference: how many seconds later a car completed the lap than the car ahead "
    "(or the leader) did, from lap-completion times. It is not the live-timing interval, which it can "
    "differ from by more than a second in about 3% of laps, mostly at restarts and pit laps."
)

GAP_AGREEMENT = (
    "Against the raw timing stream over 58,071 numeric cell pairs: 80.6% agree within 2 ms, 87.7% within 20 ms, "
    "95.7% within 0.1 s and 99.0% within 5 s; 1,773 cells (about 3%) differ by more than one second, concentrated "
    "at restarts and pit laps."
)

MEASUREMENT_NOTES: dict[str, str] = {"get_gaps": GAP_DEFINITION}


def measurement_notes(tool_names) -> list[str]:
    """The notes owed to a set of tools, in a stable order, without duplicates."""
    return [MEASUREMENT_NOTES[name] for name in sorted(set(tool_names)) if name in MEASUREMENT_NOTES]
