"""The keep-alive window must stay inside Render's free instance-hour allowance.

This is the same class of guard as the minisector floors and the weather
threshold: a number lives in a workflow file, the reasoning behind it lives in a
comment, and nothing stops the two drifting apart. Widening the cron's hour
range is a one-character edit that looks harmless and is not - overrunning the
allowance suspends EVERY free web service in the workspace until the 1st of the
next month, with no warning beforehand.

So the arithmetic is asserted here rather than trusted to the comment. If you
widen the window, this test fails and tells you what it now costs.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "keepalive.yml"

# Render's published free allowance, per workspace, per calendar month.
# Measured against https://render.com/docs/free on 2026-12-29. This is the hard
# constraint: it is not ours to tune, and a change here must come from Render.
FREE_INSTANCE_HOURS_PER_MONTH = 750

# A free service sleeps after this long without a request, so the pings keep it
# awake for roughly this much past the final one of the day.
SPIN_DOWN_GRACE_MINUTES = 15

# The longest calendar month, because the allowance is per calendar month.
LONGEST_MONTH_DAYS = 31

# What we refuse to spend. The gap between this and 750 is deliberate headroom
# for real visitors who arrive OUTSIDE the window and wake the service
# themselves - that traffic draws on the same allowance and we do not control
# it. Raising this ceiling spends that headroom; do not raise it to 750.
BUDGETED_HOURS_PER_MONTH = 600


def _workflow_text() -> str:
    assert WORKFLOW.exists(), "the keep-alive workflow is required: without it the API sleeps"
    return WORKFLOW.read_text(encoding="utf-8")


def _cron_expression(text: str) -> str:
    match = re.search(r'^\s*-\s*cron:\s*"([^"]+)"', text, re.MULTILINE)
    assert match, "no cron expression found: a keep-alive with no schedule keeps nothing alive"
    return match.group(1)


def awake_hours_per_day(cron: str) -> float:
    """Hours per day the pings hold the service awake, derived from the cron itself."""
    minute, hour = cron.split()[0], cron.split()[1]

    step_match = re.fullmatch(r"\*/(\d+)", minute)
    assert step_match, f"expected a minute step like */10, got {minute!r}"
    step = int(step_match.group(1))
    assert step < SPIN_DOWN_GRACE_MINUTES, (
        f"pings every {step} min cannot hold awake a service that sleeps after "
        f"{SPIN_DOWN_GRACE_MINUTES} min of silence"
    )

    range_match = re.fullmatch(r"(\d+)-(\d+)", hour)
    assert range_match, (
        f"expected an hour RANGE like 1-16, got {hour!r}. An unrestricted hour field "
        "means pinging around the clock, which is the suspension case this test exists to stop."
    )
    first, last = int(range_match.group(1)), int(range_match.group(2))
    assert 0 <= first <= last <= 23, f"nonsensical hour range {hour!r}"

    # First ping at first:00; last ping at last:(60-step); awake for the grace period after that.
    last_ping_hour = last + (60 - step) / 60
    return (last_ping_hour + SPIN_DOWN_GRACE_MINUTES / 60) - first


def test_the_window_stays_inside_the_budget():
    cron = _cron_expression(_workflow_text())
    per_month = awake_hours_per_day(cron) * LONGEST_MONTH_DAYS
    assert per_month <= BUDGETED_HOURS_PER_MONTH, (
        f"cron {cron!r} keeps the API awake ~{per_month:.0f} h in a {LONGEST_MONTH_DAYS}-day month, "
        f"over the {BUDGETED_HOURS_PER_MONTH} h budgeted of Render's {FREE_INSTANCE_HOURS_PER_MONTH} h "
        "free allowance. Overrunning it suspends every free web service in the workspace "
        "until the 1st of next month. Narrow the hour range."
    )


def test_the_budget_itself_leaves_room_under_the_allowance():
    # Guards the constant above, not the cron: the budget is worthless if someone
    # "fixes" a failing window by raising the ceiling to the allowance.
    assert BUDGETED_HOURS_PER_MONTH < FREE_INSTANCE_HOURS_PER_MONTH, (
        "the budget must sit BELOW the allowance, leaving headroom for visitors "
        "who wake the service outside the window"
    )


def test_around_the_clock_pinging_is_rejected():
    # The edit this whole file exists to catch, asserted directly.
    with pytest.raises(AssertionError):
        awake_hours_per_day("*/10 * * * *")
    per_month = awake_hours_per_day("*/10 0-23 * * *") * LONGEST_MONTH_DAYS
    assert per_month > BUDGETED_HOURS_PER_MONTH, (
        "pinging 0-23 must breach the budget, or this test is not testing anything"
    )


def test_the_workflow_can_be_triggered_by_hand():
    # Needed to prove the ping works without waiting up to 10 minutes for a cron.
    assert "workflow_dispatch" in _workflow_text()


def test_the_workflow_references_no_secrets():
    text = _workflow_text()
    # Matches the expression form `${{ secrets.FOO }}` and a `secrets:` block, but not
    # the word in a comment - prose explaining WHY there are none must stay allowed.
    assert not re.search(r"secrets\.\w", text), "a secret is referenced in the keep-alive"
    assert not re.search(r"^\s*secrets:", text, re.MULTILINE)
    assert not re.search(r"(KEY|TOKEN|SECRET|PASSWORD)\s*:", text, re.IGNORECASE)


def test_the_workflow_asks_for_no_write_access():
    # A ping needs to read nothing and write nothing.
    assert re.search(r"^permissions:\s*\n\s*contents:\s*read\s*$", _workflow_text(), re.MULTILINE)
