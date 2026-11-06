"""The persisted profile files must verify THEMSELVES: every number an auditor can recompute from the file's own bytes has to come out as published."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted(glob.glob(str(ROOT / "data" / "profiles" / "*.minisectors.json")))


def _docs():
    if not FILES:
        pytest.skip("no persisted profile files")
    return [(Path(p).name, json.loads(Path(p).read_text(encoding="utf-8"))) for p in FILES]


def test_every_published_reconcile_figure_is_reproducible_from_the_persisted_bytes_or_labelled_as_the_pre_rounding_one():
    for name, doc in _docs():
        recomputed = max(abs(sum(lap["durations_s"]) - lap["lap_time_s"]) for lap in doc["laps"])
        v = doc["verification"]
        figures = {k: x for k, x in v.items() if k.startswith("reconcile")}
        assert "reconcile_max_abs_s_persisted_bytes" in figures and "reconcile_max_abs_s_before_rounding" in figures, (name, sorted(figures))
        for key, value in figures.items():
            if key.endswith("before_rounding"):
                assert 0 <= value <= recomputed + 1e-12, (name, key)                  # exact arithmetic on unrounded values: never worse than the rounded file
            else:
                assert abs(value - recomputed) < 1e-12, (name, key, value, recomputed)  # an auditor recomputing from the file gets what the file says
        assert recomputed < 2e-6, name


def test_no_segment_has_more_full_throttle_time_than_segment_time_in_the_persisted_bytes():
    """So a client's full-throttle share can never exceed 1. Both fields are rounded the same way (7 dp), which is monotone, so the order survives rounding."""
    for name, doc in _docs():
        bad = [(lap["driver"], lap["lap"], i) for lap in doc["laps"] for i, (f, d) in enumerate(zip(lap["full_throttle_s"], lap["durations_s"])) if f > d]
        assert not bad, (name, len(bad), bad[:3])
