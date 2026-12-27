"""stage -> verify -> promote: the rules that make the irreplaceable cache undamageable. Offline, stdlib only."""

from __future__ import annotations

from pathlib import Path

import pytest

from saif1.data import cache_promote as cp
from saif1.exceptions import PromotionRefused

SESSION = "2026/2026-10-25_United_States_Grand_Prix/2026-10-25_Race"
CHINA = "2024/2024-04-21_Chinese_Grand_Prix/2024-04-21_Race"


def put(root: Path, rel: str, data: bytes) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


@pytest.fixture
def dirs(tmp_path):
    stage, cache = tmp_path / "stage", tmp_path / "cache"
    stage.mkdir()
    cache.mkdir()
    return stage, cache


def test_only_session_data_files_are_staged_not_the_http_cache(dirs):
    stage, _ = dirs
    put(stage, f"{SESSION}/timing_data.ff1pkl", b"a")
    put(stage, "fastf1_http_cache.sqlite", b"sqlite")
    put(stage, f"{SESSION}/notes.txt", b"x")
    assert cp.staged_files(stage) == [f"{SESSION}/timing_data.ff1pkl"]


def test_new_files_are_copied_byte_for_byte_and_nothing_is_left_half_written(dirs):
    stage, cache = dirs
    put(stage, f"{SESSION}/timing_data.ff1pkl", b"timing")
    put(stage, f"{SESSION}/lap_count.ff1pkl", b"laps")
    plan = cp.plan_promotion(stage, cache)
    assert plan.ok and sorted(plan.to_copy) == [f"{SESSION}/lap_count.ff1pkl", f"{SESSION}/timing_data.ff1pkl"]
    cp.apply_plan(plan, stage, cache)
    assert (cache / SESSION / "timing_data.ff1pkl").read_bytes() == b"timing"
    assert not list(cache.rglob("*.promoting"))


def test_identical_files_are_skipped_so_rerunning_is_safe(dirs):
    stage, cache = dirs
    put(stage, f"{SESSION}/timing_data.ff1pkl", b"same")
    put(cache, f"{SESSION}/timing_data.ff1pkl", b"same")
    plan = cp.plan_promotion(stage, cache)
    assert plan.ok and plan.identical == [f"{SESSION}/timing_data.ff1pkl"] and plan.to_copy == []


def test_a_file_that_differs_is_a_conflict_and_the_cache_is_untouched(dirs):
    stage, cache = dirs
    put(stage, f"{SESSION}/timing_data.ff1pkl", b"NEW")
    put(stage, f"{SESSION}/lap_count.ff1pkl", b"laps")
    put(cache, f"{SESSION}/timing_data.ff1pkl", b"OLD")
    plan = cp.plan_promotion(stage, cache)
    assert not plan.ok and plan.conflicts[0][0].endswith("timing_data.ff1pkl") and "differs" in plan.conflicts[0][1]
    with pytest.raises(PromotionRefused):
        cp.apply_plan(plan, stage, cache)
    assert (cache / SESSION / "timing_data.ff1pkl").read_bytes() == b"OLD"
    assert not (cache / SESSION / "lap_count.ff1pkl").exists()       # the OTHER, harmless file was not copied either: all or nothing


def test_a_destination_that_appears_after_planning_is_never_overwritten(dirs):
    stage, cache = dirs
    put(stage, f"{SESSION}/timing_data.ff1pkl", b"NEW")
    plan = cp.plan_promotion(stage, cache)
    put(cache, f"{SESSION}/timing_data.ff1pkl", b"RACED")
    with pytest.raises(PromotionRefused, match="appeared"):
        cp.apply_plan(plan, stage, cache)
    assert (cache / SESSION / "timing_data.ff1pkl").read_bytes() == b"RACED"


def test_raw_telemetry_is_not_promoted_by_default_but_can_be_asked_for(dirs):
    stage, cache = dirs
    put(stage, f"{SESSION}/timing_data.ff1pkl", b"t")
    put(stage, f"{SESSION}/position_data.ff1pkl", b"p" * 10)
    put(stage, f"{SESSION}/car_data.ff1pkl", b"c" * 10)
    plan = cp.plan_promotion(stage, cache)
    assert plan.to_copy == [f"{SESSION}/timing_data.ff1pkl"] and len(plan.excluded) == 2
    cp.apply_plan(plan, stage, cache)
    assert not (cache / SESSION / "position_data.ff1pkl").exists()
    plan2 = cp.plan_promotion(stage, cache, include_telemetry=True)
    assert sorted(plan2.to_copy) == [f"{SESSION}/car_data.ff1pkl", f"{SESSION}/position_data.ff1pkl"] and plan2.excluded == []


def test_the_protected_china_2024_telemetry_takes_no_write_ever(dirs):
    stage, cache = dirs
    put(cache, f"{CHINA}/position_data.ff1pkl", b"AUGUST")
    put(cache, f"{CHINA}/car_data.ff1pkl", b"AUGUST")
    # a stage that would change it
    put(stage, f"{CHINA}/position_data.ff1pkl", b"DIFFERENT")
    plan = cp.plan_promotion(stage, cache, include_telemetry=True)
    assert not plan.ok and "protected" in plan.conflicts[0][1]
    with pytest.raises(PromotionRefused):
        cp.apply_plan(plan, stage, cache)
    assert (cache / CHINA / "position_data.ff1pkl").read_bytes() == b"AUGUST"
    # nor may anything be ADDED under it
    put(stage, f"{CHINA}/brand_new.ff1pkl", b"x")
    plan = cp.plan_promotion(stage, cache, include_telemetry=True)
    assert any(rel.endswith("brand_new.ff1pkl") and "protected" in why for rel, why in plan.conflicts)
    # identical bytes are not a conflict (re-fetching the same data is harmless)
    (stage / CHINA / "brand_new.ff1pkl").unlink()
    put(stage, f"{CHINA}/position_data.ff1pkl", b"AUGUST")
    assert cp.plan_promotion(stage, cache, include_telemetry=True).ok


def test_is_protected_matches_the_directory_and_not_a_lookalike():
    assert cp.is_protected(f"{CHINA}/car_data.ff1pkl") and cp.is_protected(CHINA)
    assert not cp.is_protected("2024/2024-04-21_Chinese_Grand_Prix_Sprint/x.ff1pkl")
    assert not cp.is_protected("2024/2024-03-02_Bahrain_Grand_Prix/x.ff1pkl")


def test_nothing_in_the_module_can_delete():
    src = Path(cp.__file__).read_text(encoding="utf-8")
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("#", '"')))
    assert "rmtree" not in code and ".unlink(" in code and "os.remove" not in code
    # unlink exists only for the half-written temp copy; the plan never names a destination for removal
    assert all(".promoting" in l or "tmp" in l for l in code.splitlines() if ".unlink(" in l)


def test_the_secret_scan_finds_a_token_anywhere_including_in_a_sqlite_blob(dirs):
    stage, _ = dirs
    put(stage, f"{SESSION}/timing_data.ff1pkl", b"clean")
    put(stage, "fastf1_http_cache.sqlite", b"...Bearer SECRET-TOKEN-123...")
    assert cp.scan_for_secret(stage, "SECRET-TOKEN-123") == ["fastf1_http_cache.sqlite"]
    assert cp.scan_for_secret(stage, "NOT-THERE") == [] and cp.scan_for_secret(stage, "") == []


def test_inventory_counts_files_bytes_and_the_telemetry_share(dirs):
    stage, _ = dirs
    put(stage, f"{SESSION}/timing_data.ff1pkl", b"a" * 5)
    put(stage, f"{SESSION}/car_data.ff1pkl", b"b" * 95)
    assert cp.inventory(stage) == {"files": 2, "bytes": 100, "telemetry_files": 1, "telemetry_bytes": 95}


# ---- telemetry_only (2026-12-25) ----
#
# F1 revises a session's timing after the fact, so re-fetching a race for its telemetry brings back an
# _extended_timing_data.ff1pkl that differs from the one the persisted analysis was computed from. Promoting
# that would put the cache and data/results/ out of step; aborting loses the telemetry we actually came for.
# telemetry_only takes the telemetry and leaves the rest alone - by NARROWING the plan, never by relaxing a
# rule about the files it does promote.


def _staged(tmp_path, files: dict) -> tuple:
    staging = tmp_path / "staging" / "cache"
    cache = tmp_path / "cache"
    for rel, body in files.items():
        p = staging / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body)
    cache.mkdir(parents=True, exist_ok=True)
    return staging, cache


SESS = "2026/2026-03-08_Australian_Grand_Prix/2026-03-08_Race"


def test_telemetry_only_takes_the_telemetry_and_leaves_a_differing_timing_file_alone(tmp_path):
    staging, cache = _staged(tmp_path, {
        f"{SESS}/car_data.ff1pkl": b"CAR",
        f"{SESS}/position_data.ff1pkl": b"POS",
        f"{SESS}/_extended_timing_data.ff1pkl": b"NEW TIMING",
    })
    dest = cache / SESS / "_extended_timing_data.ff1pkl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"OLD TIMING")      # the revision the analysis was computed from

    plan = cp.plan_promotion(staging, cache, include_telemetry=True, telemetry_only=True)
    assert plan.ok, "the differing timing file must not block a telemetry-only promotion"
    assert sorted(r.rsplit("/", 1)[-1] for r in plan.to_copy) == ["car_data.ff1pkl", "position_data.ff1pkl"]
    assert any("_extended_timing_data" in rel for rel, _ in plan.excluded)

    cp.apply_plan(plan, staging, cache)
    assert dest.read_bytes() == b"OLD TIMING", "the existing timing file was modified"
    assert (cache / SESS / "car_data.ff1pkl").read_bytes() == b"CAR"


def test_telemetry_only_still_refuses_to_overwrite_telemetry_that_differs(tmp_path):
    """The narrowing must not become a licence to overwrite the files it DOES promote."""
    staging, cache = _staged(tmp_path, {f"{SESS}/car_data.ff1pkl": b"NEW CAR"})
    dest = cache / SESS / "car_data.ff1pkl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"OLD CAR")
    plan = cp.plan_promotion(staging, cache, include_telemetry=True, telemetry_only=True)
    assert not plan.ok
    with pytest.raises(PromotionRefused):
        cp.apply_plan(plan, staging, cache)
    assert dest.read_bytes() == b"OLD CAR"


def test_telemetry_only_still_refuses_a_protected_directory(tmp_path):
    """The 2024 Chinese GP telemetry is protected; narrowing the plan must not reach it."""
    rel = "2024/2024-04-21_Chinese_Grand_Prix/2024-04-21_Race/car_data.ff1pkl"
    staging, cache = _staged(tmp_path, {rel: b"CAR"})
    plan = cp.plan_promotion(staging, cache, include_telemetry=True, telemetry_only=True)
    assert not plan.ok
    assert any("protected" in why for _, why in plan.conflicts)


def test_telemetry_only_needs_include_telemetry():
    """It narrows what is promoted; on its own it would mean "promote nothing", which is a mistake, not a mode."""
    with pytest.raises(ValueError, match="needs include_telemetry"):
        cp.plan_promotion(Path("."), Path("."), telemetry_only=True)


def test_an_ordinary_promotion_is_unchanged_by_the_new_flag(tmp_path):
    """The default path must behave exactly as before: a differing timing file still aborts everything."""
    staging, cache = _staged(tmp_path, {
        f"{SESS}/car_data.ff1pkl": b"CAR",
        f"{SESS}/_extended_timing_data.ff1pkl": b"NEW TIMING",
    })
    dest = cache / SESS / "_extended_timing_data.ff1pkl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"OLD TIMING")
    plan = cp.plan_promotion(staging, cache, include_telemetry=True)
    assert not plan.ok, "a differing file must still abort an ordinary promotion"
