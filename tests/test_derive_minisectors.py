"""scripts/derive_minisectors.py: the parts that do not need a FastF1 session."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("derive_minisectors", ROOT / "scripts" / "derive_minisectors.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["derive_minisectors"] = mod
    spec.loader.exec_module(mod)
    return mod


dm = _load()


def test_the_tool_cannot_delete_anything():
    src = (ROOT / "scripts" / "derive_minisectors.py").read_text(encoding="utf-8")
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    for banned in ("unlink", "rmtree", "os.remove", "rmdir", "shutil.move", "os.rename"):
        assert banned not in code, banned


def test_a_missing_cache_is_refused_and_never_created(tmp_path):
    missing = tmp_path / "nope"
    assert dm.main(["--year", "2026", "--round", "18", "--cache-dir", str(missing), "--profiles-dir", str(tmp_path / "p")]) == 2
    assert not missing.exists() and not (tmp_path / "p").exists()


def test_source_digests_cover_every_session_pickle_with_a_cache_relative_path(tmp_path):
    session = tmp_path / "2026" / "2026-10-25_Test_Grand_Prix" / "2026-10-25_Race"
    session.mkdir(parents=True)
    (session / "car_data.ff1pkl").write_bytes(b"car")
    (session / "lap_count.ff1pkl").write_bytes(b"laps")
    (session / "notes.txt").write_bytes(b"not session data")
    files = dm.source_files(tmp_path, "/static/2026/2026-10-25_Test_Grand_Prix/2026-10-25_Race/")
    assert [f["path"] for f in files] == ["2026/2026-10-25_Test_Grand_Prix/2026-10-25_Race/car_data.ff1pkl", "2026/2026-10-25_Test_Grand_Prix/2026-10-25_Race/lap_count.ff1pkl"]
    assert files[0]["sha256"] == hashlib.sha256(b"car").hexdigest()


def test_the_capture_refuses_empty_telemetry_and_a_session_loaded_without_race_control():
    import pytest
    from saif1.data import telemetry_capture as cap
    from saif1.exceptions import TelemetryNotCached

    class Empty:
        car_data, pos_data = {"1": []}, {"1": []}

    with pytest.raises(TelemetryNotCached):
        cap.require_telemetry(Empty())

    class NoDeleted:
        class laps:
            columns = ["LapTime"]

    with pytest.raises(TelemetryNotCached):
        cap.laps_from_session(NoDeleted())


def test_a_short_telemetry_feed_is_refused_with_the_numbers_that_prove_it():
    """Monaco 2026's real counts: a truncated position_data.ff1pkl left 1289 of 1415 timed laps without samples."""
    import pytest
    from saif1.data import telemetry_capture as cap
    from saif1.exceptions import TelemetryNotCached

    with pytest.raises(TelemetryNotCached) as exc:
        cap.require_telemetry_coverage({"laps_timed": 1415, "laps_without_telemetry": 1289})
    msg = str(exc.value)
    assert "1289 of 1415" in msg and "91.1%" in msg
    assert "fetch_session.py" in msg and "sign-in" in msg


def test_every_session_already_derived_passes_the_coverage_guard():
    """All 18 persisted profiles were derived from a feed with no lap missing telemetry; the guard must not touch them."""
    import json

    from saif1.data import telemetry_capture as cap

    seen = 0
    for path in sorted((ROOT / "data" / "profiles").glob("*.minisectors.json")):
        prov = json.loads(path.read_text(encoding="utf-8")).get("provenance", {})
        if "laps_timed" not in prov:
            continue
        assert cap.require_telemetry_coverage(prov) is prov, path.name
        assert (prov.get("laps_without_telemetry") or 0) == 0, path.name
        seen += 1
    assert seen >= 9, f"expected the persisted profiles to be checked, saw {seen}"


def test_the_guard_sits_in_the_gap_the_measurement_found():
    from saif1.data import telemetry_capture as cap
    from saif1.exceptions import TelemetryNotCached
    import pytest

    assert cap.MAX_LAPS_WITHOUT_TELEMETRY > 0.0, "a complete feed must pass"
    assert cap.MAX_LAPS_WITHOUT_TELEMETRY < 0.911, "Monaco 2026's truncated feed must fail"
    cap.require_telemetry_coverage({"laps_timed": 1000, "laps_without_telemetry": 0})
    cap.require_telemetry_coverage({"laps_timed": 1000, "laps_without_telemetry": 50})
    with pytest.raises(TelemetryNotCached):
        cap.require_telemetry_coverage({"laps_timed": 1000, "laps_without_telemetry": 51})


def test_no_timed_laps_is_left_to_the_other_gates():
    """Zero timed laps is a different failure; this guard must not divide by zero or claim the feed is short."""
    from saif1.data import telemetry_capture as cap

    cap.require_telemetry_coverage({"laps_timed": 0, "laps_without_telemetry": 0})
    cap.require_telemetry_coverage({})


def test_the_derivation_runs_the_coverage_guard_before_deriving():
    src = (ROOT / "scripts" / "derive_minisectors.py").read_text(encoding="utf-8")
    assert "cap.require_telemetry_coverage(counts)" in src
    assert src.index("cap.require_telemetry_coverage(counts)") < src.index("ms.derive_document(")
