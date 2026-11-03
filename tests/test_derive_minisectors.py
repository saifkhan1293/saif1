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
