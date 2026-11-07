"""scripts/recalibrate_minisectors.py: recalibrating from the persisted laps alone reproduces a fresh derivation's calibration."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from saif1 import minisector_store as store
from saif1.analysis import minisectors as ms
from tests.minisector_synth import SMALL_DRIVERS, make_race

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("recalibrate_minisectors", ROOT / "scripts" / "recalibrate_minisectors.py")
rc = importlib.util.module_from_spec(spec)
sys.modules["recalibrate_minisectors"] = rc
spec.loader.exec_module(rc)

SESSION = {"year": 2099, "round_number": 2, "session_type": "R", "event_name": "Synthetic Grand Prix", "session_date": "2099-01-01"}


@pytest.fixture(scope="module")
def fresh():
    return ms.derive_document(make_race(SMALL_DRIVERS, n_laps=34, seed=3), SESSION, {"fastf1_version": "x"}, store.SCHEMA_VERSION)


def old_file(doc):
    old = json.loads(store.dumps(doc))
    old["schema_version"], old["minisector_method_version"] = "1.0", "1.0.0"
    old["calibration"] = {"stale": True}
    return old


def test_recalibrating_an_old_file_reproduces_the_calibration_of_a_fresh_derivation(fresh):
    out = rc.recalibrated(old_file(fresh))
    assert out["schema_version"] == store.SCHEMA_VERSION and out["minisector_method_version"] == ms.MINISECTOR_METHOD_VERSION
    assert json.dumps(out, sort_keys=True) == json.dumps(json.loads(store.dumps(fresh)), sort_keys=True)


def test_the_command_rewrites_in_place_and_a_second_run_changes_nothing(fresh, tmp_path):
    path = tmp_path / store.profile_filename(SESSION)
    path.write_text(json.dumps(old_file(fresh)), encoding="utf-8")
    assert rc.main([str(path)]) == 0
    first = path.read_text(encoding="utf-8")
    assert first == store.dumps(fresh)
    assert rc.main([str(path)]) == 0 and path.read_text(encoding="utf-8") == first


def test_it_refuses_an_unknown_schema_a_wrong_name_and_laps_that_do_not_reconcile(fresh, tmp_path):
    bad_schema = old_file(fresh)
    bad_schema["schema_version"] = "0.5"
    with pytest.raises(store.MinisectorFileError):
        rc.recalibrated(bad_schema)
    broken = old_file(fresh)
    broken["laps"][0]["lap_time_s"] += 0.5
    with pytest.raises(store.MinisectorFileError):
        rc.recalibrated(broken)
    wrong = tmp_path / "2099_02_other-name_R.minisectors.json"
    wrong.write_text(json.dumps(old_file(fresh)), encoding="utf-8")
    assert rc.main([str(wrong)]) == 1 and [p.name for p in tmp_path.iterdir()] == [wrong.name]      # nothing was written beside it


def test_it_never_reads_telemetry_or_deletes_anything():
    code = "\n".join(l for l in (ROOT / "scripts" / "recalibrate_minisectors.py").read_text(encoding="utf-8").splitlines() if not l.lstrip().startswith("#"))
    for banned in ("fastf1", "unlink", "rmtree", "os.remove", "load_session", "ff1pkl"):
        assert banned not in code, banned



# These modules calibrate real sessions (the slowest single test runs about 200 s alone and several times that under load): their own limit, so the default stays a hang backstop.
import pytest as _pytest_for_timeout  # noqa: E402

pytestmark = _pytest_for_timeout.mark.timeout(900)
