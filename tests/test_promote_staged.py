"""scripts/promote_staged.py: verify-then-promote an existing staging run. The verify subprocess is faked; the
promotion machinery underneath (cache_promote) is real."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ps = _load("promote_staged")

SESSION = "2026/2026-10-25_US_GP/2026-10-25_Race"
FETCHED = {"drivers": 2, "laps": 10, "weather_rows": 3, "race_control_rows": 4, "car_rows": 100, "position_rows": 200}
GOOD = {"fastf1_version": "3.8.3", "drivers": 2, "laps": 10, "weather_rows": 3, "race_control_rows": 4, "car_rows": 100, "position_rows": 200}


def put(root: Path, rel: str, data: bytes) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


@pytest.fixture
def env(tmp_path, monkeypatch):
    run = tmp_path / "staging" / "2026_R18_R_20261101T022535Z"
    put(run / "cache", f"{SESSION}/session_info.ff1pkl", b"info")
    put(run / "cache", f"{SESSION}/car_data.ff1pkl", b"car")
    put(run / "cache", f"{SESSION}/position_data.ff1pkl", b"pos")
    put(run / "cache", "fastf1_http_cache.sqlite", b"http")
    (run / "fetch_report.json").write_text(json.dumps({"fetched": FETCHED}), encoding="utf-8")
    cache = tmp_path / "cache"
    put(cache, f"{SESSION}/session_info.ff1pkl", b"info")
    python = tmp_path / "python.exe"
    python.write_text("")
    monkeypatch.setenv("SAIF1_PYTHON", str(python))
    calls = []

    real_run = ps.subprocess.run

    def fake_run(cmd, **kw):
        if cmd[0] == "git":                  # main_checkout_root: a real, read-only git query
            return real_run(cmd, **kw)
        calls.append(cmd)
        out = fake_run.reply
        return SimpleNamespace(returncode=out[0], stdout=out[1], stderr="")

    fake_run.reply = (0, json.dumps(GOOD) + "\n")
    monkeypatch.setattr(ps.subprocess, "run", fake_run)
    return SimpleNamespace(run=run, cache=cache, calls=calls, fake=fake_run)


def go(env, *extra):
    return ps.main([str(env.run), "--cache-dir", str(env.cache), *extra])


def cache_files(cache: Path):
    return sorted(p.relative_to(cache).as_posix() for p in cache.rglob("*") if p.is_file())


def test_run_names_are_parsed_and_lookalikes_refused():
    assert ps.parse_run_name("2026_R18_R_20261101T022535Z") == (2026, 18, "R")
    assert ps.parse_run_name("2025_R08_Q_20261101T022535Z") == (2025, 8, "Q")
    assert ps.parse_run_name("cache") is None and ps.parse_run_name("2026_R18_R_latest") is None


def test_verified_telemetry_run_is_promoted_with_opt_in_and_staging_is_untouched(env):
    before = {p: p.read_bytes() for p in env.run.rglob("*") if p.is_file()}
    assert go(env, "--promote-telemetry") == 0
    assert (env.cache / SESSION / "car_data.ff1pkl").read_bytes() == b"car"
    assert (env.cache / SESSION / "position_data.ff1pkl").read_bytes() == b"pos"
    assert not (env.cache / "fastf1_http_cache.sqlite").exists()
    assert before == {p: p.read_bytes() for p in env.run.rglob("*") if p.is_file()}
    assert "--telemetry" in env.calls[0]                                  # the verify covered the telemetry too


def test_telemetry_stays_opt_in(env):
    assert go(env) == 0
    assert cache_files(env.cache) == [f"{SESSION}/session_info.ff1pkl"]


def test_running_twice_changes_nothing_and_reports_identical(env, capsys):
    assert go(env, "--promote-telemetry") == 0
    assert "Back up data/cache" in capsys.readouterr().out
    first = cache_files(env.cache)
    stamps = {p: p.stat().st_mtime_ns for p in env.cache.rglob("*") if p.is_file()}
    capsys.readouterr()
    assert go(env, "--promote-telemetry") == 0
    out = capsys.readouterr().out
    assert "0 new, 3 already identical" in out and "nothing to promote" in out
    assert "Back up data/cache" not in out                    # the advisory fires only when something was written
    assert cache_files(env.cache) == first
    assert stamps == {p: p.stat().st_mtime_ns for p in env.cache.rglob("*") if p.is_file()}


def test_a_failed_verification_writes_nothing(env):
    env.fake.reply = (1, "VERIFY FAILED: the staged cache reads back EMPTY for ['car_rows']\n")
    assert go(env, "--promote-telemetry") == 1
    assert cache_files(env.cache) == [f"{SESSION}/session_info.ff1pkl"]


def test_counts_that_differ_from_the_fetch_report_write_nothing(env):
    env.fake.reply = (0, json.dumps({**GOOD, "car_rows": 99}) + "\n")
    assert go(env, "--promote-telemetry") == 1
    assert cache_files(env.cache) == [f"{SESSION}/session_info.ff1pkl"]


def test_there_is_no_way_to_skip_verification(env):
    with pytest.raises(SystemExit):
        ps.main([str(env.run), "--cache-dir", str(env.cache), "--no-verify"])


def test_a_differing_destination_is_a_conflict_and_the_cache_is_untouched(env):
    put(env.cache, f"{SESSION}/car_data.ff1pkl", b"DIFFERENT")
    assert go(env, "--promote-telemetry") == 1
    assert (env.cache / SESSION / "car_data.ff1pkl").read_bytes() == b"DIFFERENT"
    assert not (env.cache / SESSION / "position_data.ff1pkl").exists()       # all or nothing


def test_the_protected_china_directory_takes_no_write(env):
    china = "2024/2024-04-21_Chinese_Grand_Prix/2024-04-21_Race"
    put(env.run / "cache", f"{china}/new_file.ff1pkl", b"x")
    assert go(env, "--promote-telemetry") == 1
    assert not (env.cache / china).exists()


def test_dry_run_verifies_but_writes_nothing(env):
    assert go(env, "--promote-telemetry", "--dry-run") == 0
    assert env.calls and cache_files(env.cache) == [f"{SESSION}/session_info.ff1pkl"]


@pytest.mark.parametrize("breakage", ["no_report", "no_cache", "bad_name", "no_telemetry_recorded"])
def test_a_run_that_cannot_be_checked_is_refused_before_anything_runs(env, breakage):
    run = env.run
    if breakage == "no_report":
        (run / "fetch_report.json").unlink()
    elif breakage == "no_cache":
        import shutil
        shutil.rmtree(run / "cache")
    elif breakage == "bad_name":
        run = run.rename(run.with_name("my_run"))
    else:
        (run / "fetch_report.json").write_text(json.dumps({"fetched": {k: v for k, v in FETCHED.items() if "rows" not in k or k in ("weather_rows", "race_control_rows")}}))
    rc = ps.main([str(run), "--cache-dir", str(env.cache), "--promote-telemetry"])
    assert rc == 2 and not env.calls
    assert cache_files(env.cache) == [f"{SESSION}/session_info.ff1pkl"]


def test_a_missing_cache_is_never_created_and_the_staging_cache_is_never_the_target(env, tmp_path):
    assert ps.main([str(env.run), "--cache-dir", str(tmp_path / "nope")]) == 2
    assert not (tmp_path / "nope").exists()
    assert ps.main([str(env.run), "--cache-dir", str(env.run / "cache")]) == 2
    assert not env.calls


def test_no_interpreter_means_no_promotion(env, monkeypatch):
    monkeypatch.setenv("SAIF1_PYTHON", str(env.cache / "missing.exe"))
    assert go(env, "--promote-telemetry") == 2 and not env.calls


def test_the_script_cannot_reach_the_network_or_a_credential():
    src = (ROOT / "scripts" / "promote_staged.py").read_text(encoding="utf-8")
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    for banned in ("import requests", "import fastf1", "token_manager", "getpass", "input(", "urllib", "F1_PASSWORD", "rmtree", "unlink"):
        assert banned not in code, banned
