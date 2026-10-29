"""Suppression of identical failure commits (scripts/ingest_status_repeat.py)."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ingest_status_repeat.py"
spec = importlib.util.spec_from_file_location("ingest_status_repeat", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

FAIL = {"outcome": "failed", "session": "2026_20_R", "error": "401", "timestamp": "2026-10-29T04:00:00"}


def test_identical_failure_apart_from_timestamp_is_repeat():
    assert mod.is_identical_failure_repeat(FAIL, {**FAIL, "timestamp": "2026-10-30T04:00:00"})


@pytest.mark.parametrize("change", [{"error": "500"}, {"session": "2026_21_R"}, {"outcome": "rate_limited"}])
def test_any_other_difference_commits(change):
    assert not mod.is_identical_failure_repeat(FAIL, {**FAIL, **change, "timestamp": "x"})


def test_ok_is_never_suppressed():
    ok = {"outcome": "ok", "timestamp": "a"}
    assert not mod.is_identical_failure_repeat(ok, {**ok, "timestamp": "b"})
    assert not mod.is_identical_failure_repeat(FAIL, ok)      # recovery
    assert not mod.is_identical_failure_repeat(ok, FAIL)      # first failure


@pytest.mark.parametrize("a,b", [(None, FAIL), (FAIL, None), ([], FAIL), ({}, {})])
def test_fails_open(a, b):
    assert not mod.is_identical_failure_repeat(a, b)


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    p = tmp_path / mod.STATUS_PATH
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(FAIL))
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "first")
    return tmp_path


def test_main_against_real_git_repo(repo):
    p = repo / mod.STATUS_PATH
    p.write_text(json.dumps({**FAIL, "timestamp": "later"}))
    assert mod.main([str(repo)]) == 0
    assert json.loads(p.read_text())["timestamp"] == "later"     # file on disk untouched
    p.write_text(json.dumps({**FAIL, "error": "new", "timestamp": "later"}))
    assert mod.main([str(repo)]) == 1
    p.write_text("not json")
    assert mod.main([str(repo)]) == 1


@pytest.mark.skipif(shutil.which("powershell") is None, reason="needs Windows PowerShell")
def test_wrapper_syntax_parses():
    ps = Path(SCRIPT.parent / "run_ingest_local.ps1")
    cmd = f"$e=$null;[void][System.Management.Automation.Language.Parser]::ParseFile('{ps}',[ref]$null,[ref]$e);if($e){{$e|%{{$_.Message}};exit 1}}"
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
