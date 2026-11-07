"""The ingestion wrapper's attempt marker: proof that a scheduled run STARTED,
so a run that dies before the Python script writes its status file is visible
instead of looking like 'a quiet period with nothing due'. Offline."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from saif1.api.app import ATTEMPT_RUNNING_GRACE_SECONDS, create_app  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")


def iso(delta_seconds=0):
    return (datetime.now(timezone.utc) - timedelta(seconds=delta_seconds)).isoformat()


def put(directory, name, doc):
    (directory / name).write_text(json.dumps(doc), encoding="utf-8")


def status_doc(age=60):
    return {"timestamp": iso(age), "outcome": "ok", "sessions": {}}


def get(tmp_path):
    return TestClient(create_app(tmp_path)).get("/ingest-status")


# ------------------------------------------------------------ the API side

def test_no_marker_means_last_attempt_is_null(tmp_path):
    put(tmp_path, "_ingest_status.json", status_doc())
    assert get(tmp_path).json()["last_attempt"] is None


def test_a_completed_attempt_is_reported_as_completed_with_its_exit_code(tmp_path):
    put(tmp_path, "_ingest_status.json", status_doc())
    put(tmp_path, "_ingest_attempt.json", {"started_at": iso(120), "stage": "completed", "completed_at": iso(100), "exit_code": 0})
    a = get(tmp_path).json()["last_attempt"]
    assert a["state"] == "completed" and a["never_completed"] is False and a["exit_code"] == 0 and a["age_seconds"] >= 120


def test_an_attempt_that_started_and_never_finished_is_flagged_once_it_cannot_just_be_running(tmp_path):
    put(tmp_path, "_ingest_status.json", status_doc(age=5 * 86400))                # the status file still says 5 days ago
    put(tmp_path, "_ingest_attempt.json", {"started_at": iso(3600), "stage": "started", "completed_at": None, "exit_code": None})
    body = get(tmp_path).json()
    assert body["last_attempt"]["state"] == "incomplete" and body["last_attempt"]["never_completed"] is True
    assert body["last_attempt"]["stage"] == "started"
    assert "day" in body["age"]                                                      # ...which is exactly why the marker is needed


def test_a_recent_incomplete_attempt_is_incomplete_but_not_yet_never_completed(tmp_path):
    put(tmp_path, "_ingest_status.json", status_doc())
    put(tmp_path, "_ingest_attempt.json", {"started_at": iso(30), "stage": "interpreter_resolved", "completed_at": None})
    a = get(tmp_path).json()["last_attempt"]
    assert a["state"] == "incomplete" and a["never_completed"] is False and ATTEMPT_RUNNING_GRACE_SECONDS > 30


def test_attempts_with_no_status_file_still_surface_instead_of_404(tmp_path):
    put(tmp_path, "_ingest_attempt.json", {"started_at": iso(7200), "stage": "started", "completed_at": None})
    r = get(tmp_path)
    assert r.status_code == 200
    body = r.json()
    assert body["outcome"] is None and body["timestamp"] is None and body["last_attempt"]["never_completed"] is True


def test_a_malformed_marker_is_ignored_not_fatal(tmp_path):
    put(tmp_path, "_ingest_status.json", status_doc())
    (tmp_path / "_ingest_attempt.json").write_text("not json", encoding="utf-8")
    r = get(tmp_path)
    assert r.status_code == 200 and r.json()["last_attempt"] is None


def test_the_marker_is_never_mistaken_for_a_session_file(tmp_path):
    put(tmp_path, "_ingest_attempt.json", {"started_at": iso(1), "stage": "started"})
    c = TestClient(create_app(tmp_path))
    assert c.get("/seasons").json() == {"seasons": []}


# NEEDS A REAL GIT CHECKOUT: this shells out to `git check-ignore`. In a `git archive` export (no .git) it fails with "fatal: not a git repository" (128) - that is the
# environment, not a defect. The same is true of test_speed_traps.py::test_the_corpus_backfill_changes_no_other_field_in_git (verify_backfill.py runs `git diff ... main`).
def test_the_marker_is_gitignored_so_it_can_never_be_committed():
    out = subprocess.run(["git", "check-ignore", "data/results/_ingest_attempt.json"], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0


# ------------------------------------------------------------ the wrapper itself (real PowerShell, scratch copy)

def run_wrapper(root):
    return subprocess.run([POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(root / "scripts" / "run_ingest_local.ps1")],
                          capture_output=True, text=True, timeout=120)


@pytest.mark.skipif(POWERSHELL is None, reason="PowerShell not available")
def test_the_wrapper_writes_the_start_marker_even_when_it_then_fails_immediately(tmp_path):
    """A scratch copy of the wrapper with NO virtualenv anywhere: it must still
    leave a marker, naming how far it got, and exit 1 - the failure that went
    unnoticed for five days used to leave no trace at all."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "run_ingest_local.ps1", tmp_path / "scripts" / "run_ingest_local.ps1")
    assert run_wrapper(tmp_path).returncode == 1
    marker = tmp_path / "data" / "results" / "_ingest_attempt.json"
    assert marker.exists()
    raw = marker.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")                                      # no BOM: json.loads must be able to read it
    doc = json.loads(raw.decode("utf-8"))
    assert doc["stage"] == "failed_no_interpreter" and doc["exit_code"] == 1 and doc["completed_at"]
    assert doc["started_at"] and doc["previous_attempt_incomplete"] is False
    put(tmp_path / "data" / "results", "_ingest_status.json", status_doc())          # and the API reads exactly what PowerShell wrote
    a = TestClient(create_app(tmp_path / "data" / "results")).get("/ingest-status").json()["last_attempt"]
    assert a["state"] == "completed" and a["stage"] == "failed_no_interpreter"


@pytest.mark.skipif(POWERSHELL is None, reason="PowerShell not available")
def test_a_previous_attempt_that_never_completed_is_recorded_by_the_next_run(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "data" / "results").mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "run_ingest_local.ps1", tmp_path / "scripts" / "run_ingest_local.ps1")
    put(tmp_path / "data" / "results", "_ingest_attempt.json",
        {"started_at": "2026-10-06T14:18:18+00:00", "stage": "started", "completed_at": None, "exit_code": None})
    run_wrapper(tmp_path)
    doc = json.loads((tmp_path / "data" / "results" / "_ingest_attempt.json").read_text(encoding="utf-8"))
    assert doc["previous_attempt_incomplete"] is True and doc["previous_attempt_started_at"] == "2026-10-06T14:18:18+00:00"


# ------------------------------------------------------------ the wrapper's COMMIT behaviour (real PowerShell, scratch repo + bare origin)
#
# The wrapper commits and pushes to a public repository unattended, so what it does and does not commit is
# tested by driving the real script: a scratch repo with a local bare "origin" (nothing here can reach the real
# remote), a stub ingest_due_sessions.py that writes whatever status STUB_OUTCOME/STUB_ERROR ask for, and the
# real ingest_status_repeat.py. Suppressing a commit that should happen hides staleness; committing one that
# should not is the daily noise this exists to stop.

import sys  # noqa: E402

STUB = '''
import json, os, sys
from datetime import datetime, timezone
doc = {"timestamp": datetime.now(timezone.utc).isoformat(), "outcome": os.environ["STUB_OUTCOME"],
       "session": "2026_20_R", "error": os.environ.get("STUB_ERROR"), "sessions": {}}
open("data/results/_ingest_status.json", "w", encoding="utf-8").write(json.dumps(doc, indent=2))
if os.environ.get("STUB_EXTRA"):
    open("data/results/" + os.environ["STUB_EXTRA"], "w", encoding="utf-8").write("{}")
sys.exit(0 if doc["outcome"] == "ok" else 1)
'''


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


class Scratch:
    def __init__(self, base):
        self.origin = base / "origin.git"
        self.root = base / "work"
        git(base, "init", "-q", "--bare", str(self.origin))
        (self.root / "scripts").mkdir(parents=True)
        (self.root / "data" / "results").mkdir(parents=True)
        for name in ("run_ingest_local.ps1", "ingest_status_repeat.py"):
            shutil.copy(ROOT / "scripts" / name, self.root / "scripts" / name)
        (self.root / "scripts" / "ingest_due_sessions.py").write_text(STUB, encoding="utf-8")
        (self.root / ".gitignore").write_text("data/results/_ingest_attempt.json\ndata/ingest_logs/\n", encoding="utf-8")
        git(self.root, "init", "-q", "-b", "main")
        git(self.root, "config", "user.email", "t@t")
        git(self.root, "config", "user.name", "t")
        git(self.root, "remote", "add", "origin", str(self.origin))
        git(self.root, "config", "branch.main.remote", "origin")        # the real checkout tracks origin/main, so a bare `git push` works
        git(self.root, "config", "branch.main.merge", "refs/heads/main")
        self.status = self.root / "data" / "results" / "_ingest_status.json"

    def run(self, outcome, error=None, extra=None):
        import os
        env = {**os.environ, "SAIF1_PYTHON": sys.executable, "STUB_OUTCOME": outcome}
        env.pop("STUB_ERROR", None)
        env.pop("STUB_EXTRA", None)
        if error:
            env["STUB_ERROR"] = error
        if extra:
            env["STUB_EXTRA"] = extra
        r = subprocess.run([POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(self.root / "scripts" / "run_ingest_local.ps1")],
                           capture_output=True, text=True, timeout=120, env=env, cwd=self.root)
        return r

    def commits(self):
        try:
            return int(git(self.root, "rev-list", "--count", "HEAD"))
        except subprocess.CalledProcessError:
            return 0

    def pushed(self):
        try:
            return int(git(self.root, "--git-dir", str(self.origin), "rev-list", "--count", "main"))
        except subprocess.CalledProcessError:
            return 0

    def disk_ts(self):
        return json.loads(self.status.read_text(encoding="utf-8"))["timestamp"]

    def committed_ts(self):
        return json.loads(git(self.root, "show", "HEAD:data/results/_ingest_status.json"))["timestamp"]


@pytest.mark.skipif(POWERSHELL is None, reason="PowerShell not available")
def test_wrapper_commit_behaviour_end_to_end(tmp_path):
    s = Scratch(tmp_path)

    # baseline: first ok run commits and pushes (the heartbeat; also seeds HEAD)
    s.run("ok")
    base = s.commits()
    assert base == 1 and s.pushed() == 1

    # 1. FIRST failure commits
    s.run("failed", "401")
    assert s.commits() == base + 1 and s.pushed() == base + 1
    committed_ts = s.committed_ts()

    # 2. IDENTICAL repeat: no commit, no push, but the file on disk IS updated (so staleness stays visible)
    r = s.run("failed", "401")
    assert r.returncode == 1                                         # the ingest exit code still propagates
    assert s.commits() == base + 1 and s.pushed() == base + 1
    assert s.disk_ts() > committed_ts and s.committed_ts() == committed_ts
    assert "NOT committed" in max((s.root / "data" / "ingest_logs").glob("ingest_*.log"), key=lambda p: p.stat().st_mtime).read_text(encoding="utf-8")
    s.run("failed", "401")                                           # and a third time: still none
    assert s.commits() == base + 1

    # 3. a CHANGED error commits
    s.run("failed", "500")
    assert s.commits() == base + 2 and s.pushed() == base + 2

    # 4. an identical repeat of the NEW error is suppressed, but ANY other changed file commits it
    s.run("failed", "500")
    assert s.commits() == base + 2
    s.run("failed", "500", extra="2026_20_new-session_R.json")
    assert s.commits() == base + 3 and s.pushed() == base + 3

    # 5. recovery to ok commits; and an identical ok after it ALSO commits (heartbeat kept)
    s.run("ok")
    assert s.commits() == base + 4
    s.run("ok")
    assert s.commits() == base + 5 and s.pushed() == base + 5
