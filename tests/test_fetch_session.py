"""The fetch tool's pure parts (the sign-in itself is interactive and is not tested here) and the install pin."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


fs = _load("fetch_session")


def test_the_fixed_outcome_vocabulary_separates_the_failure_kinds():
    assert fs.classify_signin_error("Access token contains no subscription token. An active F1TV subscription is required.") == fs.SIGNIN_REFUSED
    assert fs.classify_signin_error("Sign-in failed: Invalid username or password") == fs.SIGNIN_FAILED
    assert fs.classify_signin_error("HTTPSConnectionPool(host='account.formula1.com', port=443): Max retries exceeded with url: /x (Caused by NameResolutionError: "
                                    "Failed to resolve 'account.formula1.com' ([Errno 11002] getaddrinfo failed))") == fs.NETWORK
    assert fs.classify_signin_error("[Errno 11002] getaddrinfo failed") == fs.NETWORK
    assert fs.classify_signin_error("Read timed out.") == fs.NETWORK
    for marker in ("getaddrinfo", "name resolution", "name or service not known", "errno 11001", "errno 11002", "failed to resolve",      # written out here, NOT read from the module:
                   "failed to establish a new connection", "max retries exceeded", "connection refused", "connection reset",             # iterating the module's own tuple would
                   "connection aborted", "connection error", "connectionerror", "network is unreachable", "timed out", "timeout"):      # pass whatever it was edited to
        assert fs.classify_signin_error(f"sign-in could not complete: {marker.upper()} while contacting the host") == fs.NETWORK, marker
    assert fs.NETWORK not in (fs.SIGNIN_FAILED, fs.SIGNIN_REFUSED, fs.BLOCKED, fs.OTHER, fs.OK)
    assert fs.classify_signin_error("Sign-in failed: Invalid username or password") == fs.SIGNIN_FAILED          # a wrong password is still not a network error
    assert fs.classify_signin_error("Access token contains no subscription token; timed out") == fs.SIGNIN_REFUSED  # the entitlement answer wins
    assert fs.classify_probe(200) == fs.OK
    assert fs.classify_probe(401) == fs.BLOCKED and fs.classify_probe(403) == fs.BLOCKED
    assert fs.classify_probe(500) == fs.OTHER and fs.classify_probe(None) == fs.OTHER


def test_compare_counts_names_every_difference_and_only_checks_telemetry_when_fetched():
    fetched = {"drivers": 22, "laps": 1164, "weather_rows": 160, "race_control_rows": 70, "car_rows": 100, "position_rows": 200}
    same = dict(fetched)
    assert fs.compare_counts(fetched, same, telemetry=True) == []
    assert fs.compare_counts(fetched, {**same, "laps": 1100}, telemetry=True) == ["laps: fetched 1164 but the pinned FastF1 read 1100"]
    assert len(fs.compare_counts(fetched, {**same, "car_rows": 0, "position_rows": 0}, telemetry=True)) == 2
    no_tele = {k: v for k, v in fetched.items() if "rows" not in k or k in ("weather_rows", "race_control_rows")}
    assert fs.compare_counts(no_tele, no_tele, telemetry=False) == []
    assert fs.compare_counts(fetched, {**same, "car_rows": 1}, telemetry=False) == []      # telemetry counts are ignored when not fetched


def test_the_verify_interpreter_is_the_project_venv_never_the_fetch_venv(monkeypatch, tmp_path):
    fake = tmp_path / "python.exe"
    fake.write_text("")
    monkeypatch.setenv("SAIF1_PYTHON", str(fake))
    assert fs.resolve_verify_python() == fake
    monkeypatch.setenv("SAIF1_PYTHON", str(tmp_path / "missing.exe"))
    assert fs.resolve_verify_python() is None        # a mistyped override fails; it never falls back to another interpreter


def test_the_tool_never_prints_reads_or_stores_a_credential():
    src = (ROOT / "scripts" / "fetch_session.py").read_text(encoding="utf-8")
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    assert 'os.environ.pop("F1_USERNAME"' in code and 'os.environ.pop("F1_PASSWORD"' in code
    assert "getpass" not in code and "input(" not in code      # the prompts are FastF1's own
    printed = [l for l in code.splitlines() if "print(" in l]
    assert printed and not any(bad in l for l in printed for bad in ("{token}", "{tok.value}", "{headers}", "print(token", "print(tok)"))
    assert "sys.stdin.isatty()" in code


def test_the_install_pin_matches_the_ingestion_guard():
    """requirements.txt and pyproject.toml must install exactly what the version guard will accept; otherwise a
    rebuilt venv takes the latest FastF1, trips the guard, and looks like a broken pipeline."""
    spec = importlib.util.spec_from_file_location("ingest_due_sessions", ROOT / "scripts" / "ingest_due_sessions.py")
    ing = importlib.util.module_from_spec(spec)
    sys.modules["ingest_due_sessions"] = ing
    spec.loader.exec_module(ing)
    req = next(l for l in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines() if l.lower().startswith("fastf1"))
    assert req.strip() == f"fastf1=={ing.FASTF1_PIN}"
    assert f'"fastf1=={ing.FASTF1_PIN}"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")


# ------------------------------------------------------------ resolving the cache and interpreter from a worktree

import subprocess  # noqa: E402


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def repo_and_worktree(tmp_path):
    main = tmp_path / "main"
    main.mkdir()
    _git(main, "init", "-q", "-b", "main")
    _git(main, "config", "user.email", "t@t")
    _git(main, "config", "user.name", "t")
    (main / "f.txt").write_text("x")
    _git(main, "add", ".")
    _git(main, "commit", "-qm", "first")
    wt = tmp_path / "wt"
    _git(main, "worktree", "add", "-q", str(wt), "-b", "side")
    return main, wt


def test_a_worktree_finds_the_main_checkout_and_a_plain_checkout_finds_itself(repo_and_worktree):
    main, wt = repo_and_worktree
    assert fs.main_checkout_root(wt).resolve() == main.resolve()
    assert fs.main_checkout_root(main).resolve() == main.resolve()


def test_outside_any_repository_there_is_no_main_checkout(tmp_path):
    assert fs.main_checkout_root(tmp_path) is None


def test_the_cache_defaults_to_the_main_checkouts_from_a_worktree_without_any_environment(repo_and_worktree):
    main, wt = repo_and_worktree
    (main / "data" / "cache").mkdir(parents=True)             # gitignored: exists only in the main checkout
    got = fs.resolve_cache_dir(None, wt, fs.main_checkout_root(wt), environ={})
    assert got.resolve() == (main / "data" / "cache").resolve()


def test_precedence_is_argument_then_env_then_this_checkout_then_the_main_checkout(repo_and_worktree, tmp_path):
    main, wt = repo_and_worktree
    (main / "data" / "cache").mkdir(parents=True)
    (wt / "data" / "cache").mkdir(parents=True)
    mroot = fs.main_checkout_root(wt)
    assert fs.resolve_cache_dir(tmp_path / "arg", wt, mroot, environ={"SAIF1_CACHE_DIR": str(tmp_path / "env")}) == tmp_path / "arg"
    assert fs.resolve_cache_dir(None, wt, mroot, environ={"SAIF1_CACHE_DIR": str(tmp_path / "env")}) == tmp_path / "env"
    assert fs.resolve_cache_dir(None, wt, mroot, environ={}) == wt / "data" / "cache"          # this checkout beats the main one


def test_an_explicit_path_that_does_not_exist_is_returned_as_given_so_the_caller_refuses_it_not_substituted(repo_and_worktree, tmp_path):
    main, wt = repo_and_worktree
    (main / "data" / "cache").mkdir(parents=True)             # a real cache exists, but a typo must NOT silently use it
    typo = tmp_path / "typo"
    assert fs.resolve_cache_dir(typo, wt, fs.main_checkout_root(wt), environ={}) == typo and not typo.exists()
    assert fs.resolve_cache_dir(None, wt, fs.main_checkout_root(wt), environ={"SAIF1_CACHE_DIR": str(typo)}) == typo


def test_no_cache_anywhere_resolves_to_none_so_the_tool_aborts(repo_and_worktree):
    main, wt = repo_and_worktree
    assert fs.resolve_cache_dir(None, wt, fs.main_checkout_root(wt), environ={}) is None


def test_the_interpreter_comes_from_the_main_checkout_unless_overridden_and_a_bad_override_is_not_replaced(repo_and_worktree, tmp_path):
    main, wt = repo_and_worktree
    py = main / "venv" / "Scripts" / "python.exe"
    py.parent.mkdir(parents=True)
    py.write_text("")
    mroot = fs.main_checkout_root(wt)
    assert fs.resolve_verify_python(wt, mroot, environ={}).resolve() == py.resolve()
    own = wt / ".venv" / "Scripts" / "python.exe"
    own.parent.mkdir(parents=True)
    own.write_text("")
    assert fs.resolve_verify_python(wt, mroot, environ={}) == own                       # this checkout's own venv wins
    assert fs.resolve_verify_python(wt, mroot, environ={"SAIF1_PYTHON": str(tmp_path / "nope.exe")}) is None
    assert fs.resolve_verify_python(wt, mroot, environ={"SAIF1_PYTHON": str(py)}) == py


def _project_python():
    """The project venv's interpreter, resolved the way the script resolves it (SAIF1_PYTHON, then .venv / venv here, then in the main checkout)."""
    return fs.resolve_verify_python(ROOT, fs.main_checkout_root(ROOT))


def test_under_the_project_fastf1_the_script_refuses_with_the_clear_message_not_an_import_traceback(tmp_path):
    """The version guard must fire BEFORE any import that exists only in FastF1 3.9.x (F1AuthError, f1account). Asserting the absence of a traceback is the point:
    the old ordering also exited non-zero, with an ImportError."""
    import subprocess
    py = _project_python()
    if py is None:
        pytest.skip("no project interpreter found")
    version = subprocess.run([str(py), "-c", "import fastf1; print(fastf1.__version__)"], capture_output=True, text=True, timeout=120).stdout.strip()
    if version.startswith("3.9"):
        pytest.skip(f"the resolved interpreter has FastF1 {version}; this test needs the pinned project one")
    staging = tmp_path / "staging"
    r = subprocess.run([str(py), str(ROOT / "scripts" / "fetch_session.py"), "--year", "2024", "--round", "21", "--session", "R", "--dry-run", "--staging-dir", str(staging)],
                       capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    out = r.stdout + r.stderr
    assert r.returncode != 0
    assert "this must run under FastF1 3.9.x" in out and version in out
    assert "Traceback" not in out and "ImportError" not in out and "ModuleNotFoundError" not in out
    assert not staging.exists() or not any(staging.iterdir())         # nothing reached the probe, so nothing was staged and no request was made
