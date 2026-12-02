"""The import boundary: no LLM SDK sits between the data and a number.

The claim this file makes testable: nothing under src/saif1 that computes, stores or serves a figure can import an LLM SDK (`anthropic`, `openai`), so
there is no code path from a model to a calculation. Two checks, because each catches what the other cannot:

  1. STATIC (AST). Every Import/ImportFrom of an SDK ANYWHERE in the source tree, at any nesting depth, must be in ALLOWED_SDK_IMPORTS - the one module that
     talks to a model. A subprocess import test cannot see `import anthropic` written inside a function body (it only runs at call time); this one does.
  2. DYNAMIC (fresh interpreter). EVERY module of the package, found by walking the source tree (a module added tomorrow is covered tomorrow, nothing is
     hand-listed), imports with the SDKs blocked at meta-path level - as if they were not installed. This is what proves the property in the environment
     the project actually runs in, where both SDKs ARE installed and a stray import would otherwise go unnoticed.

Both are needed because the SDKs are installed in the project venv and no CI runs the suite: a bare `import anthropic` added to analysis/pace.py leaves
every OTHER test green. These tests are what fails.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import blocked_import_script

SRC = Path(__file__).resolve().parents[1] / "src"
PACKAGE = SRC / "saif1"
# the two installed in the project venv (the ones a stray import would silently succeed against) plus the other common LLM client libraries
SDKS = ("anthropic", "openai", "google.generativeai", "google.genai", "mistralai", "cohere", "ollama", "litellm", "langchain")

# file (relative to src/saif1, posix) -> the SDK packages it may import. The investigator is the model-facing layer: it sends questions to a model and is
# never imported by anything that computes. (agent/harness_openai_compat.py is a second, temporary entry: the OpenAI-compatible eval harness.)
ALLOWED_SDK_IMPORTS = {
    "agent/investigator.py": {"anthropic"},
    "agent/harness_openai_compat.py": {"openai"},
}


def _source_files() -> list[Path]:
    return sorted(p for p in PACKAGE.rglob("*.py") if "__pycache__" not in p.parts)


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(SRC).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def sdk_imports_in(source: str) -> set[str]:
    """Every SDK package imported anywhere in `source`: `import x`, `from x import y`, `import x.y`, and the dynamic forms
    importlib.import_module("x") / __import__("x") with a literal name."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module] + [f"{node.module}.{al.name}" for al in node.names]          # `from google import genai` imports google.genai
        elif isinstance(node, ast.Call):
            fn = node.func
            callee = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if callee in ("import_module", "__import__") and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                names = [node.args[0].value]
        found.update(sdk for n in names for sdk in SDKS if n == sdk or n.startswith(sdk + "."))
    return found


def test_the_source_walk_finds_the_package_and_is_not_vacuous():
    names = {_module_name(p) for p in _source_files()}
    assert len(names) >= 40
    assert {"saif1.analysis.pace", "saif1.analysis.minisectors", "saif1.persistence", "saif1.data.loader", "saif1.comparison", "saif1.agent.investigator"} <= names


def test_the_detector_sees_every_form_of_sdk_import():
    assert sdk_imports_in("import anthropic") == {"anthropic"}
    assert sdk_imports_in("from openai import OpenAI") == {"openai"}
    assert sdk_imports_in("import anthropic.types") == {"anthropic"}
    assert sdk_imports_in("def f():\n    import anthropic\n") == {"anthropic"}                           # inside a function: invisible to an import test
    assert sdk_imports_in("class A:\n    def m(self):\n        from openai import x\n") == {"openai"}
    assert sdk_imports_in("import importlib\nimportlib.import_module('anthropic')") == {"anthropic"}
    assert sdk_imports_in("__import__('openai')") == {"openai"}
    assert sdk_imports_in("from google import genai") == {"google.genai"}
    assert sdk_imports_in("from google import auth") == set()                                               # google itself is not an LLM SDK
    assert sdk_imports_in("import google.generativeai as g") == {"google.generativeai"}
    assert sdk_imports_in("import cohere\nimport litellm") == {"cohere", "litellm"}
    assert sdk_imports_in("import json, os\nfrom pathlib import Path\nx = 'anthropic'  # not an import\n") == set()


def test_only_the_allowed_modules_import_an_llm_sdk_anywhere_in_the_source_tree():
    offenders = {}
    for path in _source_files():
        rel = path.relative_to(PACKAGE).as_posix()
        extra = sdk_imports_in(path.read_text(encoding="utf-8")) - ALLOWED_SDK_IMPORTS.get(rel, set())
        if extra:
            offenders[rel] = sorted(extra)
    assert not offenders, (f"these modules import an LLM SDK and are not on the allow-list ({offenders}). Nothing that computes a number may import one: "
                           "keep the model call in the agent layer, or - if this module really is model-facing - add it to ALLOWED_SDK_IMPORTS in this file, in review.")


def test_every_allowed_entry_still_exists_and_still_needs_its_entry():
    for rel, packages in ALLOWED_SDK_IMPORTS.items():
        path = PACKAGE / rel
        assert path.exists(), f"{rel} is on the allow-list but does not exist: remove the entry"
        assert sdk_imports_in(path.read_text(encoding="utf-8")) == packages, f"{rel}: the allow-list entry no longer matches what the file imports"


def test_the_blocker_really_blocks_an_installed_sdk():
    """Without this the all-modules test below could pass vacuously (a blocker that blocks nothing)."""
    script = blocked_import_script(list(SDKS), "try:\n    import anthropic\nexcept ImportError as e:\n    print('BLOCKED', e)\ntry:\n    import openai\nexcept ImportError as e:\n    print('BLOCKED', e)\n")
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert out.stdout.count("BLOCKED") == 2, f"the SDKs were importable through the blocker: {out.stdout!r}"


def test_every_module_in_the_package_imports_with_the_llm_sdks_blocked():
    modules = sorted({_module_name(p) for p in _source_files()})
    body = (
        "import importlib, traceback\n"
        f"modules = {modules!r}\n"
        "failed = {}\n"
        "for m in modules:\n"
        "    try:\n"
        "        importlib.import_module(m)\n"
        "    except BaseException as e:\n"
        "        failed[m] = type(e).__name__ + ': ' + str(e)[:200]\n"
        "import json\n"
        "print('RESULT ' + json.dumps({'imported': len(modules) - len(failed), 'failed': failed}))\n"
    )
    out = subprocess.run([sys.executable, "-c", blocked_import_script(list(SDKS), body)], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, f"stdout={out.stdout[-500:]!r} stderr={out.stderr[-1500:]!r}"
    import json
    line = next(l for l in out.stdout.splitlines() if l.startswith("RESULT "))
    result = json.loads(line[len("RESULT "):])
    assert result["imported"] == len(modules) and not result["failed"], f"modules that cannot be imported with {SDKS} blocked: {result['failed']}"
