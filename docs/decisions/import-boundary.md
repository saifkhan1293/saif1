# Decision record: no LLM SDK between the data and a number

Recorded 2026-12-02, before the repository was made public. Enforced by `tests/test_import_boundary.py`.

## The claim

No code that computes, stores or serves a figure can import an LLM SDK, so there is no code path from a model to a calculation, and a test fails if someone adds one.

## What was true, and what was not

Two parts were already true: the SDKs are an optional extra, and nothing in the data path imports them. The third part, "a test fails", was true for eight modules only (`api.app`, `classification`, `comparison`, `standings`, `evaluation`, `track_map`, `minisector_store`, `analysis.weather`). Of the twelve modules in `src/saif1/analysis/`, one was tested with the SDKs blocked.

It mattered because both SDKs (`anthropic`, `openai`) are installed in the project venv and no workflow runs the suite, so `import anthropic` added to `analysis/pace.py` left every test green.

## What enforces it now

1. **Static.** Every `import` / `from ... import` of an LLM SDK anywhere under `src/saif1`, at any nesting depth, must be in an allow-list in the test (today: `agent/investigator.py`, the module that calls a model). This is the check that sees an import written inside a function body, which only executes at call time and is invisible to an import test.
2. **Dynamic.** Every module of the package, found by walking the source tree rather than by a hand-written list, imports in a fresh interpreter with the SDKs blocked at meta-path level. A module added tomorrow is covered tomorrow.

Each layer was shown to catch what the other cannot, by planting faults and reverting them. An `import anthropic` written inside a function body in `analysis/tyres.py` fails ONLY the static check: the import never runs when the module is imported, so the fresh-interpreter layer alone would have passed it. A top-level import in `pace.py`, a brand-new module that imports `openai`, an `importlib.import_module("anthropic")`, and `from openai import ...` in `persistence.py` each fail both. A separate test shows the blocker really blocks an installed SDK, so the dynamic layer cannot pass vacuously.

## The sentence that is now true

The allow-list is the only place in the package where a model may be imported, and it holds one module: `agent/investigator.py`. (It held a second, the OpenAI-compatible eval harness, until that was deleted.) That is a property of the whole package, not a count of tests.

## What this does not guarantee

- It covers the SDK names listed in the test (`anthropic`, `openai`, `google.generativeai`, `google.genai`, `mistralai`, `cohere`, `ollama`, `litellm`, `langchain`). A model reached by raw HTTP with `requests` or `httpx` would not be seen by it.
- An import whose name is built at runtime (`importlib.import_module(name)` with a variable) is not seen.
- It runs when someone runs the test suite. No CI runs it today.
- It says the model cannot be reached from the calculation code. It does not say the model's text is correct.

## Which layer carries which SDK in CI

The CI workflow installs the `agent` extra, so `anthropic` is really installed there (`agent/investigator.py` genuinely needs it) and the dynamic layer blocks a package that exists: a real proof for `anthropic`. No other LLM SDK is installed in CI, and none should be: declaring an SDK as a dependency just so a test can show it is not imported would be backwards, and nothing legitimate needs one. For `openai`, `google.generativeai`, `google.genai`, `mistralai`, `cohere`, `ollama`, `litellm` and `langchain`, blocking a package that is absent is vacuous, so **in CI the dynamic layer proves nothing about them and the static (AST) layer is the only guard**. Locally, where `openai` is installed in the project environment, both layers apply to it. Read "both layers cover the listed SDKs" with that in mind.
