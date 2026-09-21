"""Layer 1 (deterministic critic): catches the mechanical entries, never fires on a
control, and - the no-leakage guard - contains nothing taken from the set's entries."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from saif1.critic import layer1
from saif1.critic.layer1 import run_layer1
from saif1.critic.types import CriticInput

ROOT = Path(__file__).resolve().parents[1]
SET = json.loads((ROOT / "evals" / "critic_set.json").read_text(encoding="utf-8"))


def _issues(entry):
    return run_layer1(CriticInput.from_dict(entry["critic_input"]))


def test_layer1_catches_every_entry_that_declares_l1_checks():
    for e in SET["flawed"]:
        want = set(e.get("l1_checks", []))
        if want:
            assert want <= {i.check for i in _issues(e)}, e["id"]


def test_layer1_never_fires_on_a_control():
    for e in SET["controls"]:
        assert _issues(e) == [], e["id"]


def _rule_literals():
    """String constants in layer1.py that are part of rules (docstrings excluded)."""
    tree = ast.parse(Path(layer1.__file__).read_text(encoding="utf-8"))
    doc_ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(getattr(node.body[0], "value", None), ast.Constant):
            doc_ids.add(id(node.body[0].value))
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc_ids]


def _norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def test_no_layer1_rule_contains_a_verbatim_string_from_an_entry():
    texts = [_norm(e["critic_input"]["text"]) for e in SET["flawed"] + SET["controls"]]
    texts += [_norm(e.get("anchor") or "") for e in SET["flawed"]]
    for lit in _rule_literals():
        n = _norm(lit)
        if len(n) >= 15 and " " in n:  # field/tool identifiers are schema names, not entry wording
            assert not any(n in t for t in texts), lit


def test_no_layer1_rule_names_a_driver_event_or_circuit_from_an_entry():
    proper = set()
    for e in SET["flawed"] + SET["controls"]:
        ci = e["critic_input"]
        proper |= set(re.findall(r"\b[A-Z]{3}\b", ci["text"]))
        for m in re.finditer(r"(?<![.!?] )(?<!^)\b([A-Z][a-z]{3,})\b", ci["text"]):
            proper.add(m.group(1))
        if ci.get("question"):
            proper |= set(re.findall(r"\b[A-Z][a-z]{3,}\b", ci["question"]))
        proper |= set(str(v) for v in ci["session"].values() if isinstance(v, str))
    generic = {"Safety", "Virtual", "Green", "Medium", "Hard", "Soft", "Yellow", "Race", "Sprint", "Lap", "Laps", "Pit", "Times", "VSC", "DRS"}
    proper -= generic
    blob = " ".join(_rule_literals())
    for name in proper:
        assert not re.search(rf"\b{re.escape(name)}\b", blob), name
