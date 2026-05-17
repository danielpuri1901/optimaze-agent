"""Unit tests for the formulation rewriter."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from optimaze.formulation.rewriter import (
    REWRITE_TYPES,
    FormulationRewriter,
    RewriteSuggestion,
)


class _FakeLLM:
    name = "fake"
    supports_soft_prefix = False

    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        soft_prefix_path: Path | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        seed: int | None = None,
    ) -> str:
        self.calls.append({"prompt": prompt, "system": system})
        return self.response


SAMPLE_SOURCE = (
    "import gurobipy as gp\n"
    "from gurobipy import GRB\n"
    "\n"
    "m = gp.Model()\n"
    "x = m.addVar(lb=0, ub=10, vtype=GRB.INTEGER, name='x')\n"
    "y = m.addVar(lb=0, ub=10, vtype=GRB.INTEGER, name='y')\n"
    "m.addConstr(x + y <= 5)\n"
    "m.addConstr(x + y <= 7)\n"
    "m.setObjective(x + y, GRB.MAXIMIZE)\n"
    "m.optimize()\n"
)


def test_suggest_happy_path() -> None:
    payload = (
        "["
        '{"rewrite_type": "aggregate_constraints",'
        '"description": "merge dominated row",'
        '"target_lines": [7, 8],'
        '"confidence": 0.8},'
        '{"rewrite_type": "tighten_variable_bounds",'
        '"description": "tighten ub from 10 to 5",'
        '"target_lines": [5, 6],'
        '"confidence": 0.6}'
        "]"
    )
    llm = _FakeLLM(payload)
    rw = FormulationRewriter(llm)
    suggestions = rw.suggest(SAMPLE_SOURCE)
    assert len(suggestions) == 2
    assert suggestions[0].rewrite_type == "aggregate_constraints"
    assert suggestions[0].target_lines == [7, 8]
    assert 0.0 <= suggestions[0].confidence <= 1.0
    assert suggestions[1].rewrite_type == "tighten_variable_bounds"


def test_suggest_garbage_returns_empty(caplog: Any) -> None:
    llm = _FakeLLM("not json at all, just words")
    rw = FormulationRewriter(llm)
    with caplog.at_level(logging.WARNING, logger="optimaze.formulation.rewriter"):
        suggestions = rw.suggest(SAMPLE_SOURCE)
    assert suggestions == []
    assert any("JSON" in rec.message or "parseable" in rec.message for rec in caplog.records)


def test_suggest_filters_unknown_rewrite_types() -> None:
    payload = (
        "["
        '{"rewrite_type": "nonsense_rewrite", "description": "x", "target_lines": [], "confidence": 0.9},'
        '{"rewrite_type": "add_symmetry_breaking", "description": "y", "target_lines": [4], "confidence": 0.5}'
        "]"
    )
    rw = FormulationRewriter(_FakeLLM(payload))
    suggestions = rw.suggest(SAMPLE_SOURCE)
    assert len(suggestions) == 1
    assert suggestions[0].rewrite_type == "add_symmetry_breaking"
    assert all(s.rewrite_type in REWRITE_TYPES for s in suggestions)


def test_apply_happy_path() -> None:
    rewritten = (
        "import gurobipy as gp\n"
        "from gurobipy import GRB\n"
        "\n"
        "m = gp.Model()\n"
        "x = m.addVar(lb=0, ub=5, vtype=GRB.INTEGER, name='x')\n"
        "y = m.addVar(lb=0, ub=5, vtype=GRB.INTEGER, name='y')\n"
        "m.addConstr(x + y <= 5)\n"
        "m.setObjective(x + y, GRB.MAXIMIZE)\n"
        "m.optimize()\n"
    )
    llm = _FakeLLM(f"<rewrite>{rewritten}</rewrite>")
    rw = FormulationRewriter(llm)
    suggestion = RewriteSuggestion(
        rewrite_type="aggregate_constraints",
        description="drop dominated row",
        target_lines=[8],
        confidence=0.8,
    )
    result = rw.apply(SAMPLE_SOURCE, suggestion)
    assert result.parse_ok is True
    assert result.rewritten_source.strip() == rewritten.strip()
    assert result.diff != ""
    assert result.suggestion is suggestion
    assert "+" in result.diff or "-" in result.diff


def test_apply_invalid_syntax_keeps_original() -> None:
    bad = "import gurobipy as gp\ndef (:\n    pass\n"
    llm = _FakeLLM(f"<rewrite>{bad}</rewrite>")
    rw = FormulationRewriter(llm)
    suggestion = RewriteSuggestion(
        rewrite_type="tighten_variable_bounds",
        description="x",
        target_lines=[],
        confidence=0.5,
    )
    result = rw.apply(SAMPLE_SOURCE, suggestion)
    assert result.parse_ok is False
    assert result.rewritten_source == SAMPLE_SOURCE
    assert "parse" in result.explanation.lower()


def test_apply_extracts_between_rewrite_tags() -> None:
    rewritten = "x = 1\n"
    response = (
        "Some preamble we should ignore.\n"
        f"<rewrite>{rewritten}</rewrite>\n"
        "Trailing prose to ignore."
    )
    rw = FormulationRewriter(_FakeLLM(response))
    sug = RewriteSuggestion("aggregate_constraints", "d", [], 0.5)
    result = rw.apply("y = 2\n", sug)
    assert result.parse_ok is True
    assert result.rewritten_source.strip() == "x = 1"


def test_apply_falls_back_to_triple_backticks() -> None:
    rewritten = "z = 42\n"
    response = f"Here you go:\n```python\n{rewritten}```\n"
    rw = FormulationRewriter(_FakeLLM(response))
    sug = RewriteSuggestion("eliminate_redundant_variables", "d", [], 0.5)
    result = rw.apply("w = 0\n", sug)
    assert result.parse_ok is True
    assert "z = 42" in result.rewritten_source


def test_suggest_and_apply_orders_by_confidence() -> None:
    suggest_payload = (
        "["
        '{"rewrite_type": "tighten_variable_bounds", "description": "low", "target_lines": [], "confidence": 0.2},'
        '{"rewrite_type": "aggregate_constraints", "description": "high", "target_lines": [], "confidence": 0.9}'
        "]"
    )

    class _Sequenced:
        name = "seq"
        supports_soft_prefix = False

        def __init__(self) -> None:
            self.responses = [suggest_payload, "<rewrite>x = 1\n</rewrite>"]
            self.idx = 0

        def generate(self, prompt: str, **kwargs: Any) -> str:
            r = self.responses[self.idx]
            self.idx += 1
            return r

    rw = FormulationRewriter(_Sequenced())
    results = rw.suggest_and_apply("y = 0\n", max_rewrites=1)
    assert len(results) == 1
    assert results[0].suggestion.rewrite_type == "aggregate_constraints"
