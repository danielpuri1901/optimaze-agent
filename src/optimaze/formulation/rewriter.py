"""LLM-driven Python AST edits of a user's Gurobi model source."""

from __future__ import annotations

import ast
import difflib
import json
import logging
import re
from dataclasses import dataclass, field

from optimaze.agents.llm_client import LLMClient, LLMError

logger = logging.getLogger(__name__)

REWRITE_TYPES = [
    "aggregate_constraints",
    "eliminate_redundant_variables",
    "add_symmetry_breaking",
    "tighten_variable_bounds",
]


_SUGGEST_SYSTEM = """You are an expert in Gurobi MIP formulations.

Read the user's Python Gurobi model source and propose up to 4 ranked rewrite
suggestions, one per rewrite_type, ONLY when applicable. Rewrite types:
- aggregate_constraints: merge redundant or dominated constraint rows
- eliminate_redundant_variables: detect and remove unused or implied variables
- add_symmetry_breaking: add constraints to break detected symmetric structure
- tighten_variable_bounds: replace loose bounds with computed tighter bounds

Return ONLY a JSON list. Each element must have the shape:
{
  "rewrite_type": "<one of the four types>",
  "description": "<plain-English description of the change>",
  "target_lines": [<int>, ...],
  "confidence": <float in 0..1>
}

If no rewrite is applicable, return []. Output JSON only, no prose.
"""

_APPLY_SYSTEM = """You are an expert in Gurobi MIP formulations.

Apply the requested rewrite to the user's Python Gurobi model source.

Constraints:
- Keep all imports and the overall structure intact.
- Only modify what the suggestion targets.
- The result must be valid, runnable Python.

Output ONLY the full rewritten Python source between <rewrite> and </rewrite>
tags. Do not include any prose, commentary, or markdown outside those tags.
"""


@dataclass
class RewriteSuggestion:
    rewrite_type: str
    description: str
    target_lines: list[int] = field(default_factory=list)
    confidence: float = 0.0


@dataclass
class RewriteResult:
    original_source: str
    rewritten_source: str
    suggestion: RewriteSuggestion
    diff: str
    parse_ok: bool
    explanation: str


def _extract_json_array(text: str) -> str | None:
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        return fence.group(1).strip()
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return None


def _parse_suggestions(raw: str) -> list[RewriteSuggestion]:
    candidate = _extract_json_array(raw)
    if candidate is None:
        logger.warning("LLM suggestion output had no parseable JSON array")
        return []
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        logger.warning("LLM suggestion output JSON decode failed: %s", exc)
        return []
    if not isinstance(data, list):
        logger.warning("LLM suggestion JSON was not a list (got %s)", type(data).__name__)
        return []
    out: list[RewriteSuggestion] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        rtype = item.get("rewrite_type")
        if rtype not in REWRITE_TYPES:
            continue
        target_lines_raw = item.get("target_lines") or []
        target_lines: list[int] = []
        if isinstance(target_lines_raw, list):
            for v in target_lines_raw:
                try:
                    target_lines.append(int(v))
                except (TypeError, ValueError):
                    continue
        try:
            confidence = float(item.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))
        out.append(
            RewriteSuggestion(
                rewrite_type=str(rtype),
                description=str(item.get("description", "")),
                target_lines=target_lines,
                confidence=confidence,
            )
        )
    return out


def _extract_rewritten_source(raw: str) -> str | None:
    m = re.search(r"<rewrite>(.*?)</rewrite>", raw, re.DOTALL)
    if m:
        return m.group(1).strip("\n")
    fences = re.findall(r"```(?:python)?\s*(.*?)```", raw, re.DOTALL)
    if fences:
        return fences[0].strip("\n") if len(fences) == 1 else "\n".join(fences).strip("\n")
    first = raw.find("```")
    last = raw.rfind("```")
    if first != -1 and last != -1 and last > first:
        inner = raw[first + 3 : last]
        inner = re.sub(r"^[a-zA-Z0-9_+-]*\n", "", inner)
        return inner.strip("\n")
    return None


def _unified_diff(original: str, rewritten: str) -> str:
    return "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            rewritten.splitlines(keepends=True),
            fromfile="original.py",
            tofile="rewritten.py",
        )
    )


class FormulationRewriter:
    """Suggest and apply formulation rewrites via an LLM backend."""

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm = llm_client

    def suggest(self, source: str) -> list[RewriteSuggestion]:
        prompt = (
            "Model source to analyze:\n\n"
            "```python\n"
            f"{source}\n"
            "```\n\n"
            "Return up to 4 ranked suggestions as a JSON list."
        )
        try:
            raw = self.llm.generate(
                prompt,
                system=_SUGGEST_SYSTEM,
                max_tokens=1024,
                temperature=0.2,
            )
        except LLMError as exc:
            logger.warning("LLM suggest call failed: %s", exc)
            return []
        return _parse_suggestions(raw)

    def apply(self, source: str, suggestion: RewriteSuggestion) -> RewriteResult:
        prompt = (
            "Original source:\n\n"
            "```python\n"
            f"{source}\n"
            "```\n\n"
            f"Rewrite type: {suggestion.rewrite_type}\n"
            f"Description: {suggestion.description}\n"
            f"Target lines: {suggestion.target_lines}\n\n"
            "Return ONLY the full rewritten source between <rewrite> and </rewrite>."
        )
        try:
            raw = self.llm.generate(
                prompt,
                system=_APPLY_SYSTEM,
                max_tokens=4096,
                temperature=0.1,
            )
        except LLMError as exc:
            logger.warning("LLM apply call failed: %s", exc)
            return RewriteResult(
                original_source=source,
                rewritten_source=source,
                suggestion=suggestion,
                diff="",
                parse_ok=False,
                explanation=f"LLM call failed: {exc}",
            )

        rewritten = _extract_rewritten_source(raw)
        if rewritten is None or not rewritten.strip():
            return RewriteResult(
                original_source=source,
                rewritten_source=source,
                suggestion=suggestion,
                diff="",
                parse_ok=False,
                explanation="Could not extract rewritten source from LLM output",
            )

        try:
            ast.parse(rewritten)
        except SyntaxError as exc:
            return RewriteResult(
                original_source=source,
                rewritten_source=source,
                suggestion=suggestion,
                diff="",
                parse_ok=False,
                explanation=f"Rewritten source failed to parse: {exc}",
            )

        diff = _unified_diff(source, rewritten)
        return RewriteResult(
            original_source=source,
            rewritten_source=rewritten,
            suggestion=suggestion,
            diff=diff,
            parse_ok=True,
            explanation=suggestion.description,
        )

    def suggest_and_apply(
        self,
        source: str,
        max_rewrites: int = 1,
    ) -> list[RewriteResult]:
        suggestions = self.suggest(source)
        suggestions.sort(key=lambda s: s.confidence, reverse=True)
        results: list[RewriteResult] = []
        for suggestion in suggestions[:max_rewrites]:
            results.append(self.apply(source, suggestion))
        return results


__all__ = [
    "REWRITE_TYPES",
    "FormulationRewriter",
    "RewriteResult",
    "RewriteSuggestion",
]
