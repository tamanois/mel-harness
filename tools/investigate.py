"""Delegated investigation: a focused, read-only sub-agent whose findings persist.

The parent model decides *when* to delegate and *what* to ask. The runtime runs a
nested agent with an isolated context, then stores the structured findings in the
memory store, so relevance stays a model decision and persistence a runtime
guarantee.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

from tools.spec import ToolSet, ToolSpec

if TYPE_CHECKING:  # pragma: no cover - typing only
    from agents.memory import MemoryStore
    from agents.session import RunResult

INVESTIGATE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "investigate",
        "description": (
            "Delegate a focused investigation to a read-only sub-agent with its own context. "
            "Use it for a large source or a narrow question; only the findings come back. "
            "Findings are saved to working memory automatically."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "objective": {
                    "type": "string",
                    "description": "What the sub-agent must determine or extract.",
                },
                "sources": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Workspace paths or URLs the investigation should read.",
                },
            },
            "required": ["objective"],
        },
    },
}

_HEADING = re.compile(r"^#{1,6}\s*(?P<title>.+?)\s*$")
_BULLET = re.compile(r"^\s*[-*]\s+(?P<text>.+?)\s*$")


def investigate_tool(
    runner: Callable[[str], "str | RunResult"], store: "MemoryStore"
) -> ToolSet:
    """The investigate tool, bound to its runner and the memory store findings land in."""
    return ToolSet.of(ToolSpec.from_schema(INVESTIGATE_TOOL, partial(investigate, runner, store)))


def investigate(
    runner: Callable[[str], "str | RunResult"],
    store: "MemoryStore",
    objective: str,
    sources: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run ``runner`` on the objective, parse its answer, and persist the findings.

    ``runner`` may return a plain answer string or a :class:`RunResult`; the latter
    lets a sub-agent that hit a guard report `stop_reason`/`truncated` instead of
    looking like an empty success.
    """
    objective = (objective or "").strip()
    if not objective:
        raise ValueError("investigate requires a non-empty objective")

    references = [str(item).strip() for item in sources or () if str(item).strip()]
    prompt = objective
    if references:
        prompt = f"{objective}\n\nSources:\n" + "\n".join(f"- {item}" for item in references)

    answer, status, stop_reason, iterations, tool_calls = _read_outcome(runner(prompt))
    findings, questions = _parse(answer)

    finding_ids = [
        store.record("finding", text, evidence=references)["id"] for text in findings
    ]
    question_ids = [
        store.record("open_question", text, evidence=references)["id"] for text in questions
    ]
    truncated = status not in (None, "completed") or stop_reason is not None
    result: dict[str, Any] = {
        "answer": answer,
        "findings": finding_ids,
        "unresolved_questions": question_ids,
        "chars": len(answer),
        "status": status,
        "stop_reason": stop_reason,
        "iterations": iterations,
        "tool_calls": tool_calls,
        "truncated": truncated,
    }
    if truncated:
        result["hint"] = (
            "The investigation stopped before answering; narrow the objective, raise its "
            "budget, or research directly."
        )
    return result


def _read_outcome(raw: Any) -> tuple[str, str | None, str | None, int, int]:
    """Pull text and stop metadata from a plain string or a ``RunResult``."""
    if isinstance(raw, str):
        return raw, None, None, 0, 0

    text = getattr(raw, "text", None)
    status = getattr(raw, "status", None)
    status_value = getattr(status, "value", status)
    stop_reason = getattr(raw, "stop_reason", None)
    iterations = int(getattr(raw, "iterations", 0) or 0)
    tool_calls = int(getattr(raw, "tool_calls_made", 0) or 0)
    return (
        str(text or ""),
        str(status_value) if status_value is not None else None,
        str(stop_reason) if stop_reason else None,
        iterations,
        tool_calls,
    )


def _parse(text: str) -> tuple[list[str], list[str]]:
    """Leniently split a free-text answer into findings and open questions."""
    findings: list[str] = []
    questions: list[str] = []
    current: list[str] | None = None
    for line in text.splitlines():
        heading = _HEADING.match(line)
        if heading:
            title = heading.group("title").lower()
            if "finding" in title or "result" in title:
                current = findings
            elif "question" in title or "unresolved" in title or "unknown" in title:
                current = questions
            else:
                current = None
            continue
        bullet = _BULLET.match(line)
        if bullet and current is not None:
            current.append(bullet.group("text"))

    if not findings and not questions and text.strip():
        findings = [text.strip()]
    return findings, questions
