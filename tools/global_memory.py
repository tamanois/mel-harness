"""Durable cross-run global memory tools: remember and recall.

The store lives in :mod:`agents.global_memory`. ``global_memory_remember`` lets the
model save, fix or forget durable facts; ``global_memory_recall`` retrieves the
records semantically relevant to a query. Both are separate from ``task_working_notes``
(which is scoped to one task).
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from tools.spec import ToolSet, ToolSpec

if TYPE_CHECKING:  # pragma: no cover - typing only
    from agents.global_memory import GlobalMemory

GLOBAL_MEMORY_REMEMBER_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "global_memory_remember",
        "description": (
            "Save, update or forget a durable memory that survives across runs and tasks: "
            "user preferences and habits, environment facts, reusable lessons, summaries — "
            "anything useful across many runs or a lifetime. Use sparingly, only for durable "
            "knowledge; task-scoped notes belong in task_working_notes. `save` stores a new "
            "fact (or updates a near-duplicate), `update` fixes an existing record by id, "
            "`forget` removes one."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["save", "update", "forget"],
                    "description": "What to do: save a new memory, update an existing one, or forget it.",
                    "default": "save",
                },
                "content": {
                    "type": "string",
                    "description": "The durable knowledge to remember (save/update only).",
                },
                "kind": {
                    "type": "string",
                    "description": (
                        "Optional free-text category (e.g. preference, environment, lesson, summary)."
                    ),
                },
                "record_id": {
                    "type": "string",
                    "description": "Id of the record to update or forget (update/forget only).",
                },
            },
            "required": ["action"],
        },
    },
}

GLOBAL_MEMORY_RECALL_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "global_memory_recall",
        "description": (
            "Search the durable cross-run memory for records relevant to a query. Use it when "
            "past knowledge, user preferences or environment facts could help; it returns only "
            "the most relevant excerpts."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What you want to recall, in natural language.",
                },
            },
            "required": ["query"],
        },
    },
}


def global_memory_remember_tool(store: "GlobalMemory") -> ToolSet:
    """The global memory write tool, bound to one store."""
    return ToolSet.of(
        ToolSpec.from_schema(GLOBAL_MEMORY_REMEMBER_TOOL, partial(global_memory_remember, store))
    )


def global_memory_recall_tool(store: "GlobalMemory") -> ToolSet:
    """The global memory read tool, bound to one store."""
    return ToolSet.of(
        ToolSpec.from_schema(GLOBAL_MEMORY_RECALL_TOOL, partial(global_memory_recall, store))
    )


def global_memory_remember(
    store: "GlobalMemory",
    action: str = "save",
    content: str = "",
    kind: str = "",
    record_id: str = "",
) -> dict[str, Any]:
    """Dispatch one remember action against ``store``."""
    action = (action or "save").strip().lower()
    if action == "save":
        return store.save(content, kind=kind or "note")
    if action == "update":
        return store.update(record_id, content, kind=kind)
    if action == "forget":
        return store.forget(record_id)
    raise ValueError("action must be one of: save, update, forget")


def global_memory_recall(store: "GlobalMemory", query: str) -> dict[str, Any]:
    """Return the durable records relevant to ``query``."""
    return store.recall(query)
