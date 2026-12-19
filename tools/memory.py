"""Task working notes: record, supersede and read findings for this task only.

The store lives in :mod:`agents.memory`; this module only declares the schema and
the handler so the model can call it like any other tool. Durable cross-run memory
is a separate pair of tools (:mod:`tools.global_memory`).
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from tools.spec import ToolSet, ToolSpec

if TYPE_CHECKING:  # pragma: no cover - typing only
    from agents.memory import MemoryStore

TASK_WORKING_NOTES_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "task_working_notes",
        "description": (
            "Working notes for THIS task only: record findings, decisions and open questions "
            "as you work so they survive context elision and compaction. `record` appends a "
            "note; `supersede` replaces an earlier note while keeping it in history; `read` "
            "returns the current task notes. Not shared across tasks or runs — use "
            "the global memory tools for durable cross-run knowledge."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["record", "supersede", "read"],
                    "description": "What to do: record a new item, supersede an old one, or read the view.",
                },
                "kind": {
                    "type": "string",
                    "enum": ["finding", "decision", "open_question"],
                    "description": "Kind of record (record/supersede only).",
                    "default": "finding",
                },
                "content": {
                    "type": "string",
                    "description": "The knowledge to retain (record/supersede only).",
                },
                "evidence": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Evidence ids or file paths that support this record.",
                },
                "target": {
                    "type": "string",
                    "description": "Id of the record being replaced (supersede only).",
                },
            },
            "required": ["action"],
        },
    },
}


def task_working_notes_tool(store: "MemoryStore") -> ToolSet:
    """The task working notes tool, bound to one store."""
    return ToolSet.of(
        ToolSpec.from_schema(TASK_WORKING_NOTES_TOOL, partial(task_working_notes, store))
    )


def task_working_notes(
    store: "MemoryStore",
    action: str,
    kind: str = "finding",
    content: str = "",
    evidence: list[str] | None = None,
    target: str = "",
) -> dict[str, Any]:
    """Dispatch one task working notes action against ``store``."""
    action = (action or "").strip().lower()
    if action == "record":
        entry = store.record(kind, content, evidence or ())
        return {"action": "record", "id": entry["id"], "kind": entry["kind"]}
    if action == "supersede":
        entry = store.supersede(target, content, evidence or ())
        return {"action": "supersede", "id": entry["id"], "supersedes": entry["supersedes"]}
    if action == "read":
        return {"action": "read", "path": store.view_path, "view": store.read()}
    raise ValueError("action must be one of: record, supersede, read")
