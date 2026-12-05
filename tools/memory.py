"""One memory tool: record, supersede and read durable findings.

The store lives in :mod:`agents.memory`; this module only declares the schema and
the handler so the model can call it like any other tool.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from tools.spec import ToolSet, ToolSpec

if TYPE_CHECKING:  # pragma: no cover - typing only
    from agents.memory import MemoryStore

MEMORY_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "memory",
        "description": (
            "Record what you learned so it survives context elision and compaction. "
            "`record` appends a finding, decision or open question; `supersede` replaces an "
            "earlier record while keeping it in history; `read` returns the current working memory."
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


def memory_tool(store: "MemoryStore") -> ToolSet:
    """The memory tool, bound to one store."""
    return ToolSet.of(ToolSpec.from_schema(MEMORY_TOOL, partial(memory, store)))


def memory(
    store: "MemoryStore",
    action: str,
    kind: str = "finding",
    content: str = "",
    evidence: list[str] | None = None,
    target: str = "",
) -> dict[str, Any]:
    """Dispatch one memory action against ``store``."""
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
