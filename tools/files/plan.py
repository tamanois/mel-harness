"""The planning phase's single write: create, replace or extend this run's plan file.

The planner must not be able to touch anything else in the workspace, so this tool
takes no path: the target is bound by the wiring and cannot be changed by the model.
``mode="replace"`` creates the plan when it does not exist and replaces it whole when
it does (a revision), which is why the name is ``update_plan`` but the description
says "create or replace" — the tool authors the document, it does not only patch it.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from tools.files import operations
from tools.files.paths import PathSandbox
from tools.spec import ToolSet, ToolSpec

if TYPE_CHECKING:  # pragma: no cover - typing only
    from tools.files.router import RoutedSandbox

#: ``replace`` writes the whole plan (creating it when missing); ``append`` adds a section.
MODES: tuple[str, ...] = ("replace", "append")

UPDATE_PLAN_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "update_plan",
        "description": (
            "Create or replace this run's plan file — the only file the planning phase may write. "
            "mode='replace' writes the complete plan and creates the file if it does not exist yet, "
            "so send the whole document each time you revise it; mode='append' adds a section to the "
            "end. There is no path argument: the tool always targets the plan file for this run."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "The complete Markdown plan (mode='replace') or the "
                    "section to add at the end (mode='append').",
                },
                "mode": {
                    "type": "string",
                    "enum": list(MODES),
                    "description": "'replace' creates or overwrites the plan with this text; "
                    "'append' adds it to the end.",
                    "default": "replace",
                },
            },
            "required": ["content"],
        },
    },
}


def update_plan(
    sandbox: PathSandbox | RoutedSandbox,
    plan_target: str,
    content: str,
    mode: str = "replace",
) -> dict[str, Any]:
    """Create, replace or extend the plan file; nothing outside ``plan_target`` is reachable."""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("content must be a non-empty Markdown string")
    if mode not in MODES:
        raise ValueError(f"mode must be one of: {', '.join(MODES)}")

    # ``overwrite=True`` makes a revision of the plan idempotent instead of hitting
    # "file already exists"; sandbox routing, the size cap and the atomic replace all
    # stay in ``operations.write_file``.
    written = operations.write_file(
        sandbox,
        plan_target,
        content,
        append=mode == "append",
        overwrite=True,
    )
    return {**written, "mode": mode}


def plan_tool(sandbox: PathSandbox | RoutedSandbox, plan_target: str) -> ToolSet:
    """The plan tool, bound to this run's plan file."""
    return ToolSet.of(
        ToolSpec.from_schema(UPDATE_PLAN_TOOL, partial(update_plan, sandbox, plan_target))
    )
