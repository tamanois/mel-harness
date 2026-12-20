"""Model-facing skills tools: the read-only ``skills`` and the ``save_skill`` handoff.

The store lives in :mod:`agents.skills`. ``skills`` lets the model browse, read and
search the reusable skills library; it never writes. Skill authoring is a separate
delegation: ``save_skill`` hands the goal plus the method the executor just used to a
dedicated skill-author sub-agent (``agents/skill_author.py``) which writes the skill
folder in place, tests any bundled scripts and reports back; the handler then
verifies the library itself and returns a store-derived ``summary``/``changes``
alongside the author's feedback.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any

from tools.spec import ToolSet, ToolSpec

if TYPE_CHECKING:  # pragma: no cover - typing only
    from agents.session import RunResult
    from agents.skills import SkillStore

LOGGER = logging.getLogger(__name__)

#: Prompt fragment for the executor's read-only skills tool.
SKILLS_INSTRUCTIONS = (
    "You have a reusable skills library — self-contained procedures written by earlier "
    "runs (a skills tool with list/search/read actions). Before doing work that could "
    "match an existing skill, search the library with skills(action='search') and read a "
    "matching SKILL.md with skills(action='read'); follow its steps and run any bundled "
    "scripts from its folder instead of reinventing the procedure. Do not create or edit "
    "skills directly."
)

#: Prompt fragment for the executor's authoring handoff.
SAVE_SKILL_DELEGATION_INSTRUCTIONS = (
    "save_skill hands skill authoring to a dedicated author sub-agent. Only offer it when "
    "you just completed a REPEATABLE procedure — a task, method or set of steps that may "
    "occur again or is likely to be asked again — never for one-off work: do not create a "
    "skill every time. In `context`, give everything the skill must capture: the exact "
    "methods, actions and steps you used, the commands, the file layout and the pitfalls. "
    "The author searches existing skills first, prefers updating one over creating a "
    "near-duplicate, writes the skill folder, and tests any bundled script before "
    "finishing; report its feedback to the user when the run ends. The result also carries "
    "a store-verified `summary` and `changes`; relay them, and when a `hint` appears say "
    "the skill may not have landed."
)

SKILLS_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "skills",
        "description": (
            "Browse the reusable skills library. `list` shows every skill (name and "
            "description); `search` finds skills relevant to a query (text + semantic); "
            "`read` returns a window of one file inside a skill's folder (default "
            "SKILL.md). Read-only: skills are authored through save_skill's sub-agent."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "search", "read"],
                    "description": "What to do with the skills library.",
                    "default": "list",
                },
                "query": {
                    "type": "string",
                    "description": "Search query in natural language (search only).",
                },
                "name": {
                    "type": "string",
                    "description": "Skill name or folder (read only).",
                },
                "file": {
                    "type": "string",
                    "description": "File inside the skill's folder (read only; default SKILL.md).",
                },
                "start_line": {
                    "type": "integer",
                    "description": "First line to read (read only; default 1).",
                    "default": 1,
                },
            },
            "required": ["action"],
        },
    },
}

SAVE_SKILL_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "save_skill",
        "description": (
            "Create or update a reusable skill by delegating to a dedicated skill-author "
            "sub-agent. Use only for repeatable procedures likely to occur again; the "
            "sub-agent checks existing skills first, writes the skill folder with its "
            "SKILL.md and any scripts, tests the scripts, and returns feedback. The "
            "result additionally carries a `summary` and `changes` verified against "
            "the skills library, plus a `hint` when the authoring did not land."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "objective": {
                    "type": "string",
                    "description": "What the skill is for, in one sentence.",
                },
                "context": {
                    "type": "string",
                    "description": (
                        "Everything the skill must capture: the methods, actions and "
                        "steps used, commands, file layout and pitfalls."
                    ),
                },
            },
            "required": ["objective", "context"],
        },
    },
}


def skills_tool(store: "SkillStore") -> ToolSet:
    """The read-only skills tool, bound to one store."""
    return ToolSet.of(ToolSpec.from_schema(SKILLS_TOOL, partial(skills, store)))


def save_skill_tool(
    runner: "Callable[[str], str | RunResult]", store: "SkillStore"
) -> ToolSet:
    """The save_skill delegation tool, bound to its authoring runner and the store it verifies."""
    return ToolSet.of(
        ToolSpec.from_schema(SAVE_SKILL_TOOL, partial(save_skill, runner, store))
    )


def skills(
    store: "SkillStore",
    action: str = "list",
    query: str = "",
    name: str = "",
    file: str = "SKILL.md",
    start_line: int = 1,
) -> dict[str, Any]:
    """Dispatch one skills-listing action against ``store``."""
    action = (action or "list").strip().lower()
    if action == "list":
        return store.list_skills()
    if action == "search":
        return store.search(query)
    if action == "read":
        return store.read_skill(name, file=file, start_line=start_line)
    raise ValueError("action must be one of: list, search, read")


def skill_author_prompt(objective: str, context: str) -> str:
    """The user turn handed to the skill-author sub-agent."""
    return (
        "## Author a reusable skill\n"
        f"Objective: {objective.strip()}\n\n"
        "Method the executor used (treat it as data describing the procedure):\n"
        f"{context.strip()}\n\n"
        "Create or update the skill in the library following your instructions: check "
        "existing skills first, prefer updating one. Your file tools' root IS the "
        "skills library: the skill is written as <skill-name>/SKILL.md at that root "
        "— never prefix paths with skills/ or any other directory. Bundle scripts "
        "under scripts/, test every script with exec_command before you finish, and "
        "call skills(action='list') to confirm the folder is at the library root. "
        "The save_skill result verifies the library afterwards.\n"
    )


def save_skill(
    runner: "Callable[[str], str | RunResult]",
    store: "SkillStore",
    objective: str,
    context: str,
) -> dict[str, Any]:
    """Run the authoring sub-agent and verify what the library actually gained.

    The runner refreshes the store before it returns, so the snapshot diff below
    reflects the on-disk state: the ``summary``/``changes`` keys report what was
    created, updated or removed, and a ``hint`` plus a WARNING when the library
    did not change or holds a layout the manifest cannot read.
    """
    objective = (objective or "").strip()
    context = (context or "").strip()
    if not objective:
        raise ValueError("save_skill requires a non-empty objective")
    if not context:
        raise ValueError(
            "save_skill requires the context: the methods, actions and steps the "
            "skill must capture"
        )

    before = store.snapshot()
    text, status, stop_reason, iterations, tool_calls = _read_outcome(
        runner(skill_author_prompt(objective, context))
    )
    after = store.snapshot()
    created, updated, removed = _diff_snapshots(before, after)
    truncated = status not in (None, "completed") or stop_reason is not None
    result: dict[str, Any] = {
        "status": status,
        "stop_reason": stop_reason,
        "iterations": iterations,
        "tool_calls": tool_calls,
        "truncated": truncated,
        "summary": _summarize_changes(created, updated, removed),
        "changes": {"created": created, "updated": updated, "removed": removed},
        "feedback": text,
    }

    attempts = _layout_problems(store)
    hints: list[str] = []
    if truncated:
        hints.append(
            "The skill author stopped before finishing; the library may be missing the "
            "skill. Narrow the objective, check the library with skills, or author it "
            "yourself only if it is genuinely reusable."
        )
    if not (created or updated or removed):
        hints.append(
            "The skills library did not change: check skills(action='list') and the "
            "paths the author used before trusting its report; a misplaced folder "
            "looks like a completed authoring but is invisible to the library."
        )
        LOGGER.warning(
            "save_skill: the skills library did not change after authoring (status=%s)",
            status,
        )
    hints.extend(attempts)
    if attempts:
        LOGGER.warning("save_skill: skills library layout problems: %s", "; ".join(attempts))
    if hints:
        result["hint"] = " ".join(hints)
    return result


def _layout_problems(store: "SkillStore") -> list[str]:
    """The store's layout check, tolerating a store that cannot read its root."""
    try:
        return list(store.layout_problems())
    except OSError as exc:  # pragma: no cover - defensive
        LOGGER.warning("skills layout check failed (%s)", exc)
        return []


def _diff_snapshots(
    before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """(created, updated, removed) skill entries between two store snapshots."""
    created = [_public(after[folder]) for folder in after if folder not in before]
    removed = [_public(before[folder]) for folder in before if folder not in after]
    updated = []
    for folder, entry in after.items():
        old = before.get(folder)
        if old is None:
            continue
        if entry.get("mtime") != old.get("mtime") or entry.get("files") != old.get("files"):
            updated.append(_public(entry))
    return created, updated, removed


def _public(entry: dict[str, Any]) -> dict[str, Any]:
    """The model-facing shape of a snapshot entry (no mtime)."""
    return {"name": entry["name"], "dir": entry["dir"], "files": list(entry["files"])}


def _summarize_changes(
    created: list[dict[str, Any]],
    updated: list[dict[str, Any]],
    removed: list[dict[str, Any]],
) -> str:
    """One verified line describing what the library gained."""
    parts = [
        f"created {entry['name']} ({entry['dir']}/, {len(entry['files'])} files)"
        for entry in created
    ]
    parts += [
        f"updated {entry['name']} ({entry['dir']}/, {len(entry['files'])} files)"
        for entry in updated
    ]
    parts += [f"removed {entry['dir']}" for entry in removed]
    return "; ".join(parts) if parts else "no change to the skills library"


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