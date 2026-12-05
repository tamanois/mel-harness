"""Deterministic Markdown-checklist toggling, used to keep a plan's status current.

Line-number editing is error-prone for a small model: it forgets to re-read the
file, miscounts lines, and ends up inserting a duplicate instead of replacing an
item. This tool addresses one item by its *position among checklist items*, so the
model never has to compute a line number.
"""

from __future__ import annotations

import os
import re
import tempfile
from functools import partial
from pathlib import Path
from stat import S_IMODE
from typing import Any

from tools.files.paths import MAX_READ_BYTES, MAX_WRITE_BYTES, PathSandbox
from tools.spec import ToolSet, ToolSpec

CHECKLIST_ITEM = re.compile(
    r"^(?P<indent>\s*)(?P<bullet>[-*])\s+\[(?P<mark>[ xX])\]\s*(?P<text>.*)$"
)

CHECKLIST_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "tick_checklist_item",
        "description": (
            "Mark one item of a Markdown checklist as done (or not done). Use it to keep a plan "
            "file's `- [ ]` list in sync with the work actually finished. `index` is 1-based and "
            "counts checklist items only, in file order."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Checklist file path, relative to the agent workspace",
                },
                "index": {
                    "type": "integer",
                    "description": "1-based position of the item among the file's checklist items",
                },
                "checked": {
                    "type": "boolean",
                    "description": "true ticks the item, false clears it",
                    "default": True,
                },
            },
            "required": ["path", "index"],
        },
    },
}


def checklist_tool(sandbox: PathSandbox) -> ToolSet:
    """The checklist tool, bound to the sandbox holding the plan's state file."""
    return ToolSet.of(ToolSpec.from_schema(CHECKLIST_TOOL, partial(tick_checklist_item, sandbox)))


def tick_checklist_item(
    sandbox: PathSandbox,
    path: str,
    index: int,
    checked: bool = True,
) -> dict[str, Any]:
    """Set the marker of the ``index``-th checklist item, leaving everything else untouched."""
    sandbox.require_int(index, "index", 1)
    sandbox.require_bool(checked, "checked")

    lexical, resolved = sandbox.resolve(path)
    sandbox.require_not_root(lexical, "edit")
    if not resolved.is_file():
        raise FileNotFoundError(f"checklist not found: {sandbox.relative(lexical)}")

    data = resolved.read_bytes()
    if len(data) > MAX_READ_BYTES:
        raise ValueError(
            f"checklist is too large to edit ({len(data)} bytes; limit {MAX_READ_BYTES}): "
            f"{sandbox.relative(lexical)}"
        )
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("checklist file is not valid UTF-8 text") from exc

    lines = text.splitlines(keepends=True)
    items = [number for number, line in enumerate(lines) if CHECKLIST_ITEM.match(_body(line))]
    if not items:
        raise ValueError("no Markdown checklist items (`- [ ]`) found in the file")
    if index > len(items):
        raise ValueError(f"checklist item {index} does not exist (the file has {len(items)})")

    target = items[index - 1]
    original = lines[target]
    ending = original[len(original.rstrip("\r\n")) :]
    match = CHECKLIST_ITEM.match(_body(original))
    assert match is not None  # guaranteed by the filter above

    prefix = f"{match.group('indent')}{match.group('bullet')} [{'x' if checked else ' '}]"
    item_text = match.group("text")
    lines[target] = f"{prefix} {item_text}{ending}" if item_text else f"{prefix}{ending}"

    result: dict[str, Any] = {
        "path": sandbox.relative(lexical),
        "index": index,
        "items": len(items),
        "checked": checked,
        "line": target + 1,
    }
    new_text = "".join(lines)
    if new_text == text:
        result["changed"] = False
        return result

    new_data = new_text.encode("utf-8")
    if len(new_data) > MAX_WRITE_BYTES:
        raise ValueError(f"edited checklist is too large ({len(new_data)} bytes; limit {MAX_WRITE_BYTES})")

    result["changed"] = True
    _atomic_write(resolved, new_data, resolved.stat().st_mode)
    return result


def _body(line: str) -> str:
    """The line without its line ending, so ``$`` anchors where expected."""
    return line.rstrip("\r\n")


def checklist_status(sandbox: PathSandbox, path: str) -> tuple[int, int]:
    """``(done, total)`` read from the file itself, never from the model's claims."""
    lexical, _ = sandbox.resolve(path)
    if not lexical.is_file():
        return 0, 0

    data = lexical.read_bytes()
    if len(data) > MAX_READ_BYTES:
        return 0, 0
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return 0, 0

    matches = [CHECKLIST_ITEM.match(_body(line)) for line in text.splitlines()]
    items = [match for match in matches if match is not None]
    done = sum(1 for match in items if match.group("mark").lower() == "x")
    return done, len(items)


def _atomic_write(target: Path, data: bytes, mode: int) -> None:
    """Replace ``target`` via a same-directory temp file, preserving its mode."""
    fd, temp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tick-", suffix=".tmp")
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.chmod(temp_path, S_IMODE(mode))
        os.replace(temp_path, target)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
