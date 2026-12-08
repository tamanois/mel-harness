"""Deterministic Markdown-checklist toggling, used to keep a plan's status current.

Line-number editing is error-prone for a small model: it forgets to re-read the
file, miscounts lines, and ends up inserting a duplicate instead of replacing an
item. These tools address an item by its *position among checklist items*, so the
model never has to compute a line number, and they are bound to this run's state
file, so there is no path for it to retype or mistype.
"""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Iterable, Sequence
from functools import partial
from pathlib import Path
from stat import S_IMODE
from typing import TYPE_CHECKING, Any

from tools.files.paths import MAX_READ_BYTES, MAX_WRITE_BYTES, PathSandbox
from tools.spec import ToolSet, ToolSpec

if TYPE_CHECKING:  # pragma: no cover - typing only
    from tools.files.router import RoutedSandbox

CHECKLIST_ITEM = re.compile(
    r"^(?P<indent>\s*)(?P<bullet>[-*])\s+\[(?P<mark>[ xX])\]\s*(?P<text>.*)$"
)

CHECKLIST_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "tick_checklist_item",
        "description": (
            "Mark one or more items of this run's plan checklist as done (or not done). The "
            "checklist file is bound to the run, so there is no path argument. Give `index` for a "
            "single item or `indexes` for several; a batch is written in one call. `index` and "
            "`indexes` are 1-based positions of the Nth Markdown checklist item (lines starting "
            "with `- [ ]` or `- [x]`) in the state file; they are not file line numbers. The "
            "result reports how many items remain and which item is next."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "index": {
                    "type": "integer",
                    "description": "1-based position of the one item to mark",
                },
                "indexes": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "1-based positions to mark in one call (one write)",
                },
                "checked": {
                    "type": "boolean",
                    "description": "true ticks the items, false clears them",
                    "default": True,
                },
            },
        },
    },
}

CHECKLIST_STATUS_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "checklist_status",
        "description": (
            "Report progress against this run's plan checklist: every step with its 1-based "
            "position among the Markdown checklist items (`- [ ]`/`- [x]`), not its file line "
            "number, and whether it is ticked, how many remain, and which is next. The checklist "
            "file is bound to the run."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
}


def checklist_tool(sandbox: PathSandbox | RoutedSandbox, state_target: str) -> ToolSet:
    """Both checklist tools, bound to this run's state file so neither takes a path."""
    return ToolSet.of(
        ToolSpec.from_schema(
            CHECKLIST_TOOL, partial(tick_checklist_item, sandbox, state_target)
        ),
        ToolSpec.from_schema(
            CHECKLIST_STATUS_TOOL, partial(checklist_progress, sandbox, state_target)
        ),
    )


def tick_checklist_item(
    sandbox: PathSandbox | RoutedSandbox,
    path: str,
    index: int | None = None,
    checked: bool = True,
    indexes: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Set the marker of one or more checklist items, leaving everything else untouched."""
    sandbox.require_bool(checked, "checked")
    positions = _positions(index, indexes)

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
    for position in positions:
        if position > len(items):
            raise ValueError(
                f"checklist item {position} does not exist (the file has {len(items)})"
            )

    targets = [items[position - 1] for position in positions]
    for target in targets:
        original = lines[target]
        ending = original[len(original.rstrip("\r\n")) :]
        match = CHECKLIST_ITEM.match(_body(original))
        assert match is not None  # guaranteed by the filter above

        prefix = f"{match.group('indent')}{match.group('bullet')} [{'x' if checked else ' '}]"
        item_text = match.group("text")
        lines[target] = f"{prefix} {item_text}{ending}" if item_text else f"{prefix}{ending}"

    result: dict[str, Any] = {
        "path": sandbox.relative(lexical),
        "indexes": positions,
        "items": len(items),
        "checked": checked,
        "lines": [target + 1 for target in targets],
    }
    if len(positions) == 1:
        result["index"] = positions[0]
        result["line"] = targets[0] + 1
    new_text = "".join(lines)
    result["changed"] = new_text != text
    # Report the state the file is in now, so a tick also tells the model what is left.
    result.update(_progress(_parse_items(lines)))
    if not result["changed"]:
        return result

    new_data = new_text.encode("utf-8")
    if len(new_data) > MAX_WRITE_BYTES:
        raise ValueError(f"edited checklist is too large ({len(new_data)} bytes; limit {MAX_WRITE_BYTES})")

    _atomic_write(resolved, new_data, resolved.stat().st_mode)
    return result


def _positions(index: int | None, indexes: Sequence[int] | None) -> list[int]:
    """The 1-based positions to mark: exactly one of ``index``/``indexes``, deduplicated."""
    if (index is None) == (indexes is None):
        raise ValueError("give either `index` or `indexes`, not both")
    if index is not None:
        return [_position(index)]
    if isinstance(indexes, (str, bytes)) or not isinstance(indexes, Sequence):
        raise ValueError("indexes must be a list of integers")
    if not indexes:
        raise ValueError("indexes must contain at least one position")
    return [*dict.fromkeys(_position(position) for position in indexes)]


def _position(value: Any) -> int:
    """One 1-based checklist position, rejecting booleans and non-integers."""
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("checklist positions are 1-based integers")
    return value


def _body(line: str) -> str:
    """The line without its line ending, so ``$`` anchors where expected."""
    return line.rstrip("\r\n")


def _parse_items(lines: Iterable[str]) -> list[tuple[bool, str]]:
    """``(checked, text)`` for each checklist item, in file order, with the one regex."""
    parsed: list[tuple[bool, str]] = []
    for line in lines:
        match = CHECKLIST_ITEM.match(_body(line))
        if match is not None:
            parsed.append((match.group("mark").lower() == "x", match.group("text").strip()))
    return parsed


def _progress(items: list[tuple[bool, str]]) -> dict[str, Any]:
    """``remaining`` plus the position and text of the first open item, if any."""
    checked = sum(1 for done, _ in items if done)
    payload: dict[str, Any] = {"remaining": len(items) - checked}
    for position, (done, step) in enumerate(items, start=1):
        if not done:
            payload["next_index"] = position
            payload["next_text"] = step
            break
    return payload


def checklist_text(sandbox: PathSandbox | RoutedSandbox, path: str) -> str | None:
    """The checklist file's text, or ``None`` when it is missing, too large or not UTF-8."""
    lexical, _ = sandbox.resolve(path)
    if not lexical.is_file():
        return None

    data = lexical.read_bytes()
    if len(data) > MAX_READ_BYTES:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def checklist_items(
    sandbox: PathSandbox | RoutedSandbox, path: str
) -> list[tuple[bool, str]]:
    """Every checklist item as ``(checked, text)``; empty when the file is unusable."""
    text = checklist_text(sandbox, path)
    return [] if text is None else _parse_items(text.splitlines())


def checklist_progress(sandbox: PathSandbox | RoutedSandbox, path: str) -> dict[str, Any]:
    """Progress for this run's checklist: counts, every step, and the next open item."""
    items = checklist_items(sandbox, path)
    lexical, _ = sandbox.resolve(path)
    payload: dict[str, Any] = {
        "path": sandbox.relative(lexical),
        "items": len(items),
        "checked": sum(1 for done, _ in items if done),
        "complete": bool(items) and all(done for done, _ in items),
        "steps": [
            {"index": position, "checked": done, "text": text}
            for position, (done, text) in enumerate(items, start=1)
        ],
    }
    payload.update(_progress(items))
    return payload


def checklist_status(sandbox: PathSandbox | RoutedSandbox, path: str) -> tuple[int, int]:
    """``(done, total)`` read from the file itself, never from the model's claims."""
    items = checklist_items(sandbox, path)
    return sum(1 for done, _ in items if done), len(items)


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
