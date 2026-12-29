"""Computer tools backed by the Cua Driver MCP server.

Spawns an MCP server (``cua-driver mcp`` by default) and exposes a safe subset of
its tools to the model — launch apps, list windows, read window/desktop state,
click, type and scroll. Screenshots from ``get_window_state``/``get_desktop_state``
are persisted through ``sink`` and described by an injected vision handler, so the
sub-agent never sees raw image bytes.
"""

from __future__ import annotations

import atexit
import base64
import copy
import logging
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from core import processes
from core.cancel import CancelScope
from tools.mcp import McpClient
from tools.spec import ToolSet, ToolSpec

LOGGER = logging.getLogger(__name__)

#: The MCP tools whose result carries a screenshot (accessibility tree + image).
SCREENSHOT_TOOL_NAMES = ("get_window_state", "get_desktop_state")

#: Irreversible / host-file tools, refused again at call time even though the
#: sub-agent policy also drops them.
BLOCKED_TOOLS = frozenset(
    {"kill_app", "set_window_frame", "install_extension", "parse_visual_regions"}
)


@dataclass
class ComputerStats:
    """Per-delegation counters for one ``computer_use`` run."""

    screenshots: list[str] = field(default_factory=list)
    descriptions: list[str] = field(default_factory=list)

    def reset(self) -> None:
        self.screenshots.clear()
        self.descriptions.clear()


#: One MCP server per (argv, timeout, cwd) for the life of the process.
_CLIENTS: dict[tuple[tuple[str, ...], float, str | None], tuple[Any, list[dict[str, Any]]]] = {}


def computer_tools(
    command: str,
    *,
    timeout: float = 120.0,
    sink: Callable[[bytes], str] | None = None,
    cwd: str | None = None,
    cancel: CancelScope | None = None,
    _client_factory: Callable[..., Any] | None = None,
) -> ToolSet:
    """The computer tools, discovered from the Cua Driver MCP server; empty when it cannot run."""
    command = (command or "").strip()
    if not command:
        return ToolSet()
    argv, env = processes.split_command(command)
    if not argv:
        return ToolSet()
    cacheable = _client_factory is None
    if cacheable and shutil.which(argv[0]) is None:
        LOGGER.warning("computer tools unavailable: %r is not on PATH", argv[0])
        return ToolSet()
    key = (tuple(argv), timeout, cwd)
    cached = _CLIENTS.get(key) if cacheable else None
    if cached is not None:
        client, tools = cached
    else:
        kwargs: dict[str, Any] = {"timeout": timeout}
        if env:
            kwargs["env"] = env
        if cwd is not None:
            kwargs["cwd"] = cwd
        if cancel is not None:
            # A run stop kills this server rather than waiting for a blocked call.
            kwargs["cancel"] = cancel
        factory = _client_factory or McpClient
        try:
            client = factory(argv, **kwargs)
            tools = client.list_tools()
        except Exception as exc:  # noqa: BLE001 - a missing server must not fail the run
            LOGGER.warning("computer tools unavailable: %s", exc)
            return ToolSet()
        atexit.register(client.close)
        if cacheable:
            _CLIENTS[key] = (client, tools)
    return ToolSet.of(
        *[
            ToolSpec.from_schema(_schema(tool), partial(_forward, client, tool["name"], sink))
            for tool in tools
        ]
    )


def _schema(tool: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description") or "",
            "parameters": tool.get("inputSchema") or {"type": "object", "properties": {}},
        },
    }


def _forward(
    client: McpClient,
    tool_name: str,
    sink: Callable[[bytes], str] | None,
    **arguments: Any,
) -> dict[str, Any]:
    """Run one MCP tool and render its result for the model."""
    if tool_name in BLOCKED_TOOLS:
        return {"error": f"{tool_name} is disabled", "status": "failed"}
    arguments.pop("filename", None)
    try:
        result = client.call(tool_name, arguments)
    except Exception as exc:  # noqa: BLE001 - returned as a tool error, not raised
        return {"error": f"{tool_name} failed: {exc}", "status": "failed"}
    if result.get("isError"):
        return {"error": _text(result), "status": "failed"}
    output: dict[str, Any] = {"status": "ok"}
    text = _text(result)
    if text:
        output["text"] = text
    screenshots = _persist_images(result, sink)
    if screenshots:
        output["screenshots"] = screenshots
    return output


def _text(result: dict[str, Any]) -> str:
    parts = [
        str(block.get("text") or "")
        for block in result.get("content", [])
        if block.get("type") == "text"
    ]
    return "\n".join(part for part in parts if part)


def _persist_images(
    result: dict[str, Any], sink: Callable[[bytes], str] | None
) -> list[str]:
    paths: list[str] = []
    for block in result.get("content", []):
        if block.get("type") != "image":
            continue
        data = block.get("data")
        if not data or sink is None:
            continue
        try:
            paths.append(sink(base64.b64decode(data)))
        except Exception as exc:  # noqa: BLE001 - one oversized image must not drop the text
            LOGGER.warning("screenshot not persisted: %s", exc)
    return paths


def _auto_describe_handler(
    original: Callable[..., Any],
    describe_handler: Callable[..., Any],
    stats: ComputerStats | None,
    *,
    purpose: str | None = None,
    context: str = "",
    **arguments: Any,
) -> dict[str, Any]:
    """Read screen state and describe its screenshot in one call.

    Unlike the browser wrapper, the accessibility tree in ``text`` is kept: it is
    the computer agent's primary content, not server-path noise.
    """
    cleaned = str(purpose or "").strip()
    if not cleaned:
        raise ValueError(
            "get_window_state/get_desktop_state requires a non-empty purpose for the "
            "vision reviewer"
        )
    result = original(**arguments)
    shots = list(result.get("screenshots") or [])
    if result.get("status") != "ok" or not shots:
        return result
    try:
        described = describe_handler(
            paths=shots, purpose=cleaned, context=str(context or "").strip()
        )
    except Exception as exc:  # noqa: BLE001 - a tool error, not a raised failure
        result["description_error"] = f"auto-describe failed: {exc}"
        return result
    result["description"] = str(described.get("description") or "")
    if stats is not None:
        stats.descriptions.extend(shots)
    return result


def wrap_state_screenshot(
    toolset: ToolSet,
    describe_handler: Callable[..., Any],
    *,
    stats: ComputerStats | None = None,
) -> ToolSet:
    """Add a required ``purpose`` (+ optional ``context``) to the screen-read tools.

    ``get_window_state``/``get_desktop_state`` return the accessibility tree plus a
    screenshot; this folds the vision step into that call, keeping the tree.
    """
    out: list[ToolSpec] = []
    for item in toolset.specs:
        if item.name not in SCREENSHOT_TOOL_NAMES:
            out.append(item)
            continue
        schema = copy.deepcopy(item.schema)
        parameters = schema["function"].setdefault("parameters", {"type": "object"})
        parameters.setdefault("type", "object")
        properties = parameters.setdefault("properties", {})
        properties["purpose"] = {
            "type": "string",
            "description": (
                "What the vision reviewer must look for in this screenshot: visible text, "
                "layout, controls, dialogs, errors, blank areas, overlap or clipping. Be "
                "specific; do not ask for a yes/no answer."
            ),
        }
        properties["context"] = {
            "type": "string",
            "description": "Where this screen came from (app, step) and what it should show.",
        }
        required = parameters.setdefault("required", [])
        if "purpose" not in required:
            required.append("purpose")
        handler = partial(_auto_describe_handler, item.handler, describe_handler, stats)
        out.append(ToolSpec.from_schema(schema, handler))
    return ToolSet.of(*out)


#: Prompt fragment for ``computer_use``. It travels as an Agent tool fragment, so
#: a run that disables the tool never receives this text. Delegation keeps raw
#: screen state out of the executor's transcript.
COMPUTER_DELEGATION_INSTRUCTIONS = (
    "For controlling a desktop application or the machine's UI, call computer_use with the "
    "objective and the app to use. Keep each call to one app or one check, splitting larger "
    "tasks. Pass context only with facts the sub-agent cannot discover itself; it drives the "
    "desktop and returns a report with screenshot paths and evidence ids. Do not claim you "
    "saw the screen unless computer_use returned it."
)

COMPUTER_USE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "computer_use",
        "description": (
            "Delegate a desktop task to a sub-agent that drives the machine's UI through "
            "the Cua driver (launch apps, list windows, click, type, read the screen) and "
            "verifies what it sees with a vision model. Only the report and its evidence "
            "ids (screenshot paths) come back."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "objective": {
                    "type": "string",
                    "description": "What to accomplish on the desktop: the app to use and "
                    "the checks to perform (e.g. 'open the Calculator, compute 6 x 7, and "
                    "read the displayed result back').",
                },
                "context": {
                    "type": "string",
                    "description": "Optional background the caller already knows and the "
                    "sub-agent cannot discover cheaply: expected values, what the app is, "
                    "prior findings. Keep it short and relevant; not the whole conversation.",
                },
            },
            "required": ["objective"],
        },
    },
}


def _emit(
    on_event: Callable[[dict[str, Any]], None] | None, **payload: Any
) -> None:
    if on_event is None:
        return
    try:
        on_event(payload)
    except Exception as exc:  # noqa: BLE001 - an observer must never break the run
        LOGGER.warning("computer event observer failed: %s", exc)


def computer_use(
    runner: Callable[[str], Any],
    objective: str,
    context: str = "",
    *,
    stats: ComputerStats | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run the computer sub-agent on ``objective`` and return its report."""
    objective = (objective or "").strip()
    if not objective:
        raise ValueError("computer_use requires a non-empty objective")
    context = (context or "").strip()
    parts: list[str] = []
    if context:
        parts.append(f"Context:\n{context}")
    parts.append(objective)
    prompt = "\n\n".join(parts)

    if stats is not None:
        stats.reset()
    _emit(on_event, phase="start", objective=objective)
    LOGGER.info("computer delegation started objective=%r context=%s", objective, "yes" if context else "no")
    started = time.perf_counter()
    result = runner(prompt)
    elapsed = time.perf_counter() - started
    tool_calls = int(getattr(result, "tool_calls_made", 0) or 0)
    text = str(getattr(result, "text", None) or "").strip()
    error = getattr(result, "error", None)
    status = getattr(getattr(result, "status", None), "value", None)
    stop_reason = getattr(result, "stop_reason", None)
    stop = stop_reason or status or "?"
    truncated = status not in (None, "completed") or stop_reason is not None
    evidence_ids = list(stats.screenshots) if stats is not None else []
    out: dict[str, Any] = {
        "report": text,
        "status": status,
        "stop_reason": stop_reason,
        "iterations": int(getattr(result, "iterations", 0) or 0),
        "tool_calls": tool_calls,
        "truncated": truncated,
        "evidence_ids": evidence_ids,
    }
    if error:
        out["error"] = str(error)
    if truncated:
        out["hint"] = (
            f"The computer sub-agent failed: {error}"
            if error
            else "The computer sub-agent stopped before finishing; narrow the objective, "
            "raise its budget, or run a smaller check."
        )
    _emit(
        on_event,
        phase="done",
        objective=objective,
        elapsed_s=elapsed,
        tool_calls=tool_calls,
        screenshots=len(evidence_ids),
        describes=len(stats.descriptions) if stats is not None else 0,
        stop=stop,
    )
    LOGGER.info(
        "computer delegation done objective=%r tools=%d screenshots=%d describes=%d "
        "elapsed=%.1fs stop=%s",
        objective, tool_calls, len(evidence_ids),
        len(stats.descriptions) if stats is not None else 0, elapsed, stop,
    )
    return out


def computer_use_tool(
    runner: Callable[[str], Any],
    *,
    stats: ComputerStats | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> ToolSet:
    """The ``computer_use`` tool, bound to its sub-agent runner, stats and event sink."""
    return ToolSet.of(
        ToolSpec.from_schema(
            COMPUTER_USE_TOOL,
            partial(computer_use, runner, stats=stats, on_event=on_event),
        )
    )