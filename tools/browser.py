"""Browser tools backed by a Playwright MCP server.

Spawns an MCP server (``@playwright/mcp`` by default) and exposes every tool it
declares — navigate, snapshot, click, type, screenshot and the rest — to the
model. The model drives the browser freely; nothing here decides which tool it
should use. Screenshot results are persisted through ``sink`` so the model can
inspect them with ``describe_image``.
"""

from __future__ import annotations

import atexit
import base64
import logging
import shlex
from collections.abc import Callable
from functools import partial
from typing import Any

from tools.mcp import McpClient
from tools.spec import ToolSet, ToolSpec

LOGGER = logging.getLogger(__name__)

SCREENSHOT_HINT = (
    "Inspect a screenshot with describe_image(paths=[screenshot path], purpose='...')."
)


def browser_tools(
    command: str,
    *,
    headless: bool = True,
    timeout: float = 120.0,
    sink: Callable[[bytes], str] | None = None,
    cwd: str | None = None,
    _client_factory: Callable[..., Any] = McpClient,
) -> ToolSet:
    """The browser tools, discovered from an MCP server; empty when ``command`` is blank.

    ``sink`` receives each screenshot's PNG bytes and returns its logical path;
    when ``None``, screenshots are discarded. A server that cannot start degrades
    to an empty toolset (logged at WARNING) rather than failing the run.
    """
    command = (command or "").strip()
    if not command:
        return ToolSet()

    argv = shlex.split(command)
    if headless:
        argv.append("--headless")
    kwargs: dict[str, Any] = {"timeout": timeout}
    if cwd is not None:
        # The server resolves relative output paths against its cwd; keep them
        # inside the agent workspace instead of the repository root.
        kwargs["cwd"] = cwd
    try:
        client = _client_factory(argv, **kwargs)
        tools = client.list_tools()
    except Exception as exc:  # noqa: BLE001 - a missing server must not fail the run
        LOGGER.warning("browser tools unavailable: %s", exc)
        return ToolSet()

    atexit.register(client.close)
    return ToolSet.of(
        *[
            ToolSpec.from_schema(_schema(tool), partial(_forward, client, tool["name"], sink))
            for tool in tools
        ]
    )


def _schema(tool: dict[str, Any]) -> dict[str, Any]:
    """An OpenAI function-calling schema for one MCP tool."""
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description") or "",
            "parameters": tool.get("inputSchema") or {"type": "object", "properties": {}},
        },
    }


#: Tools that read arbitrary host files (absolute paths) and would let a page
#: exfiltrate anything the harness user can read. They are never offered.
BLOCKED_TOOLS = frozenset({"browser_file_upload", "browser_drop"})


def _forward(
    client: McpClient,
    name: str,
    sink: Callable[[bytes], str] | None,
    **arguments: Any,
) -> dict[str, Any]:
    """Run one MCP tool and render its result for the model."""
    if name in BLOCKED_TOOLS:
        return {
            "error": f"{name} is disabled: it reads arbitrary host files",
            "status": "failed",
        }
    # Several MCP tools accept a ``filename`` that writes relative to the server
    # workspace (and some accept absolute paths). The harness never needs it:
    # text comes back in the response and screenshots go through ``sink``.
    arguments.pop("filename", None)
    try:
        result = client.call(name, arguments)
    except Exception as exc:  # noqa: BLE001 - returned as a tool error, not raised
        return {"error": f"{name} failed: {exc}", "status": "failed"}

    if result.get("isError"):
        return {"error": _text(result), "status": "failed"}

    output: dict[str, Any] = {"status": "ok"}
    text = _text(result)
    if text:
        output["text"] = text
    screenshots = _persist_images(result, sink)
    if screenshots:
        output["screenshots"] = screenshots
        output["hint"] = SCREENSHOT_HINT
    return output


def _text(result: dict[str, Any]) -> str:
    """Join the text content blocks of an MCP result."""
    parts = [
        str(block.get("text") or "")
        for block in result.get("content", [])
        if block.get("type") == "text"
    ]
    return "\n".join(part for part in parts if part)


def _persist_images(
    result: dict[str, Any], sink: Callable[[bytes], str] | None
) -> list[str]:
    """Persist image content blocks through ``sink``; returns their logical paths."""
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


BROWSER_EXPLORE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "browser_explore",
        "description": (
            "Delegate a browser exploration to a sub-agent that drives a real browser "
            "(navigate, click, fill, screenshot) and verifies what it sees with a vision "
            "model. Use it to test or verify a site or UI. Only the report and "
            "screenshot paths come back, so the caller's context stays small."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "objective": {
                    "type": "string",
                    "description": "What to verify or extract, including the checks to perform.",
                },
                "url": {
                    "type": "string",
                    "description": "Optional starting URL to open before the exploration.",
                },
                "context": {
                    "type": "string",
                    "description": (
                        "Optional background the caller already knows and the sub-agent "
                        "cannot discover cheaply: prior findings, expected values, what the "
                        "app is. Keep it short and relevant; not the whole conversation."
                    ),
                },
            },
            "required": ["objective"],
        },
    },
}


def browser_explore(
    runner: Callable[[str], Any],
    objective: str,
    url: str = "",
    context: str = "",
    *,
    _max_chars: int | None = None,
) -> dict[str, Any]:
    """Run the browser sub-agent on ``objective`` and return its report."""
    objective = (objective or "").strip()
    if not objective:
        raise ValueError("browser_explore requires a non-empty objective")
    parts: list[str] = []
    if (context or "").strip():
        parts.append(f"Context:\n{context.strip()}")
    if (url or "").strip():
        parts.append(f"Start at {url.strip()}")
    parts.append(objective)
    prompt = "\n\n".join(parts)

    result = runner(prompt)  # a RunResult from the sub-agent session
    text = str(getattr(result, "text", None) or "").strip()
    clipped = _max_chars is not None and len(text) > _max_chars
    if clipped:
        text = text[:_max_chars]
    error = getattr(result, "error", None)
    status = getattr(getattr(result, "status", None), "value", None)
    stop_reason = getattr(result, "stop_reason", None)
    truncated = status not in (None, "completed") or stop_reason is not None or clipped
    out: dict[str, Any] = {
        "report": text,
        "status": status,
        "stop_reason": stop_reason,
        "iterations": int(getattr(result, "iterations", 0) or 0),
        "tool_calls": int(getattr(result, "tool_calls_made", 0) or 0),
        "truncated": truncated,
    }
    if error:
        out["error"] = str(error)
    if truncated:
        out["hint"] = (
            f"The browser sub-agent failed: {error}"
            if error
            else "The browser sub-agent stopped before finishing; narrow the objective, "
            "raise its budget, or run a smaller check."
        )
    return out


def browser_explore_tool(runner: Callable[[str], Any]) -> ToolSet:
    """The ``browser_explore`` tool, bound to its sub-agent runner."""
    return ToolSet.of(
        ToolSpec.from_schema(BROWSER_EXPLORE_TOOL, partial(browser_explore, runner))
    )
