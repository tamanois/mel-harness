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
    _client_factory: Callable[..., McpClient] = McpClient,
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
    try:
        client = _client_factory(argv, timeout=timeout)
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


def _forward(
    client: McpClient,
    name: str,
    sink: Callable[[bytes], str] | None,
    **arguments: Any,
) -> dict[str, Any]:
    """Run one MCP tool and render its result for the model."""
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
        paths.append(sink(base64.b64decode(data)))
    return paths
