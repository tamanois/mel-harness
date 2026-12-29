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

SCREENSHOT_HINT = (
    "Inspect a screenshot with describe_image(paths=[screenshot path], purpose='...')."
)

#: The MCP tool the auto-describe wrapper replaces.
SCREENSHOT_TOOL_NAME = "browser_take_screenshot"


@dataclass
class BrowserStats:
    """Per-delegation counters for one ``browser_explore`` run.

    ``screenshots`` is filled by the screenshot sink, so the manual describe path
    counts too; ``descriptions`` is filled only by the auto-describe wrapper. The
    entry point resets both at the start of every delegation.
    """

    screenshots: list[str] = field(default_factory=list)
    descriptions: list[str] = field(default_factory=list)

    def reset(self) -> None:
        self.screenshots.clear()
        self.descriptions.clear()

#: One MCP server per (command, timeout, cwd) for the life of the process: starting
#: it is expensive, and a run builds its agent once. Tests inject ``_client_factory``
#: and therefore never touch this cache.
_CLIENTS: dict[tuple[tuple[str, ...], float, str | None], tuple[Any, list[dict[str, Any]]]] = {}


def browser_tools(
    command: str,
    *,
    headless: bool = True,
    timeout: float = 120.0,
    sink: Callable[[bytes], str] | None = None,
    cwd: str | None = None,
    cancel: CancelScope | None = None,
    _client_factory: Callable[..., Any] | None = None,
) -> ToolSet:
    """The browser tools, discovered from an MCP server; empty when it cannot run.

    ``sink`` receives each screenshot's PNG bytes and returns its logical path;
    when ``None``, screenshots are discarded. A blank command, a launcher that is
    not on ``PATH`` and a server that cannot start all degrade to an empty toolset
    (logged at WARNING) rather than failing the run.

    The server is started at most once per process for a given command, timeout and
    working directory, so building a second agent reuses it. Tests inject
    ``_client_factory``, which bypasses both the ``PATH`` check and the cache.
    """
    command = (command or "").strip()
    if not command:
        return ToolSet()

    argv, env = processes.split_command(command)
    if not argv:
        return ToolSet()
    if headless:
        argv.append("--headless")
    cacheable = _client_factory is None
    if cacheable and shutil.which(argv[0]) is None:
        LOGGER.warning("browser tools unavailable: %r is not on PATH", argv[0])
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
            # The server resolves relative output paths against its cwd; keep them
            # inside the agent workspace instead of the repository root.
            kwargs["cwd"] = cwd
        if cancel is not None:
            # A run stop kills this server (and its browser) rather than waiting
            # for a blocked MCP call to return.
            kwargs["cancel"] = cancel
        factory = _client_factory or McpClient
        try:
            client = factory(argv, **kwargs)
            tools = client.list_tools()
        except Exception as exc:  # noqa: BLE001 - a missing server must not fail the run
            LOGGER.warning("browser tools unavailable: %s", exc)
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
#: exfiltrate anything the harness user can read. The browser sub-agent policy
#: drops them, and they are refused again here before the server is called.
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


def _auto_describe_handler(
    original: Callable[..., Any],
    describe_handler: Callable[..., Any],
    stats: BrowserStats | None,
    *,
    purpose: str | None = None,
    context: str = "",
    **arguments: Any,
) -> dict[str, Any]:
    """Screenshot and describe it in one call: the model no longer picks the vision step.

    ``purpose``/``context`` are model-supplied but do not belong to the MCP tool, so
    they are consumed here exactly like ``filename`` in :func:`_forward`. The raw
    ``.playwright-mcp`` text path and the now-obsolete describe hint are dropped so the
    model only sees the persisted evidence path and the description. A vision failure
    is reported as ``description_error`` instead of losing the screenshot.
    """
    cleaned = str(purpose or "").strip()
    if not cleaned:
        raise ValueError(
            "browser_take_screenshot requires a non-empty purpose for the vision reviewer"
        )
    result = original(**arguments)
    result.pop("text", None)
    result.pop("hint", None)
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


def wrap_screenshot(
    toolset: ToolSet,
    describe_handler: Callable[..., Any],
    *,
    stats: BrowserStats | None = None,
) -> ToolSet:
    """Replace ``browser_take_screenshot`` with a self-describing wrapper tool.

    The new schema keeps every original parameter and adds a required ``purpose`` and
    an optional ``context`` for the vision reviewer. The handler persists the
    screenshot, calls ``describe_handler`` with those fields, and returns the evidence
    path plus the description. ``describe_handler`` is injected, so this module never
    imports the vision wiring.
    """
    spec = next(
        (item for item in toolset.specs if item.name == SCREENSHOT_TOOL_NAME), None
    )
    if spec is None:
        return toolset

    schema = copy.deepcopy(spec.schema)
    parameters = schema["function"].setdefault("parameters", {"type": "object"})
    parameters.setdefault("type", "object")
    properties = parameters.setdefault("properties", {})
    properties["purpose"] = {
        "type": "string",
        "description": (
            "What the vision reviewer must look for in this screenshot: visible text, "
            "layout, styling, images, controls, error banners, blank areas, overlap or "
            "clipping. Be specific; do not ask for a yes/no answer."
        ),
    }
    properties["context"] = {
        "type": "string",
        "description": (
            "Where this screenshot comes from (URL, page, step) and what it should "
            "show, so the vision model can focus."
        ),
    }
    required = parameters.setdefault("required", [])
    if "purpose" not in required:
        required.append("purpose")

    handler = partial(_auto_describe_handler, spec.handler, describe_handler, stats)
    replacement = ToolSpec.from_schema(schema, handler)
    return ToolSet.of(
        *(replacement if item.name == SCREENSHOT_TOOL_NAME else item for item in toolset.specs)
    )


#: Prompt fragment for ``browser_explore``. It travels as an Agent tool fragment,
#: so a run that disables the tool never receives this text. Exploration is
#: delegated so raw snapshots and screenshots never enter the executor's transcript.
BROWSER_DELEGATION_INSTRUCTIONS = (
    "For browsing, testing or verifying a website or UI, call browser_explore with the "
    "objective and starting URL. Keep each call to one page or one check, splitting larger "
    "tasks into several calls. Pass context only with facts the sub-agent cannot discover "
    "itself; it drives a real browser and returns a report with screenshot paths and "
    "evidence ids. Do not claim visual verification from a fetch or accessibility snapshot "
    "alone."
)

BROWSER_EXPLORE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "browser_explore",
        "description": (
            "Delegate a browser exploration to a sub-agent that drives a real browser "
            "(navigate, click, fill, screenshot) and verifies what it sees with a vision "
            "model. Use it to test or verify a site or UI; only the report and its evidence "
            "ids (screenshot paths) come back."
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


def _emit(
    on_event: Callable[[dict[str, Any]], None] | None, **payload: Any
) -> None:
    """Notify the console observer, if any; a raising observer never breaks the run."""
    if on_event is None:
        return
    try:
        on_event(payload)
    except Exception as exc:  # noqa: BLE001 - an observer must never break the run
        LOGGER.warning("browser event observer failed: %s", exc)


def browser_explore(
    runner: Callable[[str], Any],
    objective: str,
    url: str = "",
    context: str = "",
    *,
    stats: BrowserStats | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run the browser sub-agent on ``objective`` and return its report.

    ``on_event`` receives ``{"phase": "start"|"done", ...}`` so the CLI can show the
    delegation on the console; the library never prints on its own.
    """
    objective = (objective or "").strip()
    if not objective:
        raise ValueError("browser_explore requires a non-empty objective")
    url = (url or "").strip()
    context = (context or "").strip()
    parts: list[str] = []
    if context:
        parts.append(f"Context:\n{context}")
    if url:
        parts.append(f"Start at {url}")
    parts.append(objective)
    prompt = "\n\n".join(parts)

    # This is the delegation boundary: reset the counters so a reused stats object
    # never reports another delegation's screenshots.
    if stats is not None:
        stats.reset()
    _emit(on_event, phase="start", objective=objective, url=url)
    LOGGER.info(
        "browser delegation started objective=%r url=%r context=%s",
        objective,
        url,
        "yes" if context else "no",
    )
    started = time.perf_counter()
    result = runner(prompt)  # a RunResult from the sub-agent session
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
            f"The browser sub-agent failed: {error}"
            if error
            else "The browser sub-agent stopped before finishing; narrow the objective, "
            "raise its budget, or run a smaller check."
        )
    _emit(
        on_event,
        phase="done",
        objective=objective,
        url=url,
        elapsed_s=elapsed,
        tool_calls=tool_calls,
        screenshots=len(evidence_ids),
        describes=len(stats.descriptions) if stats is not None else 0,
        stop=stop,
    )
    LOGGER.info(
        "browser delegation done objective=%r url=%r tools=%d screenshots=%d "
        "describes=%d elapsed=%.1fs stop=%s",
        objective,
        url,
        tool_calls,
        len(evidence_ids),
        len(stats.descriptions) if stats is not None else 0,
        elapsed,
        stop,
    )
    return out


def browser_explore_tool(
    runner: Callable[[str], Any],
    *,
    stats: BrowserStats | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> ToolSet:
    """The ``browser_explore`` tool, bound to its sub-agent runner, stats and event sink."""
    return ToolSet.of(
        ToolSpec.from_schema(
            BROWSER_EXPLORE_TOOL,
            partial(browser_explore, runner, stats=stats, on_event=on_event),
        )
    )
