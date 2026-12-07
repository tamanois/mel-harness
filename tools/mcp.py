"""Minimal synchronous Model Context Protocol (MCP) client over stdio.

Talks JSON-RPC 2.0 to a child process (newline-delimited messages on stdout).
Only initialize / tools/list / tools/call are implemented — enough for the
browser toolset. Deliberately no asyncio (repository rule 1).
"""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
from collections.abc import Sequence
from typing import Any

PROTOCOL_VERSION = "2024-11-05"


class McpError(RuntimeError):
    """The MCP server reported an error or could not be reached."""


class McpClient:
    """A synchronous stdio MCP client bound to one server subprocess."""

    def __init__(self, command: Sequence[str], *, timeout: float = 120.0) -> None:
        self._timeout = timeout
        self._next_id = 1
        self._proc = subprocess.Popen(
            list(command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            start_new_session=True,
        )
        self._initialize()

    def _send(self, payload: dict[str, Any]) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()

    def _read_line(self) -> str | None:
        assert self._proc.stdout is not None
        ready, _, _ = select.select([self._proc.stdout], [], [], self._timeout)
        if not ready:
            raise McpError(f"MCP server did not answer within {self._timeout}s")
        return self._proc.stdout.readline() or None

    def _read_response(self, request_id: int) -> dict[str, Any]:
        while True:
            line = self._read_line()
            if line is None:
                raise McpError("MCP server closed its output")
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if message.get("id") == request_id:
                return message

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        request_id = self._next_id
        self._next_id += 1
        self._send(
            {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        )
        return self._read_response(request_id)

    def _initialize(self) -> None:
        result = self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "mel-harness", "version": "0.1.0"},
            },
        )
        if "error" in result:
            raise McpError(f"initialize failed: {result['error']}")
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def list_tools(self) -> list[dict[str, Any]]:
        """The server's tools: ``[{"name", "description", "inputSchema"}, ...]``."""
        result = self._request("tools/list", {})
        if "error" in result:
            raise McpError(f"tools/list failed: {result['error']}")
        return result.get("result", {}).get("tools", [])

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Run one tool; returns its ``result`` (``content`` + ``isError``)."""
        result = self._request("tools/call", {"name": name, "arguments": arguments or {}})
        if "error" in result:
            raise McpError(f"tools/call {name} failed: {result['error']}")
        return result.get("result", {})

    def _signal_group(self, sig: int) -> bool:
        """Signal the child's whole process group; False when it cannot be resolved.

        The browser is a grandchild of ``npx`` -> node -> Chromium, so terminating
        only the direct child can leave browsers behind. Signalling the group (the
        child is a session leader via ``start_new_session=True``) reaps them too.
        """
        try:
            os.killpg(os.getpgid(self._proc.pid), sig)
            return True
        except (AttributeError, OSError):
            return False

    def close(self) -> None:
        """Terminate the server subprocess and every browser process it spawned."""
        if self._proc.poll() is not None:
            return
        if not self._signal_group(signal.SIGTERM):
            self._proc.terminate()
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            if not self._signal_group(signal.SIGKILL):
                self._proc.kill()
