"""Minimal synchronous Model Context Protocol (MCP) client over stdio.

Talks JSON-RPC 2.0 to a child process (newline-delimited messages on stdout).
Only initialize / tools/list / tools/call are implemented — enough for the
browser toolset.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from core import processes
from core.cancel import CancelScope
from core.pipes import wait_readable

PROTOCOL_VERSION = "2024-11-05"
_READ_CHUNK = 65536


class McpError(RuntimeError):
    """The MCP server reported an error or could not be reached."""


class McpClient:
    """A synchronous stdio MCP client bound to one server subprocess."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        timeout: float = 120.0,
        cwd: str | Path | None = None,
        cancel: CancelScope | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._timeout = timeout
        self._next_id = 1
        self._buffer = b""
        self._unregister: Callable[[], None] | None = None
        self._proc = processes.spawn(
            list(command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            # The server's stderr is diagnostic noise; an unread PIPE fills at
            # ~64 KiB and blocks the server.
            stderr=subprocess.DEVNULL,
            cwd=str(cwd) if cwd is not None else None,
            env={**os.environ, **env} if env else None,
            # Binary + unbuffered: this client keeps its own buffer, so bytes
            # already read are never hidden from the readiness wait by Python buffering.
            bufsize=0,
        )
        try:
            self._initialize()
        except BaseException:
            # A failed handshake must not leave the server (and its browser)
            # running with no owner.
            self.close()
            raise
        if cancel is not None:
            # A run stop kills the server (and its browser) even while a tool
            # call is blocked reading its pipe.
            self._unregister = cancel.register(self._kill_now)

    def _send(self, payload: dict[str, Any]) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
        self._proc.stdin.flush()

    def _read_line(self) -> str | None:
        deadline = time.monotonic() + self._timeout
        while b"\n" not in self._buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise McpError(f"MCP server did not answer within {self._timeout}s")
            assert self._proc.stdout is not None
            if not wait_readable(self._proc.stdout, remaining):
                raise McpError(f"MCP server did not answer within {self._timeout}s")
            chunk = self._proc.stdout.read(_READ_CHUNK)
            if not chunk:
                # EOF: a final unterminated line is still a message.
                if self._buffer:
                    line, self._buffer = self._buffer, b""
                    return line.decode("utf-8", errors="replace")
                return None
            if isinstance(chunk, str):  # defensive: text-mode callers/tests
                chunk = chunk.encode("utf-8")
            self._buffer += chunk
        line, _, self._buffer = self._buffer.partition(b"\n")
        return line.decode("utf-8", errors="replace")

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

    def _close_streams(self) -> None:
        for stream in (self._proc.stdin, self._proc.stdout):
            try:
                if stream is not None:
                    stream.close()
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass

    def _kill_now(self) -> None:
        """Kill the server's whole tree without waiting (the cancel callback).

        The browser is a grandchild of ``npx`` -> node -> Chromium, so killing only
        the direct child can leave browsers behind; the tree (process group or job
        object) reaps them too.
        """
        if self._proc.poll() is not None:
            return
        processes.kill_tree(self._proc)
        self._close_streams()

    def close(self) -> None:
        """Terminate the server subprocess and every browser process it spawned."""
        if self._unregister is not None:
            unregister, self._unregister = self._unregister, None
            unregister()
        if self._proc.poll() is None:
            processes.terminate(self._proc, grace=5, reap=5)
        processes.release(self._proc)
        self._close_streams()
