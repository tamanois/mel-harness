"""Synchronous, bounded newline-delimited JSON-RPC over portable process pipes."""

from __future__ import annotations

import json
import math
import queue
import subprocess
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tools.execution.processes import close_process, spawn_process, terminate_process_tree

PROTOCOL_VERSION = "2024-11-05"
_READ_CHUNK = 65536
_MAX_FRAME = 4 * 1024 * 1024
_MAX_BACKLOG = 16


class McpError(RuntimeError):
    """The MCP server reported an error or could not be reached."""


class McpClient:
    """A synchronous stdio MCP client bound to one owned server process."""

    def __init__(self, command: Sequence[str], *, timeout: float = 120.0,
                 cwd: str | Path | None = None) -> None:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("MCP timeout must be positive")
        self._timeout = timeout
        self._next_id = 1
        self._closed = False
        self._stop = threading.Event()
        self._incoming: queue.Queue[bytes | Exception | None] = queue.Queue(_MAX_BACKLOG)
        self._outgoing: queue.Queue[tuple[bytes, threading.Event, list[Exception]] | None] = queue.Queue(1)
        self._failure: Exception | None = None
        self._proc = spawn_process(
            list(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, cwd=str(cwd) if cwd is not None else None,
            bufsize=0,
        )
        self._reader = threading.Thread(target=self._read_worker, daemon=True)
        self._writer = threading.Thread(target=self._write_worker, daemon=True)
        try:
            self._reader.start()
            self._writer.start()
            self._initialize()
        except BaseException:
            self.close()
            raise

    @property
    def alive(self) -> bool:
        return not self._closed and self._failure is None and self._proc.poll() is None

    def _enqueue(self, value: bytes | Exception | None) -> bool:
        try:
            self._incoming.put_nowait(value)
            return True
        except queue.Full:
            self._failure = McpError("MCP input backlog exceeded")
            return False

    def _read_worker(self) -> None:
        buffer = bytearray()
        try:
            assert self._proc.stdout is not None
            while not self._stop.is_set():
                chunk = self._proc.stdout.read(_READ_CHUNK)
                if not chunk:
                    if buffer:
                        raise McpError("MCP server closed with an incomplete frame")
                    self._enqueue(None)
                    return
                buffer.extend(chunk)
                while b"\n" in buffer:
                    boundary = buffer.index(b"\n")
                    if boundary > _MAX_FRAME:
                        raise McpError("MCP frame size exceeded")
                    frame = bytes(buffer[:boundary])
                    del buffer[:boundary + 1]
                    if not self._enqueue(frame):
                        return
                if len(buffer) > _MAX_FRAME:
                    raise McpError("MCP frame size exceeded")
        except Exception as exc:
            self._failure = McpError("MCP output read failed") if not isinstance(exc, McpError) else exc
            self._enqueue(self._failure)

    def _write_worker(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._outgoing.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is None:
                return
            data, done, errors = item
            try:
                assert self._proc.stdin is not None
                offset = 0
                while offset < len(data):
                    written = self._proc.stdin.write(data[offset:])
                    if written is None or written <= 0:
                        raise McpError("MCP input write failed")
                    offset += written
                self._proc.stdin.flush()
            except Exception:
                errors.append(McpError("MCP input write failed"))
            finally:
                done.set()

    def _remaining(self, deadline: float) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise McpError(f"MCP request did not finish within {self._timeout}s")
        return remaining

    def _send(self, payload: dict[str, Any], deadline: float) -> None:
        data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        if len(data) > _MAX_FRAME:
            raise McpError("MCP outgoing frame size exceeded")
        done = threading.Event()
        errors: list[Exception] = []
        try:
            self._outgoing.put((data, done, errors), timeout=self._remaining(deadline))
        except queue.Full:
            raise McpError("MCP input write timed out") from None
        if not done.wait(self._remaining(deadline)):
            raise McpError("MCP input write timed out")
        if errors:
            raise errors[0]

    def _read_response(self, request_id: int, deadline: float) -> dict[str, Any]:
        while True:
            if self._failure is not None:
                raise self._failure
            try:
                frame = self._incoming.get(timeout=self._remaining(deadline))
            except queue.Empty:
                raise McpError("MCP response timed out") from None
            if frame is None:
                raise McpError("MCP server closed its output")
            if isinstance(frame, Exception):
                raise frame
            try:
                message = json.loads(frame.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise McpError("MCP server sent invalid JSON") from None
            if not isinstance(message, dict):
                raise McpError("MCP server sent a non-object message")
            if "method" in message:
                if "id" in message:
                    self._send({"jsonrpc": "2.0", "id": message["id"], "error": {
                        "code": -32601, "message": "Client method not supported",
                    }}, deadline)
                continue
            if message.get("id") == request_id:
                return message

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if self._closed:
            raise McpError("MCP client is closed")
        deadline = time.monotonic() + self._timeout
        request_id = self._next_id
        self._next_id += 1
        try:
            self._send({"jsonrpc": "2.0", "id": request_id, "method": method,
                        "params": params}, deadline)
            return self._read_response(request_id, deadline)
        except BaseException:
            self.close()
            raise

    def _initialize(self) -> None:
        result = self._request("initialize", {
            "protocolVersion": PROTOCOL_VERSION, "capabilities": {},
            "clientInfo": {"name": "mel-harness", "version": "0.1.0"},
        })
        if "error" in result:
            raise McpError("MCP initialize failed")
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"},
                   time.monotonic() + self._timeout)

    def list_tools(self) -> list[dict[str, Any]]:
        """Discover the server's tool schemas."""
        response = self._request("tools/list", {})
        result = response.get("result")
        if "error" in response or not isinstance(result, dict):
            raise McpError("MCP tools/list failed")
        tools = result.get("tools", [])
        if not isinstance(tools, list) or any(not isinstance(tool, dict) for tool in tools):
            raise McpError("MCP tools/list returned invalid tools")
        return tools

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Run one tool without retrying an ambiguous failure."""
        response = self._request("tools/call", {"name": name, "arguments": arguments or {}})
        result = response.get("result")
        if "error" in response or not isinstance(result, dict):
            raise McpError("MCP tools/call failed")
        return result

    def close(self) -> None:
        """Close the owned process tree and release pipe workers and handles."""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        try:
            terminate_process_tree(self._proc, force=True)
        finally:
            try:
                close_process(self._proc)
            finally:
                for worker in (self._reader, self._writer):
                    if worker.ident is not None:
                        worker.join(timeout=1)
