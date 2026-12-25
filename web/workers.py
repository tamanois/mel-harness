"""Server-side handle on one ``web.worker`` subprocess: commands out, events in.

The synchronous shape follows ``tools/mcp.py`` (stdin/stdout JSON lines, a
read buffer, process-group signals for teardown). Unlike the MCP client this
handle never blocks a request on a specific reply: :meth:`AgentWorker.request`
is only used for the run kickoff, and :meth:`AgentWorker.poll` drains whatever
events the worker has emitted in a non-blocking window, so the server's event
pump can keep several workers alive on threads without deadlocking.
"""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from core.config import Settings

_REPO_ROOT = Path(__file__).resolve().parent.parent
_READ_CHUNK = 65536


class WorkerError(RuntimeError):
    """The worker could not be reached, or did not answer in time."""


def build_worker_env(settings: Settings) -> dict[str, str]:
    """The resolved configuration, exported as environment for one worker.

    The worker builds ``Settings(_cli_parse_args=[], _env_file=None)`` — it reads
    no ``.env`` — so the server hands it the *resolved* values instead: every
    Settings field uppercased (pydantic-settings matches by field name), with
    ``None`` fields removed so a stale shell variable cannot resurrect them.
    Secrets are unwrapped here and travel only through the subprocess environment.
    """
    env = dict(os.environ)
    for name, value in settings.model_dump().items():
        key = name.upper()
        if value is None:
            env.pop(key, None)
        elif isinstance(value, SecretStr):
            env[key] = value.get_secret_value()
        elif isinstance(value, bool):
            env[key] = "true" if value else "false"
        elif isinstance(value, (list, tuple, dict)):
            env[key] = json.dumps(value)
        else:
            env[key] = str(value)
    return env


class AgentWorker:
    """One ``python -m web.worker`` subprocess, with buffered event fan-out."""

    def __init__(self, proc: subprocess.Popen) -> None:
        self._proc = proc
        self._next_id = 1
        self._buffer = b""
        self._lock = threading.Lock()
        self._held_events: list[dict[str, Any]] = []
        self._responses: dict[int, dict[str, Any]] = {}

    @classmethod
    def spawn(
        cls, command: list[str] | None = None, *, env: dict[str, str] | None = None
    ) -> AgentWorker:
        """Start a worker subprocess; ``command`` overrides the default entry.

        ``env`` (usually :func:`build_worker_env`) is the worker's *entire*
        environment — without it the worker would see only what the server
        inherited, missing ``.env``/overlay-resolved configuration.
        """
        argv = list(command) if command else [sys.executable, "-m", "web.worker"]
        proc = subprocess.Popen(
            argv,
            cwd=str(_REPO_ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            # The worker logs to its file handler; stderr is crash noise.
            stderr=subprocess.DEVNULL,
            # Binary + unbuffered: this handle keeps its own buffer, so bytes
            # already read are never hidden from select() by Python buffering.
            bufsize=0,
            # Signals reach the whole tree; teardown never orphans grandchildren.
            start_new_session=True,
        )
        return cls(proc)

    # -------------------------------------------------------------------- wire

    @property
    def pid(self) -> int:
        return self._proc.pid

    @property
    def alive(self) -> bool:
        return self._proc.poll() is None

    def post(self, method: str, params: dict[str, Any] | None = None) -> int:
        """Send one command without waiting for its reply; returns its request id."""
        with self._lock:
            request_id = self._next_id
            self._next_id += 1
        self._write(
            {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}}
        )
        return request_id

    def request(
        self, method: str, params: dict[str, Any] | None = None, *, timeout: float = 30.0
    ) -> dict[str, Any]:
        """Send one command and wait for its reply; events seen meanwhile are held.

        Events observed while waiting are kept and returned by a later
        :meth:`poll` — a run can start emitting before its kickoff replies.
        """
        request_id = self.post(method, params)
        deadline = time.monotonic() + timeout
        while True:
            # Bounded read slices: the reply is picked up as soon as it lands,
            # never after the whole timeout elapses in one blocking select.
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise WorkerError(f"worker did not answer {method!r} within {timeout}s")
            self._read(min(0.5, remaining))
            with self._lock:
                response = self._responses.pop(request_id, None)
                if response is not None:
                    return response

    def poll(self, timeout: float = 0.0) -> list[dict[str, Any]]:
        """Hold-and-drain: every event line the worker has emitted so far."""
        if self.alive:
            self._read(timeout)
        with self._lock:
            events = self._held_events
            self._held_events = []
            return events

    def _write(self, payload: dict[str, Any]) -> None:
        stdin = self._proc.stdin
        if stdin is None:
            raise WorkerError("worker stdin is closed")
        try:
            stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
            stdin.flush()
        except (OSError, ValueError) as exc:
            raise WorkerError(f"worker write failed: {exc}") from exc

    def _read(self, timeout: float) -> None:
        """Read whatever stdout yields within ``timeout`` into the buffers."""
        stdout = self._proc.stdout
        if stdout is None:
            return
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            # A dead process still has its kernel pipe buffer to give: only EOF
            # (an empty read) ends the stream, never poll() on the exit status.
            ready, _, _ = select.select([stdout], [], [], max(0.0, remaining))
            if not ready:
                return
            chunk = stdout.read(_READ_CHUNK)
            if not chunk:
                self._drain_final()
                return
            if isinstance(chunk, str):  # defensive: text-mode callers/tests
                chunk = chunk.encode("utf-8")
            self._buffer += chunk
            while b"\n" in self._buffer:
                line, _, self._buffer = self._buffer.partition(b"\n")
                self._dispatch(line)

    def _drain_final(self) -> None:
        """EOF: a final unterminated line is still a message."""
        line, self._buffer = self._buffer, b""
        if line:
            self._dispatch(line)

    def _dispatch(self, line: bytes) -> None:
        try:
            message = json.loads(line.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            return
        if not isinstance(message, dict):
            return
        with self._lock:
            if message.get("method") == "event":
                params = message.get("params")
                self._held_events.append(params if isinstance(params, dict) else {})
            elif message.get("id") is not None:
                try:
                    self._responses[int(message["id"])] = message
                except (TypeError, ValueError):
                    return

    # ---------------------------------------------------------------- teardown

    def terminate(self, grace: float = 5.0) -> None:
        """SIGTERM the process group, SIGKILL after ``grace``, always close streams."""
        proc = self._proc
        if proc.poll() is None:
            if not self._signal_group(signal.SIGTERM):
                proc.terminate()
            try:
                proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                if not self._signal_group(signal.SIGKILL):
                    proc.kill()
                try:
                    proc.wait(timeout=grace)
                except subprocess.TimeoutExpired:  # pragma: no cover - kernel-level
                    pass
        for stream in (proc.stdin, proc.stdout):
            try:
                if stream is not None:
                    stream.close()
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass

    def _signal_group(self, sig: int) -> bool:
        """Signal the child's whole process group; False when it cannot be resolved."""
        try:
            os.killpg(os.getpgid(self._proc.pid), sig)
            return True
        except (AttributeError, OSError):
            return False
