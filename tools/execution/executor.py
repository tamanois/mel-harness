"""Run one authorized shell command with a timeout and bounded output.

Execution is deliberately synchronous and unaware of authorization: the tool
handler asks first, then calls :func:`run_command`. The command runs in its own
process group so a timeout kills the whole pipeline, and output captured before
the kill is returned so a half-finished run can still be diagnosed. Output is
decoded with replacement characters and truncated so a chatty command cannot
exhaust memory or the model's context. Standard input is closed, so a command
that tries to read from the terminal fails instead of blocking the run.
"""

from __future__ import annotations

import codecs
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from tools.execution.processes import close_process, spawn_process, terminate_process_tree
from tools.execution.shell import ShellSpec, resolve_shell

#: Grace period for draining output after a timeout kill. Bounded so a grandchild
#: that escaped the process group cannot hang the tool call forever.
_DRAIN_TIMEOUT = 5


def run_command(
    command: str, cwd: str | Path, timeout: int, max_output_chars: int,
    shell: ShellSpec | None = None,
) -> dict[str, Any]:
    """Execute ``command`` in ``cwd`` and return a structured result.

    The process is started in a new session, so a timeout kills the whole process
    group instead of leaving pipeline children running. Output captured before the
    kill is returned, so the model can diagnose a half-finished run. The result
    always has a ``status`` of ``completed``, ``timeout`` or ``error``; only
    programming errors (for example a missing shell binary) are reported as
    ``error``. The handler turns the dict into the tool message, so this function
    never raises for an expected subprocess failure.
    """
    try:
        process = spawn_process(
            resolve_shell(shell or "auto").argv(command),
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
    except OSError as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    captures = [_Capture(max_output_chars), _Capture(max_output_chars)]
    readers = [
        threading.Thread(target=capture.read, args=(stream,), daemon=True)
        for capture, stream in zip(captures, (process.stdout, process.stderr))
    ]
    status = "completed"
    exit_code = None
    try:
        for reader in readers:
            reader.start()
        try:
            exit_code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            status = "timeout"
        terminate_process_tree(process)
        deadline = time.monotonic() + _DRAIN_TIMEOUT
        for reader in readers:
            reader.join(max(0, deadline - time.monotonic()))
        result = _bounded(
            status, exit_code, captures[0].text, captures[1].text,
            max_output_chars, timeout_seconds=timeout if status == "timeout" else None,
        )
        result["truncated"] = any(capture.truncated for capture in captures)
        return result
    finally:
        close_process(process)


class _Capture:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.text = ""
        self.truncated = False

    def read(self, stream: Any) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            while True:
                chunk = stream.read(8192)
                if not chunk:
                    self.append(decoder.decode(b"", final=True))
                    return
                self.append(decoder.decode(chunk))
        except (OSError, ValueError):
            return

    def append(self, text: str) -> None:
        remaining = max(0, self.limit - len(self.text)) if self.limit > 0 else len(text)
        self.text += text[:remaining]
        self.truncated |= len(text) > remaining


def _bounded(
    status: str,
    exit_code: int | None,
    stdout: str,
    stderr: str,
    max_output_chars: int,
    *,
    timeout_seconds: int | None = None,
) -> dict[str, Any]:
    truncated = False
    if max_output_chars > 0:
        if len(stdout) > max_output_chars:
            stdout = stdout[:max_output_chars]
            truncated = True
        if len(stderr) > max_output_chars:
            stderr = stderr[:max_output_chars]
            truncated = True

    payload: dict[str, Any] = {
        "status": status,
        "exit_code": exit_code,
        "stdout": stdout,
        "stderr": stderr,
        "truncated": truncated,
    }
    if timeout_seconds is not None:
        payload["timeout_seconds"] = timeout_seconds
    return payload
