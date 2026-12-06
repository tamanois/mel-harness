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

import os
import signal
import subprocess
from pathlib import Path
from typing import Any

#: Shell used to interpret the command string. ``-c`` lets pipes and redirects
#: work, which is what the tool schema promises.
SHELL = "/bin/bash"

#: Grace period for draining output after a timeout kill. Bounded so a grandchild
#: that escaped the process group cannot hang the tool call forever.
_DRAIN_TIMEOUT = 5


def run_command(command: str, cwd: str | Path, timeout: int, max_output_chars: int) -> dict[str, Any]:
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
        process = subprocess.Popen(
            [SHELL, "-c", command],
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    try:
        stdout_bytes, stderr_bytes = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_process_group(process)
        # The group is dead; a second communicate drains what arrived before the kill.
        stdout_bytes, stderr_bytes = _drain(process)
        return _bounded(
            "timeout",
            None,
            _decode(stdout_bytes),
            _decode(stderr_bytes),
            max_output_chars,
            timeout_seconds=timeout,
        )

    return _bounded(
        "completed",
        process.returncode,
        _decode(stdout_bytes),
        _decode(stderr_bytes),
        max_output_chars,
    )


def _kill_process_group(process: subprocess.Popen[bytes]) -> None:
    """SIGKILL the command's process group, falling back to the shell itself."""
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            process.kill()
        except OSError:
            pass


def _drain(process: subprocess.Popen[bytes]) -> tuple[bytes, bytes]:
    """Collect output buffered before the kill, bounded by ``_DRAIN_TIMEOUT``."""
    try:
        stdout, stderr = process.communicate(timeout=_DRAIN_TIMEOUT)
    except subprocess.TimeoutExpired:
        return b"", b""
    return stdout or b"", stderr or b""


def _decode(data: bytes | str | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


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
