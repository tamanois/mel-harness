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
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from core.cancel import CancelScope

#: Shell used to interpret the command string. ``-c`` lets pipes and redirects
#: work, which is what the tool schema promises.
SHELL = "/bin/bash"

#: Grace period for draining output after a timeout kill. Bounded so a grandchild
#: that escaped the process group cannot hang the tool call forever.
_DRAIN_TIMEOUT = 5


def run_command(
    command: str,
    cwd: str | Path,
    timeout: int,
    max_output_chars: int,
    *,
    cancel: CancelScope | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Execute ``command`` in ``cwd`` and return a structured result.

    The process is started in a new session, so a timeout kills the whole process
    group instead of leaving pipeline children running. Output captured before the
    kill is returned, so the model can diagnose a half-finished run. When ``cancel``
    is given the command's process group is registered with it, so a run stop kills
    the command while it is still blocked here; the result then reports
    ``cancelled``. ``env`` overlays variables on the inherited environment (the
    task-storage and workspace root paths). The result always has a ``status`` of
    ``completed``, ``timeout``, ``cancelled`` or ``error``; only programming errors
    (for example a missing shell binary) are reported as ``error``. The handler turns
    the dict into the tool message, so this function never raises for an expected
    subprocess failure.
    """
    popen_env = {**os.environ, **env} if env else None
    try:
        process = subprocess.Popen(
            [SHELL, "-c", command],
            cwd=str(cwd),
            env=popen_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    # A stop that lands while this command runs kills its group, which unblocks
    # communicate() just like a timeout; registration after a cancel fires at once,
    # so a stop racing the start cannot let the command escape.
    unregister = (
        cancel.register(lambda: _kill_if_alive(process)) if cancel is not None else _noop
    )
    timed_out = False
    try:
        stdout_bytes, stderr_bytes = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_group(process)
        # The group is dead; a second communicate drains what arrived before the kill.
        stdout_bytes, stderr_bytes = _drain(process)
    finally:
        unregister()

    if cancel is not None and cancel.cancelled:
        return _bounded(
            "cancelled",
            process.returncode,
            _decode(stdout_bytes),
            _decode(stderr_bytes),
            max_output_chars,
        )
    if timed_out:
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


def _kill_if_alive(process: subprocess.Popen[bytes]) -> None:
    """Kill the process group unless the process already exited (a reaped pid may be reused)."""
    if process.poll() is None:
        _kill_process_group(process)


def _noop() -> None:
    return None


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
