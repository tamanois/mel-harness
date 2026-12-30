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

import subprocess
import time
from pathlib import Path
from typing import Any

from core import processes
from core.cancel import CancelScope
from tools.execution.shell import ShellSpec, command_environment, resolve_shell

#: Grace period for draining output after a timeout kill. Bounded so a grandchild
#: that escaped the process group cannot hang the tool call forever.
_DRAIN_TIMEOUT = 5
#: Longest single wait on Windows, so a pending Ctrl+C is handled promptly.
_SIGNAL_SLICE_SECONDS = 0.5


def run_command(
    command: str,
    cwd: str | Path,
    timeout: int,
    max_output_chars: int,
    *,
    cancel: CancelScope | None = None,
    shell: str | ShellSpec = "auto",
) -> dict[str, Any]:
    """Execute ``command`` in ``cwd`` and return a structured result.

    The process is the root of an owned tree (its own session on POSIX, a kill-on-close
    Job Object on Windows), so a timeout kills the whole pipeline instead of leaving
    children running. Output captured before the
    kill is returned, so the model can diagnose a half-finished run. When ``cancel``
    is given the command's process tree is registered with it, so a run stop kills
    the command while it is still blocked here; the result then reports
    ``cancelled``. The result always has a ``status`` of ``completed``, ``timeout``,
    ``cancelled`` or ``error``; only programming errors (for example a missing shell
    binary) are reported as ``error``. The handler turns the dict into the tool
    message, so this function never raises for an expected subprocess failure.
    """
    try:
        spec = resolve_shell(shell)
        process = processes.spawn(
            spec.argv(command),
            cwd=str(cwd),
            env=command_environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except (OSError, ValueError) as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    # A stop that lands while this command runs kills its tree, which unblocks
    # communicate() just like a timeout; registration after a cancel fires at once,
    # so a stop racing the start cannot let the command escape.
    unregister = (
        cancel.register(lambda: _kill_if_alive(process)) if cancel is not None else _noop
    )
    timed_out = False
    try:
        stdout_bytes, stderr_bytes = _communicate(process, timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_group(process)
        # The tree is dead; a second communicate drains what arrived before the kill.
        stdout_bytes, stderr_bytes = _drain(process)
    finally:
        unregister()
        # Anything the command left running (a Windows descendant outliving the shell)
        # is cleaned up here; a command meant to outlive the call belongs in ``job``.
        processes.release(process)

    stdout_text = _decode(stdout_bytes)
    stderr_text = spec.scrub_stderr(_decode(stderr_bytes))
    if cancel is not None and cancel.cancelled:
        return _bounded(
            "cancelled",
            process.returncode,
            stdout_text,
            stderr_text,
            max_output_chars,
        )
    if timed_out:
        return _bounded(
            "timeout",
            None,
            stdout_text,
            stderr_text,
            max_output_chars,
            timeout_seconds=timeout,
        )

    return _bounded(
        "completed",
        process.returncode,
        stdout_text,
        stderr_text,
        max_output_chars,
    )


def _communicate(process: subprocess.Popen[bytes], timeout: float) -> tuple[bytes, bytes]:
    """``communicate(timeout)``, in short slices on Windows.

    A Windows ``communicate`` waits on reader threads with a lock wait that ignores
    Ctrl+C, so one long wait would delay the CLI's graceful-stop handler until the
    command's timeout. Retrying after ``TimeoutExpired`` loses no output.
    """
    if not processes.IS_WINDOWS:
        return process.communicate(timeout=timeout)
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        try:
            return process.communicate(timeout=max(0.0, min(_SIGNAL_SLICE_SECONDS, remaining)))
        except subprocess.TimeoutExpired:
            if remaining <= _SIGNAL_SLICE_SECONDS:
                raise


def _kill_if_alive(process: subprocess.Popen[bytes]) -> None:
    """Kill the process tree unless the process already exited (a reaped pid may be reused)."""
    if process.poll() is None:
        _kill_process_group(process)


def _noop() -> None:
    return None


def _kill_process_group(process: subprocess.Popen[bytes]) -> None:
    """Kill the command's whole tree, falling back to the shell itself."""
    processes.kill_tree(process)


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
