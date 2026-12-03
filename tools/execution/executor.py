"""Run one authorized shell command with a timeout and bounded output.

Execution is deliberately synchronous and unaware of authorization: the tool
handler asks first, then calls :func:`run_command`. Output is decoded with
replacement characters and truncated so a chatty command cannot exhaust memory
or the model's context. Standard input is closed, so a command that tries to
read from the terminal fails instead of blocking the run.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

#: Shell used to interpret the command string. ``-c`` lets pipes and redirects
#: work, which is what the tool schema promises.
SHELL = "/bin/bash"


def run_command(command: str, cwd: str | Path, timeout: int, max_output_chars: int) -> dict[str, Any]:
    """Execute ``command`` in ``cwd`` and return a structured result.

    The result always has a ``status`` of ``completed``, ``timeout`` or ``error``;
    only programming errors (for example a missing shell binary) are reported as
    ``error``. The handler turns the dict into the tool message, so this function
    never raises for an expected subprocess failure.
    """
    try:
        completed = subprocess.run(
            [SHELL, "-c", command],
            cwd=str(cwd),
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = _decode(getattr(exc, "stdout", b"") or b"")
        stderr = _decode(getattr(exc, "stderr", b"") or b"")
        return _bounded(
            "timeout", None, stdout, stderr, max_output_chars, timeout_seconds=timeout
        )
    except OSError as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    return _bounded(
        "completed",
        completed.returncode,
        _decode(completed.stdout),
        _decode(completed.stderr),
        max_output_chars,
    )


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
