"""The model-facing ``exec_command`` tool: schema, validation and handler."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from core.cancel import CancelScope
from tools.execution.authorization import CommandReviewer, Decision, Prompter, authorize
from tools.execution.executor import run_command
from tools.execution.shell import ShellSpec
from tools.files.paths import PathSandbox

EXEC_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exec_command",
        "description": (
            "Run a shell command in the shared workspace and wait for it to finish. Use only "
            "for quick commands (checks, listings, short scripts, short compiles); for servers "
            "or long-running commands use the job tool — exec_command blocks and loses output. "
            "The command is subject to authorization: it may run, ask the user, or be rejected. "
            "Always give a short purpose; a denied command is a decision, not an error — do not "
            "retry it or achieve the same effect another way."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to execute (interpreted by the platform shell).",
                },
                "purpose": {
                    "type": "string",
                    "description": "Why this command is necessary to accomplish the goal.",
                },
                "cwd": {
                    "type": "string",
                    "description": "Working directory relative to the shared workspace root.",
                    "default": ".",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Maximum seconds before the command is killed; "
                    "omit to use the configured default.",
                },
            },
            "required": ["command", "purpose"],
        },
    },
}


def exec_command(
    command: str,
    purpose: str,
    cwd: str = ".",
    timeout: int | None = None,
    *,
    _mode: str,
    _sandbox: PathSandbox,
    _default_timeout: int,
    _approval_timeout: int,
    _max_output_chars: int,
    _command_reviewer: CommandReviewer | None = None,
    _prompt: Prompter | None = None,
    _narration: Callable[[], str] | None = None,
    _cancel: CancelScope | None = None,
    _shell: ShellSpec | None = None,
) -> dict[str, Any]:
    """Authorize and (when allowed) execute one command.

    The wiring-only arguments are bound by :func:`tools.execution.exec_tools`
    with ``partial``; the model only supplies the declared schema properties.
    ``_narration`` is the assistant's message for this turn: it is attached to the
    request so the approval prompt shows the model's own words next to the command.
    ``_cancel`` is the run's cancel scope: a stop kills the running command tree
    while it is blocked and reports ``cancelled``. ``_shell`` is the resolved shell
    (the platform default when unset); the command reviewer is told which dialect it
    is judging.
    """
    request = validate_request(command, purpose, cwd, timeout, _sandbox, _default_timeout)
    if _shell is not None:
        request.update(shell_request_fields(_shell))
    narration = (_narration() if _narration is not None else "").strip()
    if narration:
        request["narration"] = narration
    decision = authorize(
        request,
        _mode,
        command_reviewer=_command_reviewer,
        prompt=_prompt,
        approval_timeout=_approval_timeout,
    )
    if not decision.approved:
        return rejected(request, decision)

    result = run_command(
        request["command"],
        request["cwd_path"],
        request["timeout"],
        _max_output_chars,
        cancel=_cancel,
        shell=_shell if _shell is not None else "auto",
    )
    return {
        **result,
        "command": request["command"],
        "cwd": request["cwd"],
        "purpose": request["purpose"],
    }


def shell_request_fields(shell: ShellSpec) -> dict[str, str]:
    """The request keys that name the shell, for the reviewer prompt."""
    return {"shell": shell.name or shell.executable, "shell_dialect": shell.dialect}


def validate_request(
    command: str,
    purpose: str,
    cwd: str,
    timeout: int | None,
    sandbox: PathSandbox,
    default_timeout: int,
) -> dict[str, Any]:
    if not isinstance(command, str) or not command.strip():
        raise ValueError("command must be a non-empty string")
    if "\x00" in command:
        raise ValueError("command must not contain NUL bytes")
    if not isinstance(purpose, str) or not purpose.strip():
        raise ValueError("purpose must be a non-empty string")
    if not isinstance(cwd, str):
        raise ValueError("cwd must be a string")

    _, resolved = sandbox.resolve(cwd)
    if not resolved.is_dir():
        raise ValueError(f"cwd {cwd!r} is not a directory inside the shared workspace")

    if timeout is None:
        effective_timeout = default_timeout
    elif not isinstance(timeout, int) or isinstance(timeout, bool) or timeout < 1:
        raise ValueError("timeout must be a positive integer")
    else:
        effective_timeout = timeout

    return {
        "command": command,
        "purpose": purpose.strip(),
        "cwd": cwd or ".",
        "cwd_path": resolved,
        "timeout": effective_timeout,
    }


def rejected(request: dict[str, Any], decision: Decision) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "status": "rejected",
        "reason": decision.reason,
        "executed": False,
        "command": request["command"],
    }
    if decision.risk:
        payload["risk"] = decision.risk
    if decision.justification:
        payload["justification"] = decision.justification
    if decision.timeout_seconds is not None:
        payload["timeout_seconds"] = decision.timeout_seconds
    return payload
