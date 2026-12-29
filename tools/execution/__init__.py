"""Authorized shell-command execution for the agent.

Import the schema and handler from here, or :func:`exec_tools` to bind the
authorization policy in one call. This package owns the tool, the executor and
the authorization policy; the command reviewer is an Agent and lives in
:mod:`agents.command_reviewer`.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from functools import partial
from typing import Any

from tools.execution.authorization import CommandReviewer, Decision, Prompter, authorize, prompt_approval
from tools.execution.executor import run_command
from tools.execution.jobs import JOB_TOOL, JobRegistry, job_tool
from tools.execution.shell import ShellSpec, resolve_shell
from tools.execution.tool import EXEC_TOOL, exec_command, rejected, validate_request
from tools.files.paths import FullSandbox, PathSandbox
from tools.spec import ToolSet, ToolSpec
from core.cancel import CancelScope

LOGGER = logging.getLogger(__name__)

__all__ = [
    "EXEC_TOOL",
    "JOB_TOOL",
    "JobRegistry",
    "Decision",
    "ShellSpec",
    "exec_command",
    "exec_tools",
    "job_tool",
    "prompt_approval",
    "rejected",
    "resolve_shell",
    "run_command",
    "validate_request",
]


def _mode_schema(schema: dict[str, Any], full: bool) -> dict[str, Any]:
    """A schema copy whose ``cwd`` description matches the access mode."""
    if not full:
        return schema
    patched = copy.deepcopy(schema)
    properties = patched.get("function", {}).get("parameters", {}).get("properties", {})
    cwd = properties.get("cwd")
    if isinstance(cwd, dict):
        cwd["description"] = (
            "Working directory: relative to the workspace root, or an absolute path."
        )
    return patched


def _shell_schema(schema: dict[str, Any], shell: ShellSpec, verb: str) -> dict[str, Any]:
    """A schema copy whose ``command`` description names the shell that runs it."""
    patched = copy.deepcopy(schema)
    properties = patched.get("function", {}).get("parameters", {}).get("properties", {})
    command = properties.get("command")
    if isinstance(command, dict):
        command["description"] = shell.command_description(verb)
    return patched


def exec_tools(
    mode: str,
    *,
    sandbox: PathSandbox,
    default_timeout: int,
    approval_timeout: int,
    max_output_chars: int,
    command_reviewer: CommandReviewer | None = None,
    prompt: Prompter | None = None,
    narration: Callable[[], str] | None = None,
    jobs: JobRegistry | None = None,
    cancel: CancelScope | None = None,
    shell: str | ShellSpec = "auto",
) -> ToolSet:
    """The exec tools for this policy: ``exec_command`` plus optional ``job``.

    ``disabled`` returns an empty set, so an opted-out tool never reaches the
    model (mirroring the blank-endpoint rule in :func:`tools.web.web_tools`).
    ``narration`` is a getter for the assistant's current message, shown in the
    approval prompt so the user sees the model's own words next to the command.
    ``jobs`` is the run's background-job registry; when it is absent (no task
    runtime) the ``job`` tool is not offered, leaving a plain foreground exec.
    ``cancel`` is the run's cancel scope, bound into the handlers so a stop kills
    a running command and every background job. ``shell`` is ``auto``, a shell name
    or a path; a shell that cannot be resolved logs a warning and offers no exec
    tools rather than a tool that always fails.
    """
    if mode == "disabled":
        return ToolSet()
    try:
        spec = resolve_shell(shell)
    except (FileNotFoundError, ValueError) as exc:
        LOGGER.warning("exec tools unavailable: %s", exc)
        return ToolSet()

    full = isinstance(sandbox, FullSandbox)
    handler = partial(
        exec_command,
        _mode=mode,
        _sandbox=sandbox,
        _default_timeout=default_timeout,
        _approval_timeout=approval_timeout,
        _max_output_chars=max_output_chars,
        _command_reviewer=command_reviewer,
        _prompt=prompt,
        _narration=narration,
        _cancel=cancel,
        _shell=spec,
    )
    exec_schema = _shell_schema(_mode_schema(EXEC_TOOL, full), spec, "execute")
    specs = [ToolSpec.from_schema(exec_schema, handler)]
    if jobs is not None:
        job_handler = partial(
            job_tool,
            _registry=jobs,
            _mode=mode,
            _sandbox=sandbox,
            _default_timeout=default_timeout,
            _approval_timeout=approval_timeout,
            _max_output_chars=max_output_chars,
            _command_reviewer=command_reviewer,
            _prompt=prompt,
            _narration=narration,
            _shell=spec,
        )
        job_schema = _shell_schema(_mode_schema(JOB_TOOL, full), spec, "launch")
        specs.append(ToolSpec.from_schema(job_schema, job_handler))
    return ToolSet.of(*specs)
