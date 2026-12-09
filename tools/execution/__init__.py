"""Authorized shell-command execution for the agent.

Import the schema and handler from here, or :func:`exec_tools` to bind the
authorization policy in one call. This package owns the tool, the executor and
the authorization policy; the command reviewer is an Agent and lives in
:mod:`agents.command_reviewer`.
"""

from __future__ import annotations

import copy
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

__all__ = [
    "EXEC_TOOL",
    "JOB_TOOL",
    "JobRegistry",
    "ShellSpec",
    "resolve_shell",
    "Decision",
    "exec_command",
    "exec_tools",
    "job_tool",
    "prompt_approval",
    "rejected",
    "run_command",
    "validate_request",
]


def _mode_schema(schema: dict[str, Any], full: bool, shell: ShellSpec) -> dict[str, Any]:
    """A schema copy whose ``cwd`` description matches the access mode."""
    patched = copy.deepcopy(schema)
    patched["function"]["description"] += (
        f" Execution shell: {shell.executable} (dialect: {shell.dialect})."
    )
    properties = patched.get("function", {}).get("parameters", {}).get("properties", {})
    properties["command"]["description"] = (
        f"Exact command text interpreted by {shell.dialect} ({shell.executable})."
    )
    cwd = properties.get("cwd")
    if full and isinstance(cwd, dict):
        cwd["description"] = (
            "Working directory: relative to the workspace root, or an absolute path."
        )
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
    shell: ShellSpec | None = None,
) -> ToolSet:
    """The exec tools for this policy: ``exec_command`` plus optional ``job``.

    ``disabled`` returns an empty set, so an opted-out tool never reaches the
    model (mirroring the blank-endpoint rule in :func:`tools.web.web_tools`).
    ``narration`` is a getter for the assistant's current message, shown in the
    approval prompt so the user sees the model's own words next to the command.
    ``jobs`` is the run's background-job registry; when it is absent (no task
    runtime) the ``job`` tool is not offered, leaving a plain foreground exec.
    """
    if mode == "disabled":
        return ToolSet()

    shell = resolve_shell(shell or (jobs.shell if jobs is not None else "auto"))
    if jobs is not None and jobs.shell != shell:
        raise ValueError("Foreground and job execution must use the same shell")

    def with_shell(callback: Callable | None) -> Callable | None:
        if callback is None:
            return None

        def call(request: dict[str, Any], *args: Any) -> Any:
            return callback({**request, "shell": shell.executable,
                             "shell_dialect": shell.dialect}, *args)

        return call

    command_reviewer = with_shell(command_reviewer)
    prompt = with_shell(prompt)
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
        _shell=shell,
    )
    specs = [ToolSpec.from_schema(_mode_schema(EXEC_TOOL, full, shell), handler)]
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
        )
        specs.append(ToolSpec.from_schema(_mode_schema(JOB_TOOL, full, shell), job_handler))
    return ToolSet.of(*specs)
