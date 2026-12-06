"""Authorized shell-command execution for the agent.

Import the schema and handler from here, or :func:`exec_tools` to bind the
authorization policy in one call. This package owns the tool, the executor and
the authorization policy; the command reviewer is an Agent and lives in
:mod:`agents.command_reviewer`.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from tools.execution.authorization import CommandReviewer, Decision, Prompter, authorize, prompt_approval
from tools.execution.executor import run_command
from tools.execution.jobs import JOB_TOOL, JobRegistry, job_tool
from tools.execution.tool import EXEC_TOOL, exec_command, rejected, validate_request
from tools.files.paths import PathSandbox
from tools.spec import ToolSet, ToolSpec

__all__ = [
    "EXEC_TOOL",
    "JOB_TOOL",
    "JobRegistry",
    "Decision",
    "exec_command",
    "exec_tools",
    "job_tool",
    "prompt_approval",
    "rejected",
    "run_command",
    "validate_request",
]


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
    )
    specs = [ToolSpec.from_schema(EXEC_TOOL, handler)]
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
        specs.append(ToolSpec.from_schema(JOB_TOOL, job_handler))
    return ToolSet.of(*specs)
