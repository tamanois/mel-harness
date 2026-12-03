"""Authorized shell-command execution for the agent.

Import the schema and handler from here, or :func:`exec_toolset` to bind the
authorization policy in one call. This package owns the tool, the executor and
the authorization policy; the security reviewer is an Agent and lives in
:mod:`agents.reviewer`.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

from tools.execution.authorization import Decision, Prompter, Reviewer, authorize, prompt_approval
from tools.execution.executor import run_command
from tools.execution.tool import EXEC_TOOL, exec_command
from tools.files.paths import PathSandbox

__all__ = [
    "EXEC_TOOL",
    "Decision",
    "exec_command",
    "exec_toolset",
    "prompt_approval",
    "run_command",
]


def exec_toolset(
    mode: str,
    *,
    sandbox: PathSandbox,
    default_timeout: int,
    approval_timeout: int,
    max_output_chars: int,
    reviewer: Reviewer | None = None,
    prompt: Prompter | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Callable[..., Any]]]:
    """The exec schema and handler for this policy.

    ``disabled`` returns an empty set, so an opted-out tool never reaches the
    model (mirroring :func:`tools.web.web_toolset`).
    """
    if mode == "disabled":
        return [], {}

    handler = partial(
        exec_command,
        _mode=mode,
        _sandbox=sandbox,
        _default_timeout=default_timeout,
        _approval_timeout=approval_timeout,
        _max_output_chars=max_output_chars,
        _reviewer=reviewer,
        _prompt=prompt,
    )
    return [EXEC_TOOL], {"exec_command": handler}
