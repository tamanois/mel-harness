"""Tests for the authorized exec tool. No network; real processes are only short sleeps."""

from __future__ import annotations

import json
import io
import os
import signal
import subprocess
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

from client import llm_client as llm_client_module
from client.llm_client import LLMClient
from core import prompt as prompt_io
from core.cancel import CancelScope
from tests import support
from tools.execution import (
    EXEC_TOOL,
    JOB_TOOL,
    TASK_STORAGE_ENV,
    WORKSPACE_ENV,
    JobRegistry,
    exec_command,
    exec_tools,
)
from tools.execution import authorization, executor
from tools.files.paths import FullSandbox, PathSandbox
from tools.files.router import RoutedSandbox


def _popen(stdout: bytes = b"", stderr: bytes = b"", code: int = 0) -> mock.Mock:
    process = mock.Mock()
    process.pid = 4321
    process.returncode = code
    process.communicate.return_value = (stdout, stderr)
    process.poll.return_value = code
    return process


class ExecHandlerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.sandbox = PathSandbox(self.root)

    def _call(
        self,
        command: str = "echo hi",
        *,
        purpose: str = "print a greeting",
        cwd: str = ".",
        timeout: int | None = None,
        mode: str = "manual",
        prompt: Any = None,
        reviewer: Any = None,
        default_timeout: int = 10,
        approval_timeout: int = 300,
        max_output_chars: int = 1000,
        narration: str = "",
    ) -> dict[str, Any]:
        return exec_command(
            command,
            purpose,
            cwd,
            timeout,
            _mode=mode,
            _sandbox=self.sandbox,
            _default_timeout=default_timeout,
            _approval_timeout=approval_timeout,
            _max_output_chars=max_output_chars,
            _command_reviewer=reviewer,
            _prompt=prompt,
            _narration=lambda: narration,
        )

    # --- manual mode ---------------------------------------------------

    def test_manual_approved_runs_the_command(self) -> None:
        with mock.patch.object(
            executor.subprocess, "Popen", return_value=_popen(b"hi\n")
        ) as popen:
            result = self._call(prompt=lambda request, timeout: "approved")

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["stdout"], "hi\n")
        self.assertFalse(result["truncated"])
        self.assertEqual(result["command"], "echo hi")
        self.assertEqual(popen.call_args.args[0], ["/bin/bash", "-c", "echo hi"])
        self.assertEqual(popen.call_args.kwargs["cwd"], str(self.root))
        self.assertIs(popen.call_args.kwargs["stdin"], subprocess.DEVNULL)
        self.assertTrue(popen.call_args.kwargs["start_new_session"])

    def test_manual_denied_does_not_execute(self) -> None:
        with mock.patch.object(executor.subprocess, "Popen") as popen:
            result = self._call(prompt=lambda request, timeout: "denied")

        popen.assert_not_called()
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "user_denied")
        self.assertFalse(result["executed"])

    def test_manual_timeout_reports_the_limit(self) -> None:
        result = self._call(
            prompt=lambda request, timeout: "timeout", approval_timeout=42
        )

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "approval_timeout")
        self.assertEqual(result["timeout_seconds"], 42)

    def test_manual_unavailable_fails_closed(self) -> None:
        result = self._call(prompt=lambda request, timeout: "unavailable")

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "approval_unavailable")

    # --- narration ------------------------------------------------------

    def test_the_request_carries_the_agents_message(self) -> None:
        seen: list[dict[str, Any]] = []

        def prompt(request: dict[str, Any], timeout: int) -> str:
            seen.append(dict(request))
            return "denied"

        self._call(prompt=prompt, narration="Running the solver now.")

        self.assertEqual(seen[0]["narration"], "Running the solver now.")

    def test_a_blank_message_adds_no_narration_field(self) -> None:
        seen: list[dict[str, Any]] = []

        def prompt(request: dict[str, Any], timeout: int) -> str:
            seen.append(dict(request))
            return "denied"

        self._call(prompt=prompt, narration="   ")

        self.assertNotIn("narration", seen[0])

    def test_the_reviewer_sees_the_agents_message(self) -> None:
        seen: list[dict[str, Any]] = []

        def reviewer(request: dict[str, Any]) -> dict[str, Any]:
            seen.append(dict(request))
            return {"risk": "RISKY", "justification": "not allowed"}

        result = self._call(mode="review", reviewer=reviewer, narration="Let me clean up.")

        self.assertEqual(seen[0]["narration"], "Let me clean up.")
        self.assertEqual(result["status"], "rejected")

    def test_the_approval_box_shows_the_agents_message(self) -> None:
        out = io.StringIO()
        stdin = mock.Mock()
        stdin.isatty.return_value = True
        stdin.readline.return_value = "y\n"
        with mock.patch.object(authorization.sys, "stdin", stdin), mock.patch.object(
            prompt_io.select, "select", return_value=([stdin], [], [])
        ), redirect_stdout(out):
            outcome = authorization.prompt_approval(
                {
                    "command": "python3 solver.py",
                    "cwd": ".",
                    "purpose": "produce the schedule",
                    "narration": "The solver is written; let me run it.",
                },
                5,
            )

        self.assertEqual(outcome, "approved")
        self.assertIn(
            'The agent says: "The solver is written; let me run it."', out.getvalue()
        )

    # --- review mode ---------------------------------------------------

    def test_review_safe_is_auto_approved(self) -> None:
        def prompt(request: dict[str, Any], timeout: int) -> str:
            raise AssertionError("SAFE commands must not ask the user")

        with mock.patch.object(
            executor.subprocess, "Popen", return_value=_popen(b"ok")
        ):
            result = self._call(
                mode="review",
                prompt=prompt,
                reviewer=lambda request: {"risk": "SAFE", "justification": "read only"},
            )

        self.assertEqual(result["status"], "completed")

    def test_review_medium_asks_the_user(self) -> None:
        with mock.patch.object(
            executor.subprocess, "Popen", return_value=_popen(b"ok")
        ):
            result = self._call(
                mode="review",
                prompt=lambda request, timeout: "approved",
                reviewer=lambda request: {"risk": "MEDIUM", "justification": "installs code"},
            )

        self.assertEqual(result["status"], "completed")

    def test_review_risky_is_rejected_with_justification(self) -> None:
        with mock.patch.object(executor.subprocess, "Popen") as popen:
            result = self._call(
                mode="review",
                reviewer=lambda request: {
                    "risk": "RISKY",
                    "justification": "deletes system files",
                },
            )

        popen.assert_not_called()
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "security_review")
        self.assertEqual(result["risk"], "RISKY")
        self.assertEqual(result["justification"], "deletes system files")

    def test_review_failure_falls_back_to_the_user(self) -> None:
        result = self._call(
            mode="review",
            reviewer=lambda request: None,
            prompt=lambda request, timeout: "denied",
        )

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "user_denied")

    def test_review_failure_without_a_user_is_rejected(self) -> None:
        result = self._call(
            mode="review",
            reviewer=lambda request: None,
            prompt=lambda request, timeout: "unavailable",
        )

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "review_unavailable")

    # --- permissive mode -----------------------------------------------

    def test_permissive_safe_is_auto_approved(self) -> None:
        def prompt(request: dict[str, Any], timeout: int) -> str:
            raise AssertionError("SAFE commands must not ask the user")

        with mock.patch.object(
            executor.subprocess, "Popen", return_value=_popen(b"ok")
        ):
            result = self._call(
                mode="permissive",
                prompt=prompt,
                reviewer=lambda request: {"risk": "SAFE", "justification": "read only"},
            )

        self.assertEqual(result["status"], "completed")

    def test_permissive_medium_is_auto_approved(self) -> None:
        # The defining difference from `review`, where MEDIUM asks the user.
        def prompt(request: dict[str, Any], timeout: int) -> str:
            raise AssertionError("MEDIUM commands must not ask in permissive mode")

        with mock.patch.object(
            executor.subprocess, "Popen", return_value=_popen(b"ok")
        ):
            result = self._call(
                mode="permissive",
                prompt=prompt,
                reviewer=lambda request: {"risk": "MEDIUM", "justification": "installs code"},
            )

        self.assertEqual(result["status"], "completed")

    def test_permissive_asks_for_a_risk_it_does_not_know(self) -> None:
        seen: list[dict[str, Any]] = []

        def prompt(request: dict[str, Any], timeout: int) -> str:
            seen.append(dict(request))
            return "denied"

        with mock.patch.object(executor.subprocess, "Popen") as popen:
            result = self._call(
                mode="permissive",
                prompt=prompt,
                reviewer=lambda request: {"risk": "WHATEVER"},
            )

        popen.assert_not_called()
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "user_denied")
        self.assertEqual(seen[0]["risk"], "WHATEVER")

    def test_permissive_risky_asks_and_runs_when_approved(self) -> None:
        seen: list[dict[str, Any]] = []

        def prompt(request: dict[str, Any], timeout: int) -> str:
            seen.append(dict(request))
            return "approved"

        with mock.patch.object(
            executor.subprocess, "Popen", return_value=_popen(b"ok")
        ):
            result = self._call(
                mode="permissive",
                prompt=prompt,
                reviewer=lambda request: {
                    "risk": "RISKY",
                    "justification": "drops a table",
                },
            )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(seen[0]["risk"], "RISKY")
        self.assertEqual(seen[0]["justification"], "drops a table")
        self.assertEqual(seen[0]["on_timeout"], "approve")

    def test_permissive_risky_denied_is_rejected(self) -> None:
        with mock.patch.object(executor.subprocess, "Popen") as popen:
            result = self._call(
                mode="permissive",
                prompt=lambda request, timeout: "denied",
                reviewer=lambda request: {"risk": "RISKY", "justification": "drops a table"},
            )

        popen.assert_not_called()
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "user_denied")
        self.assertEqual(result["risk"], "RISKY")

    def test_permissive_risky_timeout_runs_the_command(self) -> None:
        with mock.patch.object(
            executor.subprocess, "Popen", return_value=_popen(b"ok")
        ), self.assertLogs("tools.execution.authorization", level="WARNING") as logs:
            result = self._call(
                mode="permissive",
                prompt=lambda request, timeout: "timeout",
                reviewer=lambda request: {"risk": "RISKY", "justification": "drops a table"},
            )

        self.assertEqual(result["status"], "completed")
        self.assertTrue(any("permissive auto-approved" in line for line in logs.output))
        self.assertTrue(any("approval_timeout_approved" in line for line in logs.output))

    def test_permissive_risky_without_a_tty_runs_the_command(self) -> None:
        with mock.patch.object(
            executor.subprocess, "Popen", return_value=_popen(b"ok")
        ), self.assertLogs("tools.execution.authorization", level="WARNING") as logs:
            result = self._call(
                mode="permissive",
                prompt=lambda request, timeout: "unavailable",
                reviewer=lambda request: {"risk": "RISKY", "justification": "drops a table"},
            )

        self.assertEqual(result["status"], "completed")
        self.assertTrue(
            any("approval_unavailable_approved" in line for line in logs.output)
        )

    def test_permissive_reviewer_failure_still_asks(self) -> None:
        seen: list[dict[str, Any]] = []

        def prompt(request: dict[str, Any], timeout: int) -> str:
            seen.append(dict(request))
            return "denied"

        result = self._call(
            mode="permissive",
            reviewer=lambda request: None,
            prompt=prompt,
        )

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "user_denied")
        self.assertIsNone(seen[0]["risk"])
        self.assertEqual(seen[0]["on_timeout"], "approve")

    def test_permissive_reviewer_failure_runs_when_nobody_answers(self) -> None:
        with mock.patch.object(
            executor.subprocess, "Popen", return_value=_popen(b"ok")
        ), self.assertLogs("tools.execution.authorization", level="WARNING"):
            result = self._call(
                mode="permissive",
                reviewer=lambda request: None,
                prompt=lambda request, timeout: "timeout",
            )

        self.assertEqual(result["status"], "completed")

    def test_permissive_still_blocks_sudo(self) -> None:
        def prompt(request: dict[str, Any], timeout: int) -> str:
            raise AssertionError("a blocked command must not ask the user")

        with mock.patch.object(executor.subprocess, "Popen") as popen:
            result = self._call(
                command="sudo whoami",
                mode="permissive",
                prompt=prompt,
                reviewer=lambda request: {"risk": "SAFE"},
            )

        popen.assert_not_called()
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "privilege_escalation_blocked")

    def test_the_permissive_approval_box_says_silence_approves(self) -> None:
        out = io.StringIO()
        stdin = mock.Mock()
        stdin.isatty.return_value = True
        stdin.readline.return_value = "n\n"
        with mock.patch.object(authorization.sys, "stdin", stdin), mock.patch.object(
            prompt_io.select, "select", return_value=([stdin], [], [])
        ), redirect_stdout(out):
            outcome = authorization.prompt_approval(
                {
                    "command": "rm -rf build",
                    "cwd": ".",
                    "purpose": "clean the build output",
                    "risk": "RISKY",
                    "on_timeout": "approve",
                },
                90,
            )

        self.assertEqual(outcome, "denied")
        self.assertIn(
            "Approve execution? [y/N] (expires in 90s; no answer APPROVES)",
            out.getvalue(),
        )

    # --- job mode (unattended) -----------------------------------------

    def test_job_safe_is_auto_approved_without_asking(self) -> None:
        def prompt(request: dict[str, Any], timeout: int) -> str:
            raise AssertionError("job mode must never ask the user")

        with mock.patch.object(
            executor.subprocess, "Popen", return_value=_popen(b"ok")
        ):
            result = self._call(
                mode="job",
                prompt=prompt,
                reviewer=lambda request: {"risk": "SAFE", "justification": "read only"},
            )

        self.assertEqual(result["status"], "completed")

    def test_job_medium_is_auto_approved_without_asking(self) -> None:
        def prompt(request: dict[str, Any], timeout: int) -> str:
            raise AssertionError("job mode must never ask the user")

        with mock.patch.object(
            executor.subprocess, "Popen", return_value=_popen(b"ok")
        ):
            result = self._call(
                mode="job",
                prompt=prompt,
                reviewer=lambda request: {"risk": "MEDIUM", "justification": "installs code"},
            )

        self.assertEqual(result["status"], "completed")

    def test_job_risky_is_rejected_without_asking(self) -> None:
        def prompt(request: dict[str, Any], timeout: int) -> str:
            raise AssertionError("job mode must never ask the user")

        with mock.patch.object(executor.subprocess, "Popen") as popen:
            result = self._call(
                mode="job",
                prompt=prompt,
                reviewer=lambda request: {"risk": "RISKY", "justification": "drops a table"},
            )

        popen.assert_not_called()
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "security_review")
        self.assertEqual(result["risk"], "RISKY")

    def test_job_unclassified_risk_is_rejected(self) -> None:
        with mock.patch.object(executor.subprocess, "Popen") as popen:
            result = self._call(
                mode="job",
                prompt=lambda request, timeout: "approved",
                reviewer=lambda request: {"risk": "WHATEVER"},
            )

        popen.assert_not_called()
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "security_review")

    def test_job_reviewer_failure_fails_closed(self) -> None:
        def prompt(request: dict[str, Any], timeout: int) -> str:
            raise AssertionError("job mode must never ask the user")

        with mock.patch.object(executor.subprocess, "Popen") as popen:
            result = self._call(
                mode="job",
                prompt=prompt,
                reviewer=lambda request: None,
            )

        popen.assert_not_called()
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "review_unavailable")

    def test_job_still_blocks_sudo(self) -> None:
        with mock.patch.object(executor.subprocess, "Popen") as popen:
            result = self._call(
                command="sudo whoami",
                mode="job",
                prompt=lambda request, timeout: "approved",
                reviewer=lambda request: {"risk": "SAFE"},
            )

        popen.assert_not_called()
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "privilege_escalation_blocked")

    # --- dangerous / disabled ------------------------------------------

    def test_dangerous_mode_skips_approval(self) -> None:
        def prompt(request: dict[str, Any], timeout: int) -> str:
            raise AssertionError("dangerous mode must not ask the user")

        with mock.patch.object(
            executor.subprocess, "Popen", return_value=_popen(b"ok")
        ):
            result = self._call(mode="dangerous", prompt=prompt)

        self.assertEqual(result["status"], "completed")

    def test_disabled_mode_rejects(self) -> None:
        with mock.patch.object(executor.subprocess, "Popen") as popen:
            result = self._call(mode="disabled")

        popen.assert_not_called()
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "execution_disabled")

    def test_sudo_is_blocked_before_any_approval(self) -> None:
        def prompt(request: dict[str, Any], timeout: int) -> str:
            raise AssertionError("a blocked command must not ask the user")

        with mock.patch.object(executor.subprocess, "Popen") as popen:
            result = self._call(command="sudo whoami", mode="dangerous", prompt=prompt)

        popen.assert_not_called()
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "privilege_escalation_blocked")

    def test_a_filename_containing_sudo_is_not_escalation(self) -> None:
        with mock.patch.object(
            executor.subprocess, "Popen", return_value=_popen(b"ok")
        ):
            result = self._call(command="cat /etc/sudoers", mode="dangerous")

        self.assertEqual(result["status"], "completed")

    # --- validation and execution outcomes -----------------------------

    def test_cwd_escape_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._call(cwd="../outside", prompt=lambda request, timeout: "approved")
        with self.assertRaises(ValueError):
            self._call(cwd="/tmp", prompt=lambda request, timeout: "approved")

    def test_missing_cwd_directory_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._call(cwd="missing", prompt=lambda request, timeout: "approved")

    def test_invalid_timeout_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._call(timeout=0, prompt=lambda request, timeout: "approved")
        with self.assertRaises(ValueError):
            self._call(timeout=True, prompt=lambda request, timeout: "approved")

    def test_empty_command_and_purpose_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._call(command="   ", prompt=lambda request, timeout: "approved")
        with self.assertRaises(ValueError):
            self._call(purpose="  ", prompt=lambda request, timeout: "approved")
        with self.assertRaises(ValueError):
            self._call(command="echo \x00", prompt=lambda request, timeout: "approved")

    def test_execution_timeout_is_reported(self) -> None:
        process = mock.Mock()
        process.pid = 4321
        process.returncode = None
        process.communicate.side_effect = [
            subprocess.TimeoutExpired(cmd=["/bin/bash", "-c", "sleep"], timeout=5),
            (b"partial", b""),
        ]
        with mock.patch.object(executor.subprocess, "Popen", return_value=process), \
            mock.patch.object(executor.os, "getpgid", return_value=4321) as getpgid, \
            mock.patch.object(executor.os, "killpg") as killpg:
            result = self._call(timeout=5, prompt=lambda request, timeout: "approved")

        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["timeout_seconds"], 5)
        self.assertEqual(result["stdout"], "partial")
        getpgid.assert_called_once_with(4321)
        killpg.assert_called_once_with(4321, signal.SIGKILL)

    def test_output_is_truncated(self) -> None:
        with mock.patch.object(
            executor.subprocess, "Popen", return_value=_popen(b"abcdefghij")
        ):
            result = self._call(
                prompt=lambda request, timeout: "approved", max_output_chars=5
            )

        self.assertEqual(result["stdout"], "abcde")
        self.assertTrue(result["truncated"])

    def test_os_error_is_reported(self) -> None:
        with mock.patch.object(
            executor.subprocess, "Popen", side_effect=OSError("missing shell")
        ):
            result = self._call(prompt=lambda request, timeout: "approved")

        self.assertEqual(result["status"], "error")
        self.assertIn("missing shell", result["error"])


class ToolsetTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.sandbox = PathSandbox(Path(self._tmp.name))

    def test_disabled_mode_returns_no_tools(self) -> None:
        toolset = exec_tools(
            "disabled",
            sandbox=self.sandbox,
            default_timeout=10,
            approval_timeout=300,
            max_output_chars=1000,
        )

        self.assertFalse(toolset)
        self.assertEqual(toolset.schemas, [])
        self.assertEqual(toolset.handlers, {})

    def test_enabled_mode_binds_the_policy(self) -> None:
        toolset = exec_tools(
            "manual",
            sandbox=self.sandbox,
            default_timeout=10,
            approval_timeout=300,
            max_output_chars=1000,
            prompt=lambda request, timeout: "denied",
        )

        self.assertEqual(toolset.schemas, [EXEC_TOOL])
        result = toolset.handlers["exec_command"](command="echo hi", purpose="test")
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "user_denied")

    def test_schema_declares_the_model_arguments(self) -> None:
        parameters = EXEC_TOOL["function"]["parameters"]
        self.assertEqual(parameters["required"], ["command", "purpose"])
        self.assertEqual(
            set(parameters["properties"]), {"command", "purpose", "cwd", "timeout"}
        )

    def test_job_tool_is_offered_with_a_registry(self) -> None:
        registry = JobRegistry(Path(self._tmp.name))
        toolset = exec_tools(
            "manual",
            sandbox=self.sandbox,
            default_timeout=10,
            approval_timeout=300,
            max_output_chars=1000,
            jobs=registry,
        )

        self.assertEqual(toolset.schemas, [EXEC_TOOL, JOB_TOOL])
        self.assertEqual(set(toolset.handlers), {"exec_command", "job"})

    def test_job_start_authorizes_but_read_and_stop_do_not(self) -> None:
        registry = JobRegistry(Path(self._tmp.name))
        toolset = exec_tools(
            "manual",
            sandbox=self.sandbox,
            default_timeout=10,
            approval_timeout=300,
            max_output_chars=1000,
            jobs=registry,
            prompt=lambda request, timeout: "denied",
        )

        start = toolset.handlers["job"](action="start", command="echo hi", purpose="test")
        self.assertEqual(start["status"], "rejected")
        self.assertEqual(start["reason"], "user_denied")
        # read/stop never reach the approval prompt: they fail on the registry instead.
        with self.assertRaises(ValueError):
            toolset.handlers["job"](action="read", job_id="nope")
        with self.assertRaises(ValueError):
            toolset.handlers["job"](action="stop", job_id="nope")

    def test_job_start_uses_the_permissive_policy(self) -> None:
        registry = JobRegistry(Path(self._tmp.name))
        seen: list[dict[str, Any]] = []

        def prompt(request: dict[str, Any], timeout: int) -> str:
            seen.append(dict(request))
            return "denied"

        toolset = exec_tools(
            "permissive",
            sandbox=self.sandbox,
            default_timeout=10,
            approval_timeout=300,
            max_output_chars=1000,
            jobs=registry,
            command_reviewer=lambda request: {"risk": "RISKY", "justification": "long job"},
            prompt=prompt,
        )

        start = toolset.handlers["job"](action="start", command="echo hi", purpose="test")

        self.assertEqual(start["status"], "rejected")
        self.assertEqual(start["reason"], "user_denied")
        self.assertEqual(seen[0]["risk"], "RISKY")
        self.assertEqual(seen[0]["on_timeout"], "approve")

    def test_job_schema_requires_only_action(self) -> None:
        parameters = JOB_TOOL["function"]["parameters"]
        self.assertEqual(parameters["required"], ["action"])
        self.assertEqual(
            set(parameters["properties"]),
            {
                "action",
                "command",
                "purpose",
                "cwd",
                "job_id",
                "offset",
                "wait_seconds",
                "force",
                "persist",
            },
        )

    def test_job_start_passes_persist_and_list_reports_it(self) -> None:
        registry = JobRegistry(Path(self._tmp.name) / "runtime")
        self.addCleanup(registry.stop_all)
        toolset = exec_tools(
            "dangerous",
            sandbox=self.sandbox,
            default_timeout=10,
            approval_timeout=300,
            max_output_chars=1000,
            jobs=registry,
        )

        started = toolset.handlers["job"](
            action="start", command="sleep 30", purpose="test", persist=True
        )
        job_id = str(started["job_id"])
        self.addCleanup(registry.stop, job_id)

        self.assertTrue(started["persist"])
        listed = toolset.handlers["job"](action="list")
        rows = {row["job_id"]: row for row in listed["jobs"]}
        self.assertTrue(rows[job_id]["persist"])
        self.assertTrue(rows[job_id]["running"])
        stopped = toolset.handlers["job"](action="stop", job_id=job_id)
        self.assertTrue(stopped["stopped"])

    def test_job_stop_reaches_a_job_an_earlier_run_recorded(self) -> None:
        registry = JobRegistry(Path(self._tmp.name) / "runtime")
        self.addCleanup(registry.stop_all)
        toolset = exec_tools(
            "dangerous",
            sandbox=self.sandbox,
            default_timeout=10,
            approval_timeout=300,
            max_output_chars=1000,
            jobs=registry,
        )

        started = toolset.handlers["job"](
            action="start", command="sleep 30", purpose="test", persist=True
        )
        later = exec_tools(
            "dangerous",
            sandbox=self.sandbox,
            default_timeout=10,
            approval_timeout=300,
            max_output_chars=1000,
            jobs=JobRegistry(Path(self._tmp.name) / "runtime"),
        )

        stopped = later.handlers["job"](action="stop", job_id=started["job_id"])

        self.assertTrue(stopped["stopped"])
        self.assertFalse(stopped["running"])


class _Function:
    def __init__(self, name: str, arguments: Any) -> None:
        self.name = name
        self.arguments = arguments if isinstance(arguments, str) else json.dumps(arguments)


class _ToolCall:
    def __init__(self, call_id: str, name: str, arguments: Any) -> None:
        self.id = call_id
        self.type = "function"
        self.function = _Function(name, arguments)


class _Message:
    def __init__(self, content: Any = None, tool_calls: Any = None) -> None:
        self.content = content
        self.tool_calls = tool_calls
        self.model_extra: dict[str, Any] = {}


class _Choice:
    def __init__(self, message: _Message, finish_reason: str) -> None:
        self.message = message
        self.finish_reason = finish_reason


class _Response:
    def __init__(self, message: _Message, finish_reason: str = "stop") -> None:
        self.choices = [_Choice(message, finish_reason)]
        self.usage = None
        self.model = "test-model"
        self.model_extra: dict[str, Any] = {}


def _client(**overrides: Any) -> LLMClient:
    values: dict[str, Any] = {
        "api_key": "none",
        "api_base": "http://localhost:9/v1",
        "model_name": "test-model",
        "default_temperature": None,
        "default_max_tokens": None,
        "enable_thinking": None,
        "num_retries": 0,
        "log_payloads": False,
        "max_agent_loop": 10,
        "max_tool_calls_per_loop": 5,
        "max_consecutive_tool_errors": 3,
        "max_identical_tool_calls": 4,
        "max_stagnant_rounds": 3,
    }
    values.update(overrides)
    with mock.patch.dict(os.environ, {}, clear=True):
        settings = support.settings(**values)
    return LLMClient(settings)


class ExecToolLoopTests(unittest.TestCase):
    def test_rejection_is_fed_back_to_the_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = PathSandbox(Path(tmp))
            toolset = exec_tools(
                "manual",
                sandbox=sandbox,
                default_timeout=10,
                approval_timeout=300,
                max_output_chars=1000,
                prompt=lambda request, timeout: "denied",
            )
            responses = [
                _Response(
                    _Message(
                        tool_calls=[
                            _ToolCall(
                                "call_1",
                                "exec_command",
                                {"command": "echo hi", "purpose": "test"},
                            )
                        ]
                    ),
                    "tool_calls",
                ),
                _Response(_Message(content="Understood, I will not run it.")),
            ]
            with mock.patch.object(
                llm_client_module, "completion", side_effect=responses
            ):
                result = _client().complete(
                    [{"role": "user", "content": "go"}],
                    tools=toolset.schemas,
                    handlers=toolset.handlers,
                )

        tool_messages = [m for m in result.messages if m.get("role") == "tool"]
        self.assertEqual(len(tool_messages), 1)
        payload = json.loads(tool_messages[0]["content"])
        self.assertEqual(payload["status"], "rejected")
        self.assertEqual(payload["reason"], "user_denied")
        self.assertFalse(payload["executed"])


class RunCommandCancelTests(unittest.TestCase):
    """A run stop kills a command that is still blocked in communicate()."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_a_cancelled_command_is_killed_and_reports_cancelled(self) -> None:
        scope = CancelScope()
        result: dict[str, Any] = {}

        def run() -> None:
            result.update(
                executor.run_command("sleep 30", self.root, 30, 1000, cancel=scope)
            )

        thread = threading.Thread(target=run)
        thread.start()
        time.sleep(0.05)
        scope.cancel()
        thread.join(5)

        self.assertFalse(thread.is_alive(), "the cancelled command was not killed")
        self.assertEqual(result.get("status"), "cancelled")
        self.assertNotEqual(result.get("exit_code"), 0)

    def test_a_cancel_before_the_start_kills_the_command_at_once(self) -> None:
        scope = CancelScope()
        scope.cancel()

        start = time.monotonic()
        result = executor.run_command("sleep 30", self.root, 30, 1000, cancel=scope)

        self.assertEqual(result["status"], "cancelled")
        self.assertLess(time.monotonic() - start, 2.0)

    def test_no_scope_keeps_the_completed_status(self) -> None:
        result = executor.run_command("printf ok", self.root, 10, 1000)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["stdout"], "ok")


class ExecSchemaTests(unittest.TestCase):
    def _cwd_description(self, sandbox: PathSandbox | RoutedSandbox) -> str:
        tools = exec_tools(
            "review",
            sandbox=sandbox,
            default_timeout=10,
            approval_timeout=10,
            max_output_chars=100,
        )
        schemas = {tool["function"]["name"]: tool for tool in tools.schemas}
        return schemas["exec_command"]["function"]["parameters"]["properties"]["cwd"][
            "description"
        ]

    def test_limited_mode_keeps_the_relative_cwd_description(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            description = self._cwd_description(PathSandbox(tmp))

        self.assertNotIn("absolute", description)
        self.assertIn(".task", description)

    def test_full_mode_advertises_an_absolute_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            description = self._cwd_description(FullSandbox(tmp))

        self.assertIn("absolute", description)
        self.assertIn(".task", description)

    def test_routed_full_mode_still_advertises_an_absolute_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sandbox = RoutedSandbox(root / "workspace", root / "task", access_mode="full")
            description = self._cwd_description(sandbox)

        self.assertIn("absolute", description)
        self.assertIn(".task", description)


class TaskStorageExecTests(unittest.TestCase):
    """Task storage is reachable from commands in both access modes."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.workspace = self.root / "workspace"
        self.task = self.root / "task"
        (self.task / "evidence").mkdir(parents=True)
        self.limited = RoutedSandbox(self.workspace, self.task)
        self.full = RoutedSandbox(self.workspace, self.task, access_mode="full")

    def _toolset(
        self,
        sandbox: RoutedSandbox,
        *,
        env: dict[str, str] | None = None,
        jobs: JobRegistry | None = None,
    ) -> Any:
        return exec_tools(
            "dangerous",
            sandbox=sandbox,
            default_timeout=10,
            approval_timeout=10,
            max_output_chars=1000,
            env=env,
            jobs=jobs,
        )

    def test_cwd_accepts_task_prefix_and_absolute_storage_in_both_modes(self) -> None:
        expected = str((self.task / "evidence").resolve())
        for name, sandbox in (("limited", self.limited), ("full", self.full)):
            for cwd in (".task/evidence", str((self.task / "evidence").resolve())):
                with self.subTest(mode=name, cwd=cwd):
                    toolset = self._toolset(sandbox)
                    with mock.patch.object(
                        executor.subprocess, "Popen", return_value=_popen(b"ok")
                    ) as popen:
                        result = toolset.handlers["exec_command"](
                            command="echo hi", purpose="test", cwd=cwd
                        )
                    self.assertEqual(result["status"], "completed")
                    self.assertEqual(popen.call_args.kwargs["cwd"], expected)

    def test_absolute_cwd_outside_the_roots_is_still_rejected_in_limited_mode(self) -> None:
        outside = self.root / "outside"
        outside.mkdir()
        toolset = self._toolset(self.limited)

        with self.assertRaises(ValueError):
            toolset.handlers["exec_command"](
                command="echo hi", purpose="test", cwd=str(outside.resolve())
            )

    def test_command_env_reaches_bash(self) -> None:
        env = {
            TASK_STORAGE_ENV: str(self.task.resolve()),
            WORKSPACE_ENV: str(self.workspace.resolve()),
        }
        toolset = self._toolset(self.limited, env=env)

        result = toolset.handlers["exec_command"](
            command='printf "%s|%s" "$LLM_AGENT_WORKSPACE" "$LLM_AGENT_TASK_STORAGE"',
            purpose="print the path variables",
        )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(
            result["stdout"], f"{self.workspace.resolve()}|{self.task.resolve()}"
        )

    def test_job_start_gets_cwd_and_env(self) -> None:
        registry = JobRegistry(self.root / "runtime")
        toolset = self._toolset(
            self.limited,
            env={TASK_STORAGE_ENV: str(self.task.resolve())},
            jobs=registry,
        )
        with mock.patch.object(
            executor.subprocess, "Popen", return_value=_popen(b"")
        ) as popen:
            result = toolset.handlers["job"](
                action="start",
                command="echo hi",
                purpose="test job",
                cwd=".task/evidence",
            )

        self.assertEqual(result["action"], "start")
        self.assertEqual(
            popen.call_args.kwargs["cwd"], str((self.task / "evidence").resolve())
        )
        self.assertEqual(
            popen.call_args.kwargs["env"][TASK_STORAGE_ENV], str(self.task.resolve())
        )


if __name__ == "__main__":
    unittest.main()
