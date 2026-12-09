"""Tests for the authorized exec tool. No network, no real subprocesses."""

from __future__ import annotations

import json
import io
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

from client import llm_client as llm_client_module
from client.llm_client import LLMClient
from core.config import Settings
from tools.execution import EXEC_TOOL, JOB_TOOL, JobRegistry, exec_command, exec_tools
from tools.execution import authorization, executor
from tools.execution.shell import ShellSpec
from tools.files.paths import FullSandbox, PathSandbox


def _popen(stdout: bytes = b"", stderr: bytes = b"", code: int = 0) -> mock.Mock:
    process = mock.Mock()
    process.pid = 4321
    process.returncode = code
    process.stdout = io.BufferedReader(io.BytesIO(stdout))
    process.stderr = io.BufferedReader(io.BytesIO(stderr))
    process.wait.return_value = code
    process.poll.return_value = code
    return process


class ExecHandlerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.sandbox = PathSandbox(self.root)
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(executor, "close_process").start()
        mock.patch.object(executor, "terminate_process_tree").start()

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
            _shell=ShellSpec("/bin/bash", "bash"),
        )

    # --- manual mode ---------------------------------------------------

    def test_manual_approved_runs_the_command(self) -> None:
        with mock.patch.object(
            executor, "spawn_process", return_value=_popen(b"hi\n")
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
        executor.close_process.assert_called_once()

    def test_manual_denied_does_not_execute(self) -> None:
        with mock.patch.object(executor, "spawn_process") as popen:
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
            authorization, "can_time_out", return_value=True
        ), mock.patch.object(
            authorization, "read_line", return_value="y"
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
            executor, "spawn_process", return_value=_popen(b"ok")
        ):
            result = self._call(
                mode="review",
                prompt=prompt,
                reviewer=lambda request: {"risk": "SAFE", "justification": "read only"},
            )

        self.assertEqual(result["status"], "completed")

    def test_review_medium_asks_the_user(self) -> None:
        with mock.patch.object(
            executor, "spawn_process", return_value=_popen(b"ok")
        ):
            result = self._call(
                mode="review",
                prompt=lambda request, timeout: "approved",
                reviewer=lambda request: {"risk": "MEDIUM", "justification": "installs code"},
            )

        self.assertEqual(result["status"], "completed")

    def test_review_risky_is_rejected_with_justification(self) -> None:
        with mock.patch.object(executor, "spawn_process") as popen:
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
            executor, "spawn_process", return_value=_popen(b"ok")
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
            executor, "spawn_process", return_value=_popen(b"ok")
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

        with mock.patch.object(executor, "spawn_process") as popen:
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
            executor, "spawn_process", return_value=_popen(b"ok")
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
        with mock.patch.object(executor, "spawn_process") as popen:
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
            executor, "spawn_process", return_value=_popen(b"ok")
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
            executor, "spawn_process", return_value=_popen(b"ok")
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
            executor, "spawn_process", return_value=_popen(b"ok")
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

        with mock.patch.object(executor, "spawn_process") as popen:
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
            authorization, "can_time_out", return_value=True
        ), mock.patch.object(
            authorization, "read_line", return_value="n"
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

    # --- dangerous / disabled ------------------------------------------

    def test_dangerous_mode_skips_approval(self) -> None:
        def prompt(request: dict[str, Any], timeout: int) -> str:
            raise AssertionError("dangerous mode must not ask the user")

        with mock.patch.object(
            executor, "spawn_process", return_value=_popen(b"ok")
        ):
            result = self._call(mode="dangerous", prompt=prompt)

        self.assertEqual(result["status"], "completed")

    def test_disabled_mode_rejects(self) -> None:
        with mock.patch.object(executor, "spawn_process") as popen:
            result = self._call(mode="disabled")

        popen.assert_not_called()
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "execution_disabled")

    def test_sudo_is_blocked_before_any_approval(self) -> None:
        def prompt(request: dict[str, Any], timeout: int) -> str:
            raise AssertionError("a blocked command must not ask the user")

        with mock.patch.object(executor, "spawn_process") as popen:
            result = self._call(command="sudo whoami", mode="dangerous", prompt=prompt)

        popen.assert_not_called()
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "privilege_escalation_blocked")

    def test_a_filename_containing_sudo_is_not_escalation(self) -> None:
        with mock.patch.object(
            executor, "spawn_process", return_value=_popen(b"ok")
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
        process = _popen(b"partial")
        process.wait.side_effect = subprocess.TimeoutExpired(cmd="sleep", timeout=5)
        with mock.patch.object(executor, "spawn_process", return_value=process):
            result = self._call(timeout=5, prompt=lambda request, timeout: "approved")

        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["timeout_seconds"], 5)
        self.assertEqual(result["stdout"], "partial")
        executor.terminate_process_tree.assert_called_once_with(process)
        executor.close_process.assert_called_once_with(process)

    def test_output_is_truncated(self) -> None:
        with mock.patch.object(
            executor, "spawn_process", return_value=_popen(b"abcdefghij")
        ):
            result = self._call(
                prompt=lambda request, timeout: "approved", max_output_chars=5
            )

        self.assertEqual(result["stdout"], "abcde")
        self.assertTrue(result["truncated"])

    def test_os_error_is_reported(self) -> None:
        with mock.patch.object(
            executor, "spawn_process", side_effect=OSError("missing shell")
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

    def test_disabled_does_not_resolve_shell(self) -> None:
        with mock.patch("tools.execution.resolve_shell", side_effect=AssertionError("resolved")):
            self.assertFalse(exec_tools("disabled", sandbox=self.sandbox, default_timeout=10,
                                        approval_timeout=10, max_output_chars=100))

    def test_foreground_and_job_share_shell_and_exact_reviewed_command(self) -> None:
        shell = ShellSpec("/bin/bash", "bash")
        registry = JobRegistry(Path(self._tmp.name), shell=shell)
        seen = []
        command = "  echo 'quotes \" $ ; |'\n  "
        toolset = exec_tools(
            "review", sandbox=self.sandbox, default_timeout=10, approval_timeout=10,
            max_output_chars=100, shell=shell, jobs=registry,
            command_reviewer=lambda request: seen.append(request) or {"risk": "SAFE"},
        )
        with mock.patch("tools.execution.tool.run_command", return_value={"status": "completed"}) as run, \
             mock.patch.object(registry, "start", return_value={"action": "start"}) as start:
            toolset.handlers["exec_command"](command=command, purpose="test")
            toolset.handlers["job"](action="start", command=command, purpose="test")
        self.assertIs(run.call_args.kwargs["shell"], registry.shell)
        self.assertEqual(start.call_args.args[0], command)
        self.assertEqual(run.call_args.args[0], command)
        for request in seen:
            self.assertEqual(request["command"], command)
            self.assertEqual(request["shell"], shell.executable)
            self.assertEqual(request["shell_dialect"], shell.dialect)
        for schema in toolset.schemas:
            self.assertIn(shell.executable, schema["function"]["description"])

    def test_mismatched_job_shell_is_rejected(self) -> None:
        registry = JobRegistry(Path(self._tmp.name), shell=ShellSpec("/bin/bash", "bash"))
        with self.assertRaisesRegex(ValueError, "same shell"):
            exec_tools("manual", sandbox=self.sandbox, default_timeout=10, approval_timeout=10,
                       max_output_chars=100, jobs=registry,
                       shell=ShellSpec("powershell.exe", "powershell"))


    def test_enabled_mode_binds_the_policy(self) -> None:
        toolset = exec_tools(
            "manual",
            sandbox=self.sandbox,
            default_timeout=10,
            approval_timeout=300,
            max_output_chars=1000,
            prompt=lambda request, timeout: "denied",
        )

        self.assertIn("Execution shell:", toolset.schemas[0]["function"]["description"])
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

        self.assertEqual([schema["function"]["name"] for schema in toolset.schemas],
                 ["exec_command", "job"])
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
            },
        )


class ForegroundCaptureTests(unittest.TestCase):
    def test_capture_bounds_during_continuous_draining(self) -> None:
        capture = executor._Capture(5)
        test = self

        class Stream:
            def __init__(self):
                self.remaining = 1000

            def read(self, size):
                test.assertLessEqual(len(capture.text), 5)
                self.remaining -= 1
                return b"abcdefgh" if self.remaining >= 0 else b""

        capture.read(Stream())
        self.assertEqual(capture.text, "abcde")
        self.assertTrue(capture.truncated)

    def test_split_utf8_and_uncapped_capture(self) -> None:
        capture = executor._Capture(0)
        stream = mock.Mock()
        stream.read.side_effect = [b"caf\xc3", b"\xa9", b""]
        capture.read(stream)
        self.assertEqual(capture.text, "caf\u00e9")
        self.assertFalse(capture.truncated)

    def test_interruption_closes_owned_process(self) -> None:
        process = _popen()
        process.wait.side_effect = KeyboardInterrupt
        with mock.patch.object(executor, "spawn_process", return_value=process), \
             mock.patch.object(executor, "close_process") as close:
            with self.assertRaises(KeyboardInterrupt):
                executor.run_command("echo test", ".", 10, 100, ShellSpec("bash", "bash"))
        close.assert_called_once_with(process)

    def test_native_dual_streams_are_drained_and_bounded(self) -> None:
        shell = executor.resolve_shell()
        command = (
            "[Console]::Write('x' * 200000); [Console]::Error.Write('y' * 200000)"
            if shell.dialect == "powershell" else
            "printf '%200000s' | tr ' ' x; printf '%200000s' | tr ' ' y >&2"
        )
        result = executor.run_command(command, ".", 10, 100, shell)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["stdout"], "x" * 100)
        self.assertEqual(result["stderr"], "y" * 100)
        self.assertTrue(result["truncated"])

    def test_native_timeout_keeps_output(self) -> None:
        shell = executor.resolve_shell()
        command = (
            "[Console]::Write('partial'); Start-Sleep -Seconds 30"
            if shell.dialect == "powershell" else "printf partial; sleep 30"
        )
        result = executor.run_command(command, ".", 2, 100, shell)
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["stdout"], "partial")
        self.assertIsNone(result["exit_code"])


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
        settings = Settings(_cli_parse_args=[], _env_file=None, **values)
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


class ExecSchemaTests(unittest.TestCase):
    def _cwd_description(self, sandbox: PathSandbox) -> str:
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

    def test_full_mode_advertises_an_absolute_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            description = self._cwd_description(FullSandbox(tmp))

        self.assertIn("absolute", description)


if __name__ == "__main__":
    unittest.main()
