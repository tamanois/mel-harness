"""Tests for shell resolution and the per-dialect command launch. No network."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

from core import processes
from tests import support
from tools.execution import executor
from tools.execution import shell as shell_module
from tools.execution.jobs import JobRegistry
from tools.execution.shell import ShellSpec, resolve_shell


def _powershell() -> ShellSpec | None:
    try:
        spec = resolve_shell("auto" if support.IS_WINDOWS else "pwsh")
    except (FileNotFoundError, ValueError):
        return None
    return spec if spec.dialect == "powershell" else None


class ResolveShellTests(unittest.TestCase):
    def setUp(self) -> None:
        shell_module._resolve.cache_clear()
        self.addCleanup(shell_module._resolve.cache_clear)

    def test_the_default_matches_the_platform(self) -> None:
        spec = resolve_shell("auto")

        self.assertEqual(spec.dialect, "powershell" if support.IS_WINDOWS else "bash")

    def test_an_explicit_unavailable_shell_does_not_fall_back(self) -> None:
        with self.assertRaises(FileNotFoundError):
            resolve_shell("definitely-not-a-shell")

    def test_an_unsupported_executable_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            resolve_shell(sys.executable)

    def test_a_blank_shell_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            resolve_shell("  ")

    def test_a_resolved_spec_passes_through(self) -> None:
        spec = ShellSpec("/bin/bash", "bash", "bash")

        self.assertIs(resolve_shell(spec), spec)

    def test_auto_prefers_pwsh_over_windows_powershell(self) -> None:
        def which(name: str) -> str | None:
            return {"pwsh": r"C:\pwsh\pwsh.exe", "powershell": r"C:\ps\powershell.exe"}.get(name)

        with mock.patch.object(shell_module, "_WINDOWS", True), \
                mock.patch.object(shell_module.shutil, "which", side_effect=which):
            spec = resolve_shell("auto")

        self.assertEqual((spec.name, spec.dialect), ("pwsh", "powershell"))

    def test_auto_falls_back_to_windows_powershell(self) -> None:
        def which(name: str) -> str | None:
            return r"C:\ps\powershell.exe" if name == "powershell" else None

        with mock.patch.object(shell_module, "_WINDOWS", True), \
                mock.patch.object(shell_module.shutil, "which", side_effect=which):
            spec = resolve_shell("auto")

        self.assertEqual(spec.name, "powershell")

    def test_bash_on_windows_never_picks_the_wsl_launcher(self) -> None:
        with mock.patch.dict(shell_module.os.environ, {}, clear=True), \
                mock.patch.object(shell_module.Path, "is_file", return_value=False), \
                mock.patch.object(shell_module.shutil, "which", return_value=r"C:\Windows\System32\bash.exe"):
            self.assertIsNone(shell_module._git_bash())


class BuildTests(unittest.TestCase):
    def test_bash_runs_the_command_with_dash_c(self) -> None:
        spec = ShellSpec("/bin/bash", "bash", "bash")

        self.assertEqual(spec.argv("echo hi | cat"), ["/bin/bash", "-c", "echo hi | cat"])

    def test_powershell_runs_the_command_between_a_prelude_and_an_epilogue(self) -> None:
        spec = ShellSpec("pwsh", "powershell", "pwsh")
        command = "Write-Output 'quoted \"text\" $x' # trailing comment"

        argv = spec.argv(command)

        self.assertEqual(argv[:4], ["pwsh", "-NoLogo", "-NoProfile", "-NonInteractive"])
        self.assertEqual(argv[4], "-Command")
        lines = argv[5].split("\n")
        self.assertEqual(lines[1], command)
        self.assertEqual(lines[2], shell_module._EPILOGUE)

    def test_an_overlong_powershell_command_is_refused(self) -> None:
        spec = ShellSpec("pwsh", "powershell", "pwsh")

        with self.assertRaises(ValueError):
            spec.argv("x" * (shell_module.MAX_WINDOWS_COMMAND_CHARS + 1))

    def test_scrub_removes_the_wrapper_powershell_echoes_into_an_error(self) -> None:
        spec = ShellSpec("pwsh", "powershell", "pwsh")
        echoed = (
            f"{shell_module._PRELUDE}\r\nWrite-Error 'boom'\r\n{shell_module._EPILOGUE} : boom"
        )

        self.assertEqual(spec.scrub_stderr(echoed), "Write-Error 'boom' : boom")
        wrapped = echoed.replace("[Console]::OutputEncoding=$", "[Console]::OutputEncoding=$\r\n")
        self.assertEqual(spec.scrub_stderr(wrapped), "Write-Error 'boom' : boom")
        self.assertEqual(spec.scrub_stderr("plain error"), "plain error")
        self.assertEqual(ShellSpec("b", "bash", "bash").scrub_stderr(echoed), echoed)

    def test_the_command_description_names_the_dialect(self) -> None:
        self.assertIn("bash -c", ShellSpec("b", "bash", "bash").command_description("run"))
        windows = ShellSpec("p", "powershell", "powershell").command_description("run")
        self.assertIn("PowerShell", windows)
        self.assertIn("only on pwsh 7", windows)
        self.assertIn("'&&'", ShellSpec("p", "powershell", "pwsh").command_description("run"))


class CommandEnvironmentTests(unittest.TestCase):
    def test_posix_inherits_the_environment_unchanged(self) -> None:
        with mock.patch.object(shell_module, "_WINDOWS", False):
            self.assertIsNone(shell_module.command_environment())

    def test_windows_defaults_python_io_to_utf8_without_overriding_the_user(self) -> None:
        with mock.patch.object(shell_module, "_WINDOWS", True), \
                mock.patch.dict(shell_module.os.environ, {}, clear=True):
            defaults = shell_module.command_environment()
        self.assertEqual(defaults["PYTHONUTF8"], "1")
        self.assertEqual(defaults["PYTHONIOENCODING"], "utf-8")

        with mock.patch.object(shell_module, "_WINDOWS", True), \
                mock.patch.dict(shell_module.os.environ, {"PYTHONUTF8": "0", "PYTHONIOENCODING": "cp437"}, clear=True):
            explicit = shell_module.command_environment()
        self.assertEqual(explicit["PYTHONUTF8"], "0")
        self.assertEqual(explicit["PYTHONIOENCODING"], "cp437")

    def test_the_inherited_environment_is_copied_not_mutated(self) -> None:
        with mock.patch.object(shell_module, "_WINDOWS", True), \
                mock.patch.dict(shell_module.os.environ, {"KEEP": "1"}, clear=True):
            environment = shell_module.command_environment()
            self.assertNotIn("PYTHONUTF8", shell_module.os.environ)
        self.assertEqual(environment["KEEP"], "1")


@unittest.skipIf(_powershell() is None and support.IS_WINDOWS, "no PowerShell available")
class RedirectedPythonOutputTests(unittest.TestCase):
    """A Python program the agent runs must print any character, as it does on Linux."""

    CODE = "print('héllo → 日本', flush=True)"

    def setUp(self) -> None:
        self._tmp = support.temp_dir()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _without_utf8_defaults(self):
        """Environment as a user who never set Python's UTF-8 variables would have it."""
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("PYTHONUTF8", "PYTHONIOENCODING"):
            os.environ.pop(name, None)

    def test_exec_command_output_is_utf8(self) -> None:
        self._without_utf8_defaults()

        result = executor.run_command(support.python_command(self.CODE), self.root, 60, 1000)

        self.assertEqual(result["status"], "completed", result)
        self.assertEqual(result["exit_code"], 0, result)
        self.assertEqual(result["stdout"].strip(), "héllo → 日本")

    def test_a_background_job_log_is_utf8(self) -> None:
        self._without_utf8_defaults()
        registry = JobRegistry(self.root)
        self.addCleanup(registry.stop_all)

        started = registry.start(support.python_command(self.CODE), "test", ".", self.root)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            result = registry.read(started["job_id"], 0, 1, default_timeout=5, max_output_chars=1000)
            if not result["running"]:
                break

        self.assertEqual(result["exit_code"], 0, result)
        self.assertEqual(result["output"].strip(), "héllo → 日本")


@unittest.skipIf(_powershell() is None, "no PowerShell available")
class PowerShellRoundTripTests(unittest.TestCase):
    """The real wrapper against a real PowerShell: exit codes, encoding and stderr."""

    def _run(self, command: str) -> tuple[int, str, str]:
        process = processes.spawn(
            _powershell().argv(command),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        out, err = process.communicate(timeout=60)
        process.release()
        return process.returncode, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")

    def test_unicode_output_survives_and_the_command_is_not_re_quoted(self) -> None:
        code, out, _ = self._run("Write-Output 'héllo → 日本 \"q\" $notavar'")

        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), 'héllo → 日本 "q" $notavar')

    def test_the_exit_code_of_the_command_is_the_exit_code_of_the_run(self) -> None:
        self.assertEqual(self._run("exit 7")[0], 7)
        self.assertEqual(self._run(support.python_command("import sys; sys.exit(4)"))[0], 4)

    def test_a_terminating_error_fails_with_plain_text_on_stderr(self) -> None:
        code, _, err = self._run("throw 'boom'")

        self.assertEqual(code, 1)
        self.assertIn("boom", err)
        self.assertNotIn("CLIXML", err)

    def test_the_status_is_that_of_the_last_statement(self) -> None:
        self.assertEqual(self._run("Get-Item Z:\\definitely\\missing")[0], 1)
        self.assertEqual(self._run("Get-Item Z:\\definitely\\missing; Write-Output ok")[0], 0)
        failed_native_then_ok = self._run(support.python_command("import sys; sys.exit(5)") + "; Write-Output ok")
        self.assertEqual(failed_native_then_ok[0], 0)
        self.assertEqual(self._run(support.python_command("import sys; sys.exit(5)"))[0], 5)

    def test_stderr_is_plain_text_not_clixml(self) -> None:
        _, _, err = self._run("Get-Item Z:\\definitely\\missing")

        self.assertIn("definitely", err)
        self.assertNotIn("CLIXML", err)

    def test_a_trailing_comment_cannot_swallow_the_exit_code_logic(self) -> None:
        code, _, _ = self._run("Get-Item Z:\\definitely\\missing # trailing comment")

        self.assertEqual(code, 1)

    def test_a_multi_line_command_runs_in_order(self) -> None:
        code, out, _ = self._run("$a = 'one'\nWrite-Output $a\nWrite-Output 'two'")

        self.assertEqual(code, 0)
        self.assertEqual(out.split(), ["one", "two"])

    def test_a_long_command_runs(self) -> None:
        code, out, _ = self._run("$s = '" + "a" * 20_000 + "'; Write-Output $s.Length")

        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "20000")


if __name__ == "__main__":
    unittest.main()
