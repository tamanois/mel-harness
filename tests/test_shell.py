import base64
import os
import shutil
import sys
import unittest
from unittest import mock

from tools.execution.shell import ShellSpec, resolve_shell
from tools.execution.executor import run_command


class ShellTests(unittest.TestCase):
    def test_exact_command_is_encoded(self):
        command = "Write-Output 'quotes \" $ ; |';\nWrite-Output 'caf\u00e9'"
        argv = ShellSpec("powershell.exe", "powershell").argv(command)
        script = base64.b64decode(argv[-1]).decode("utf-16-le")
        self.assertIn(base64.b64encode(command.encode("utf-8")).decode("ascii"), script)
        self.assertNotIn("-ExecutionPolicy", argv)
        self.assertLess(script.index("$ProgressPreference='SilentlyContinue'"),
                script.index("New-Object"))

    def test_bash_keeps_command(self):
        self.assertEqual(ShellSpec("/bin/bash", "bash").argv("echo '$x'"), ["/bin/bash", "-c", "echo '$x'"])

    def test_missing_explicit_shell_fails(self):
        with mock.patch("tools.execution.shell.shutil.which", return_value=None):
            with self.assertRaises(FileNotFoundError):
                resolve_shell("pwsh")

    def test_auto_prefers_pwsh_then_powershell_on_windows(self):
        for available in ("pwsh", "powershell"):
            with self.subTest(available=available), \
                 mock.patch("tools.execution.shell.os.name", "nt"), \
                 mock.patch("tools.execution.shell.shutil.which",
                            side_effect=lambda name: name if name == available else None) as which:
                shell = resolve_shell()
                self.assertEqual(shell.executable, available)
                self.assertEqual(shell.dialect, "powershell")
                self.assertEqual(which.call_args_list[0], mock.call("pwsh"))

    def test_auto_keeps_linux_bash(self):
        with mock.patch("tools.execution.shell.os.name", "posix"), \
             mock.patch("tools.execution.shell.shutil.which", return_value="/bin/bash"):
            self.assertEqual(resolve_shell(), ShellSpec("/bin/bash", "bash"))

    def test_native_powershell_commands_keep_unicode_quotes_and_exit_codes(self):
        if os.name != "nt":
            self.skipTest("Native PowerShell integration requires Windows")
        executables = [shutil.which(name) for name in ("pwsh", "powershell")]
        self.assertTrue(any(executables))
        for executable in filter(None, executables):
            with self.subTest(executable=executable):
                shell = resolve_shell(executable)
                text = 'caf\u00e9 \u96ea " $ ; |'
                command = f"[Console]::Write('{text}');\n[Console]::Error.Write('error')"
                result = run_command(command, ".", 10, 100, shell)
                self.assertEqual(result["stdout"], text)
                self.assertEqual(result["stderr"], "error")
                self.assertEqual(result["exit_code"], 0)
                python = sys.executable.replace("'", "''")
                result = run_command(
                    f"& '{python}' -c 'import sys; sys.stderr.write(chr(120)); sys.exit(7)'",
                    ".", 10, 100, shell,
                )
                self.assertEqual(result["exit_code"], 7)
                self.assertEqual(result["stderr"], "x")
                result = run_command("throw 'failure'", ".", 10, 100, shell)
                self.assertEqual(result["exit_code"], 1)
                self.assertIn("failure", result["stderr"])