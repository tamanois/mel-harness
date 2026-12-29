"""Tests for the cross-platform setup script. Nothing is installed: ``subprocess.run`` is mocked."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cli import setup
from core.config import Settings


class SetupTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        (self.root / ".env.example").write_text("MODEL_NAME=x\n", encoding="utf-8")
        patcher = mock.patch.object(setup, "ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run(self, *argv: str) -> tuple[int, list[list[str]]]:
        commands: list[list[str]] = []

        def fake_run(command: list[str], **_kwargs: object) -> None:
            commands.append(command)
            if command[1:3] == ["-m", "venv"]:
                python = setup.venv_python()
                python.parent.mkdir(parents=True, exist_ok=True)
                python.write_text("", encoding="utf-8")

        with mock.patch.object(setup.subprocess, "run", side_effect=fake_run), \
                mock.patch("builtins.print"):
            return setup.main(list(argv)), commands

    def test_the_interpreter_path_follows_the_platform(self) -> None:
        with mock.patch.object(setup, "_WINDOWS", True):
            self.assertEqual(setup.venv_python(), self.root / ".venv" / "Scripts" / "python.exe")
        with mock.patch.object(setup, "_WINDOWS", False):
            self.assertEqual(setup.venv_python(), self.root / ".venv" / "bin" / "python")

    def test_a_default_run_creates_the_venv_installs_requirements_and_the_env_file(self) -> None:
        code, commands = self._run()

        self.assertEqual(code, 0)
        python = str(setup.venv_python())
        self.assertEqual(commands[0][1:3], ["-m", "venv"])
        self.assertIn([python, "-m", "pip", "install", "-r", "requirements.txt"], commands)
        self.assertEqual((self.root / ".env").read_text(encoding="utf-8"), "MODEL_NAME=x\n")

    def test_an_existing_env_file_is_never_replaced(self) -> None:
        (self.root / ".env").write_text("MODEL_NAME=mine\n", encoding="utf-8")

        self._run()

        self.assertEqual((self.root / ".env").read_text(encoding="utf-8"), "MODEL_NAME=mine\n")

    def test_an_existing_venv_is_reused(self) -> None:
        python = setup.venv_python()
        python.parent.mkdir(parents=True)
        python.write_text("", encoding="utf-8")

        _, commands = self._run()

        self.assertFalse([command for command in commands if command[1:3] == ["-m", "venv"]])

    def test_browsers_and_webui_are_opt_in(self) -> None:
        _, plain = self._run()
        self.assertFalse([command for command in plain if "playwright" in command])

        with mock.patch.object(setup.shutil, "which", side_effect=lambda tool: f"/node/{tool}"):
            code, commands = self._run("--browsers", "--webui")

        self.assertEqual(code, 0)
        python = str(setup.venv_python())
        self.assertIn([python, "-m", "playwright", "install", "chromium"], commands)
        self.assertIn(["/node/npx", "--yes", setup.MCP_PACKAGE, "install-browser", "chrome-for-testing"], commands)
        self.assertIn(["/node/npm", "--prefix", "webui", "run", "build"], commands)

    def test_missing_node_stops_with_a_clear_message(self) -> None:
        with mock.patch.object(setup.shutil, "which", return_value=None), \
                self.assertRaises(SystemExit) as raised:
            self._run("--browsers")

        self.assertIn("npx not found", str(raised.exception))

    def test_a_failing_step_returns_its_exit_code(self) -> None:
        def failing(command: list[str], **_kwargs: object) -> None:
            raise subprocess.CalledProcessError(3, command)

        with mock.patch.object(setup.subprocess, "run", side_effect=failing), \
                mock.patch("builtins.print"), mock.patch("sys.stderr"):
            self.assertEqual(setup.main([]), 3)

    def test_the_pinned_mcp_package_matches_the_default_command(self) -> None:
        self.assertIn(setup.MCP_PACKAGE, Settings.model_fields["browser_mcp_command"].default)

    def test_the_cua_installer_is_the_platforms_official_script(self) -> None:
        with mock.patch.object(setup, "_WINDOWS", True), \
                mock.patch.object(setup.shutil, "which", side_effect=lambda name: "pwsh.exe" if name == "pwsh" else None):
            windows = setup.cua_install_command()
        self.assertEqual(windows[0], "pwsh.exe")
        self.assertEqual(windows[-1], "irm https://cua.ai/driver/install.ps1 | iex")

        with mock.patch.object(setup, "_WINDOWS", False):
            posix = setup.cua_install_command()
        self.assertEqual(posix[:2], ["/bin/bash", "-c"])
        self.assertIn("curl -fsSL https://cua.ai/driver/install.sh", posix[2])

    def test_windows_installs_cua_without_a_permission_step(self) -> None:
        with mock.patch.object(setup, "_WINDOWS", True), \
                mock.patch.object(setup.shutil, "which", return_value="cua-driver.exe"):
            _, commands = self._run("--step", "cua")

        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0][-1], "irm https://cua.ai/driver/install.ps1 | iex")

    def test_posix_grants_permissions_after_installing_cua(self) -> None:
        with mock.patch.object(setup, "_WINDOWS", False), \
                mock.patch.object(setup.shutil, "which", return_value="/usr/local/bin/cua-driver"):
            _, commands = self._run("--step", "cua")

        self.assertEqual(commands[-1], ["/usr/local/bin/cua-driver", "permissions", "grant"])

    def test_the_cua_flag_adds_the_install_to_a_full_setup(self) -> None:
        with mock.patch.object(setup.shutil, "which", return_value=None):
            _, commands = self._run("--cua")

        self.assertTrue([command for command in commands if "install" in command[-1] and "cua.ai" in command[-1]])

    def test_doctor_runs_the_driver_checks_and_explains_a_missing_driver(self) -> None:
        with mock.patch.object(setup.shutil, "which", return_value="/bin/cua-driver"):
            _, commands = self._run("--step", "doctor")
        self.assertEqual(commands, [["/bin/cua-driver", "doctor"], ["/bin/cua-driver", "call", "list_apps"]])

        with mock.patch.object(setup.shutil, "which", return_value=None), \
                self.assertRaises(SystemExit) as raised:
            self._run("--step", "doctor")
        self.assertIn("cua-driver not found", str(raised.exception))

    def test_a_step_runs_alone_and_the_web_build_is_skipped_when_present(self) -> None:
        _, commands = self._run("--step", "env")
        self.assertEqual(commands, [])
        self.assertTrue((self.root / ".env").exists())

        (self.root / "webui" / "dist").mkdir(parents=True)
        _, commands = self._run("--step", "webui-if-missing")
        self.assertEqual(commands, [])

    def test_the_makefile_delegates_every_action_to_the_setup_script(self) -> None:
        makefile = (Path(__file__).resolve().parent.parent / "Makefile").read_text(encoding="utf-8")
        for step in ("venv", "install", "browsers", "cua", "doctor", "env", "webui", "webui-if-missing"):
            self.assertIn(f"--step {step}", makefile)
        for posix_only in ("/bin/bash", "curl ", "test -", "cp .env"):
            self.assertNotIn(posix_only, makefile)


if __name__ == "__main__":
    unittest.main()
