import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from cli import setup


class SetupTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / ".env.example").write_bytes(b"MODEL_NAME=example\n")
        python = self.root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        python.parent.mkdir(parents=True)
        python.touch()
        self.python = str(python)

    def test_base_install_uses_requirements_and_creates_config(self):
        with mock.patch.object(setup.subprocess, "run") as run:
            setup.install(self.root)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0], [self.python, "-m", "pip", "install", "-r", str(self.root / "requirements.txt")])
        self.assertTrue(run.call_args.kwargs["check"])
        self.assertEqual((self.root / ".env").read_bytes(), b"MODEL_NAME=example\n")

    def test_existing_config_is_preserved(self):
        (self.root / ".env").write_bytes(b"keep me\n")
        with mock.patch.object(setup.subprocess, "run"):
            setup.install(self.root)
        self.assertEqual((self.root / ".env").read_bytes(), b"keep me\n")

    def test_missing_venv_is_created(self):
        Path(self.python).unlink()
        with mock.patch.object(setup.subprocess, "run") as run:
            setup.install(self.root)
        self.assertEqual(run.call_args_list[0].args[0], [sys.executable, "-m", "venv", str(self.root / ".venv")])

    def test_browser_install_and_scoped_system_ca(self):
        with mock.patch.object(setup.shutil, "which", side_effect=lambda name: name), mock.patch.object(setup.subprocess, "run", return_value=mock.Mock(stdout="v24.15.0\n")) as run, mock.patch.dict(os.environ, {}, clear=True):
            setup.install(self.root, browsers=True, use_system_ca=True)
            self.assertNotIn("NODE_USE_SYSTEM_CA", os.environ)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(commands[2], [self.python, "-m", "playwright", "install", "chromium"])
        self.assertEqual(commands[3][-4:], ["--yes", setup.MCP_PACKAGE, "install-browser", "chrome-for-testing"])
        for call in run.call_args_list:
            self.assertEqual(call.kwargs["env"]["NODE_USE_SYSTEM_CA"], "1")
            self.assertTrue(call.kwargs["check"])

    def test_missing_node_fails_before_install(self):
        with mock.patch.object(setup.shutil, "which", return_value=None), mock.patch.object(setup.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "Node.js 20"):
                setup.install(self.root, browsers=True)
        run.assert_not_called()

    def test_old_node_fails_before_install(self):
        with mock.patch.object(setup.shutil, "which", return_value="node"), mock.patch.object(setup.subprocess, "run", return_value=mock.Mock(stdout="v18.0.0")) as run:
            with self.assertRaisesRegex(RuntimeError, "Node.js 20"):
                setup.install(self.root, browsers=True)
        self.assertEqual(run.call_count, 1)

    def test_failed_install_does_not_report_success_or_create_config(self):
        with mock.patch.object(setup.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "pip")):
            with self.assertRaises(subprocess.CalledProcessError):
                setup.install(self.root)
        self.assertFalse((self.root / ".env").exists())

    def test_main_reports_install_failure(self):
        with mock.patch.object(setup, "install", side_effect=RuntimeError("blocked")):
            self.assertEqual(setup.main([]), 1)