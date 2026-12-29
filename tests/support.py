"""Shared test helpers.

:func:`settings` builds a validated :class:`Settings` without pydantic-settings
rebuilding its CLI argument parser on every call.
``Settings`` enables ``cli_parse_args`` (needed by the real entry points), so each
plain ``Settings(...)`` re-registers an argparse parser for ~140 fields (~30 ms);
one reusable ``CliSettingsSource`` brings a construction down to ~9 ms with the
same validation, which matters because the unit suite builds hundreds of Settings.

The rest keep process, symlink and temp-directory tests portable between Linux and
Windows: commands that run under both bash and PowerShell, a fake Job Object layer
for tests that mock ``Popen``, and skips for capabilities a machine may lack.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock

from pydantic_settings.sources.providers.cli import CliSettingsSource

from core.config import Settings

IS_WINDOWS = os.name == "nt"

#: Built once per process; the CLI source parses the per-call args, so it is safe to
#: reuse across constructions (and tests pass no CLI args at all).
_CLI_SOURCE = CliSettingsSource(Settings, cli_parse_args=[])


def settings(**values: Any) -> Settings:
    """``Settings(...)`` for tests: same validation, no CLI parser rebuilt per call.

    Callers still clear the environment (``mock.patch.dict(os.environ, {}, clear=True)``)
    so a developer's exported ``.env`` values cannot leak in; pass ``_env_file=...``
    explicitly when a test needs a dotenv file.
    """
    return Settings(_env_file=None, _cli_settings_source=_CLI_SOURCE, **values)


def python_command(code: str) -> str:
    """A shell command running ``code`` with this interpreter, valid in bash and PowerShell.

    ``code`` must not contain double quotes, ``$`` or backticks.
    """
    call = f"'{sys.executable}' -c \"{code}\""
    return f"& {call}" if IS_WINDOWS else call


def python_script_command(script: Any, *arguments: Any) -> str:
    """A shell command running ``script`` (a file) with this interpreter and ``arguments``."""
    parts = " ".join(f"'{part}'" for part in (sys.executable, script, *arguments))
    return f"& {parts}" if IS_WINDOWS else parts


def pid_alive(pid: int) -> bool:
    """Whether a process with this pid is still running."""
    if not IS_WINDOWS:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = ctypes.c_void_p
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))
        return code.value == 259  # STILL_ACTIVE
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))


def fake_job_objects(testcase: unittest.TestCase) -> None:
    """On Windows, stub the Job Object layer so a mocked ``Popen`` can be "spawned".

    A mocked process has no real pid to assign to a job; elsewhere this is a no-op.
    """
    if not IS_WINDOWS:
        return
    patcher = mock.patch("core.winproc.Job")
    patcher.start()
    testcase.addCleanup(patcher.stop)


def make_symlink(testcase: unittest.TestCase, target: Any, link: Any, **kwargs: Any) -> None:
    """``os.symlink`` that skips the test when this machine may not create symlinks."""
    try:
        os.symlink(target, link, **kwargs)
    except (OSError, NotImplementedError) as exc:
        testcase.skipTest(f"symlinks are not available here: {exc}")


def temp_dir() -> tempfile.TemporaryDirectory:
    """A temp directory whose cleanup tolerates handles Windows keeps open a moment (Chroma)."""
    return tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
