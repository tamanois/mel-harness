"""Tests for the shared bounded terminal read. No real terminal is involved."""

from __future__ import annotations

import io
import sys
import unittest
from unittest import mock

from core import prompt


class _PosixPromptCase(unittest.TestCase):
    """The ``select``-based path, forced on so it is exercised on Windows too."""

    def setUp(self) -> None:
        patcher = mock.patch.object(prompt, "_WINDOWS", False)
        patcher.start()
        self.addCleanup(patcher.stop)


class CanTimeOutTests(_PosixPromptCase):
    def test_a_pollable_stdin_reports_true(self) -> None:
        with mock.patch.object(prompt.select, "select", return_value=([], [], [])):
            self.assertTrue(prompt.can_time_out())

    def test_a_stdin_that_cannot_be_polled_reports_false(self) -> None:
        for error in (OSError("not pollable"), ValueError("closed"), AttributeError("no fd")):
            with self.subTest(error=type(error).__name__), \
                    mock.patch.object(prompt.select, "select", side_effect=error):
                self.assertFalse(prompt.can_time_out())


class ReadLineTests(_PosixPromptCase):
    def _read(self, timeout: int, ready: bool, stdin: io.StringIO) -> str | None:
        handles = [prompt.sys.stdin] if ready else []
        with mock.patch.object(prompt.sys, "stdin", stdin), \
                mock.patch.object(
                    prompt.select, "select", return_value=(handles, [], [])
                ):
            return prompt.read_line(timeout)

    def test_a_ready_stdin_returns_the_typed_line(self) -> None:
        self.assertEqual(self._read(30, True, io.StringIO("2\n")), "2\n")

    def test_a_closed_stdin_returns_an_empty_string(self) -> None:
        self.assertEqual(self._read(30, True, io.StringIO("")), "")

    def test_no_readiness_returns_none(self) -> None:
        self.assertIsNone(self._read(30, False, io.StringIO("2\n")))

    def test_a_zero_timeout_blocks_instead_of_polling(self) -> None:
        with mock.patch.object(prompt.sys, "stdin", io.StringIO("y\n")), \
                mock.patch.object(
                    prompt.select, "select", side_effect=AssertionError("must not poll")
                ):
            self.assertEqual(prompt.read_line(0), "y\n")

    def test_an_unreadable_stdin_propagates_so_the_caller_can_report_it(self) -> None:
        with mock.patch.object(prompt.sys, "stdin", io.StringIO("y\n")), \
                mock.patch.object(prompt.select, "select", side_effect=OSError("gone")):
            with self.assertRaises(OSError):
                prompt.read_line(30)


class _FakeConsole:
    """Stands in for ``msvcrt``: a queue of keystrokes."""

    def __init__(self, keys: str) -> None:
        self.keys = list(keys)

    def kbhit(self) -> bool:
        return bool(self.keys)

    def getwch(self) -> str:
        return self.keys.pop(0)


class WindowsConsoleTests(unittest.TestCase):
    """The console path, driven through a fake ``msvcrt`` so it runs on any platform."""

    def _read(self, keys: str, timeout: int = 30) -> str | None:
        console = _FakeConsole(keys)
        with mock.patch.dict(sys.modules, {"msvcrt": console}), \
                mock.patch.object(prompt, "_WINDOWS", True), \
                mock.patch.object(prompt.sys, "stdout", io.StringIO()):
            return prompt.read_line(timeout)

    def test_a_typed_line_is_returned_with_its_newline(self) -> None:
        self.assertEqual(self._read("yes\r"), "yes\n")

    def test_backspace_edits_the_line(self) -> None:
        self.assertEqual(self._read("ab\bc\r"), "ac\n")

    def test_arrow_keys_are_ignored(self) -> None:
        self.assertEqual(self._read("y\xe0Hn\r"), "yn\n")

    def test_ctrl_c_interrupts(self) -> None:
        with self.assertRaises(KeyboardInterrupt):
            self._read("a\x03")

    def test_ctrl_z_on_an_empty_line_is_end_of_input(self) -> None:
        self.assertEqual(self._read("\x1a"), "")

    def test_silence_expires_to_none(self) -> None:
        console = _FakeConsole("")
        with mock.patch.dict(sys.modules, {"msvcrt": console}), \
                mock.patch.object(prompt, "_WINDOWS", True), \
                mock.patch.object(prompt.time, "monotonic", side_effect=[0.0, 99.0]):
            self.assertIsNone(prompt.read_line(30))

    def test_only_a_console_stdin_can_time_out(self) -> None:
        stdin = mock.Mock()
        with mock.patch.object(prompt, "_WINDOWS", True), \
                mock.patch.object(prompt.sys, "stdin", stdin):
            stdin.isatty.return_value = True
            self.assertTrue(prompt.can_time_out())
            stdin.isatty.return_value = False
            self.assertFalse(prompt.can_time_out())


if __name__ == "__main__":
    unittest.main()
