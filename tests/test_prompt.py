"""Tests for the shared bounded terminal read. No real terminal is involved."""

from __future__ import annotations

import io
import unittest
from unittest import mock

from core import prompt


class CanTimeOutTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(prompt, "_WINDOWS", False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_pollable_stdin_reports_true(self) -> None:
        with mock.patch.object(prompt.select, "select", return_value=([], [], [])):
            self.assertTrue(prompt.can_time_out())

    def test_a_stdin_that_cannot_be_polled_reports_false(self) -> None:
        for error in (OSError("not pollable"), ValueError("closed"), AttributeError("no fd")):
            with self.subTest(error=type(error).__name__), \
                    mock.patch.object(prompt.select, "select", side_effect=error):
                self.assertFalse(prompt.can_time_out())


class ReadLineTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(prompt, "_WINDOWS", False)
        patcher.start()
        self.addCleanup(patcher.stop)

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


class WindowsReadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.keyboard = mock.Mock()
        self.keyboard.kbhit.return_value = True
        for target, value in (("_WINDOWS", True), ("msvcrt", self.keyboard), ("_skip_lf", False)):
            patcher = mock.patch.object(prompt, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.stdin = mock.Mock()
        self.stdin.isatty.return_value = True
        patcher = mock.patch.object(prompt.sys, "stdin", self.stdin)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(prompt.sys, "stdout", io.StringIO())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_unicode_editing_and_sequential_crlf(self) -> None:
        self.keyboard.getwch.side_effect = list("caf\u00e9x\b\r\nyes\r")
        self.assertTrue(prompt.can_time_out())
        self.assertEqual(prompt.read_line(10), "caf\u00e9\n")
        self.assertEqual(prompt.read_line(10), "yes\n")

    def test_eof_and_interrupt(self) -> None:
        self.keyboard.getwch.side_effect = ["\x1a", "\x03"]
        self.assertEqual(prompt.read_line(10), "")
        with self.assertRaises(KeyboardInterrupt):
            prompt.read_line(10)

    def test_interrupt_is_not_swallowed_after_extended_key_prefix(self) -> None:
        self.keyboard.getwch.side_effect = ["\x00", "\x03"]
        with self.assertRaises(KeyboardInterrupt):
            prompt.read_line(10)

    def test_unbounded_console_read_still_uses_keyboard_backend(self) -> None:
        self.keyboard.getwch.side_effect = list("yes\r")
        with mock.patch.object(prompt.time, "monotonic", side_effect=AssertionError("no deadline")):
            self.assertEqual(prompt.read_line(0), "yes\n")

    def test_unbounded_redirected_read_preserves_blocking_contract(self) -> None:
        with mock.patch.object(prompt.sys, "stdin", io.StringIO("yes\n")):
            self.assertEqual(prompt.read_line(0), "yes\n")
        self.keyboard.getwch.assert_not_called()

    def test_timeout_does_not_consume_next_answer(self) -> None:
        with mock.patch.object(prompt.time, "monotonic", side_effect=[0, 2]):
            self.assertIsNone(prompt.read_line(1))
        self.keyboard.getwch.assert_not_called()
        self.keyboard.getwch.side_effect = list("yes\r")
        self.assertEqual(prompt.read_line(10), "yes\n")

    def test_non_console_is_unavailable(self) -> None:
        self.stdin.isatty.return_value = False
        self.assertFalse(prompt.can_time_out())
        with self.assertRaises(OSError):
            prompt.read_line(1)

    def test_extended_keys_and_surrogate_pair(self) -> None:
        self.keyboard.getwch.side_effect = ["\x00", "K", "\ud83d", "\ude00", "\r"]
        self.assertEqual(prompt.read_line(10), "\U0001f600\n")
        self.assertEqual(prompt.sys.stdout.getvalue(), "\U0001f600\n")

    def test_key_ready_after_deadline_is_left_for_next_prompt(self) -> None:
        with mock.patch.object(prompt.time, "monotonic", side_effect=[0, 0.5, 1]):
            self.assertIsNone(prompt.read_line(1))
        self.keyboard.getwch.assert_not_called()
        self.keyboard.getwch.side_effect = list("yes\r")
        self.assertEqual(prompt.read_line(10), "yes\n")

    def test_unicode_echo_on_legacy_stream_preserves_input(self) -> None:
        buffer = io.BytesIO()
        output = io.TextIOWrapper(buffer, encoding="ascii", newline="\n")
        self.keyboard.getwch.side_effect = list("caf\u00e9\r")
        with mock.patch.object(prompt.sys, "stdout", output):
            self.assertEqual(prompt.read_line(10), "caf\u00e9\n")
        self.assertEqual(buffer.getvalue(), b"caf\\xe9\n")


if __name__ == "__main__":
    unittest.main()
