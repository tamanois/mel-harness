"""Tests for the shared bounded terminal read. No real terminal is involved."""

from __future__ import annotations

import io
import unittest
from unittest import mock

from core import prompt


class CanTimeOutTests(unittest.TestCase):
    def test_a_pollable_stdin_reports_true(self) -> None:
        with mock.patch.object(prompt.select, "select", return_value=([], [], [])):
            self.assertTrue(prompt.can_time_out())

    def test_a_stdin_that_cannot_be_polled_reports_false(self) -> None:
        for error in (OSError("not pollable"), ValueError("closed"), AttributeError("no fd")):
            with self.subTest(error=type(error).__name__), \
                    mock.patch.object(prompt.select, "select", side_effect=error):
                self.assertFalse(prompt.can_time_out())


class ReadLineTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
