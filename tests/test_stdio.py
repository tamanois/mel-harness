"""CLI-only Unicode stream configuration, with no real console or network."""

from __future__ import annotations

import io
import unittest
from unittest import mock

from cli import stdio


class StdioTests(unittest.TestCase):
    def test_legacy_output_becomes_utf8_and_handles_lone_surrogates(self) -> None:
        buffers = [io.BytesIO(), io.BytesIO()]
        streams = [io.TextIOWrapper(buffer, encoding="ascii", newline="\n") for buffer in buffers]
        try:
            with mock.patch.object(stdio.sys, "stdout", streams[0]), \
                    mock.patch.object(stdio.sys, "stderr", streams[1]):
                stdio.configure_stdio()
                for stream in streams:
                    stream.write("caf\u00e9 \U0001f600 \ud800\n")
                    stream.flush()
            expected = "caf\u00e9 \U0001f600 ".encode("utf-8") + b"\\ud800\n"
            self.assertEqual([buffer.getvalue() for buffer in buffers], [expected, expected])
        finally:
            for stream in streams:
                stream.close()

    def test_stdin_is_never_reconfigured(self) -> None:
        stdin = mock.Mock()
        with mock.patch.object(stdio.sys, "stdin", stdin), \
                mock.patch.object(stdio.sys, "stdout", io.StringIO()), \
                mock.patch.object(stdio.sys, "stderr", io.StringIO()):
            stdio.configure_stdio()
        stdin.reconfigure.assert_not_called()

    def test_replaced_and_closed_streams_are_tolerated(self) -> None:
        closed = io.TextIOWrapper(io.BytesIO())
        closed.close()
        with mock.patch.object(stdio.sys, "stdout", closed), \
                mock.patch.object(stdio.sys, "stderr", io.StringIO()):
            stdio.configure_stdio()

    def test_failure_on_one_stream_does_not_skip_the_other(self) -> None:
        output = mock.Mock()
        output.reconfigure.side_effect = OSError("unavailable")
        error = mock.Mock()
        with mock.patch.object(stdio.sys, "stdout", output), \
                mock.patch.object(stdio.sys, "stderr", error):
            stdio.configure_stdio()
        error.reconfigure.assert_called_once_with(encoding="utf-8", errors="backslashreplace")


if __name__ == "__main__":
    unittest.main()