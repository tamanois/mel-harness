"""Tests for the synchronous stdio MCP client. No network, no subprocess."""

from __future__ import annotations

import json
import signal
import unittest
from unittest import mock

from tools.mcp import McpClient, McpError


class _ScriptedPipe:
    """A fake pipe: readline() pops scripted lines; write() records them."""

    def __init__(self, lines: list[str]) -> None:
        self._lines = list(lines)
        self.writes: list[str] = []

    def readline(self) -> str:
        return self._lines.pop(0) if self._lines else ""

    def write(self, text: str) -> None:
        self.writes.append(text)

    def flush(self) -> None:
        pass

    def fileno(self) -> int:
        return -1


class _FakeProcess:
    # Declared but deliberately unset: the no-pid fallback relies on AttributeError.
    pid: int

    def __init__(self, stdout_lines: list[str]) -> None:
        self.stdout = _ScriptedPipe(stdout_lines)
        self.stdin = _ScriptedPipe([])
        self.stderr = _ScriptedPipe([])
        self.terminated = False
        self.killed = False

    def poll(self):
        return None

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True

    def wait(self, timeout=None):
        return 0


INIT_OK = {
    "jsonrpc": "2.0",
    "id": 1,
    "result": {"capabilities": {}, "serverInfo": {"name": "playwright", "version": "1.0"}},
}


def _spawn(stdout_lines: list[str]) -> tuple[_FakeProcess, McpClient]:
    """Build an McpClient against a scripted fake process (select is stubbed)."""
    proc = _FakeProcess(stdout_lines)
    with mock.patch("tools.mcp.subprocess.Popen", return_value=proc), mock.patch(
        "tools.mcp.select.select", return_value=([proc.stdout], [], [])
    ):
        client = McpClient(["npx", "--yes", "@playwright/mcp@latest"])
    return proc, client


class McpClientTests(unittest.TestCase):
    def setUp(self) -> None:
        # The _ScriptedPipe has fileno() == -1, so keep select.select stubbed for
        # the whole test (not just during construction, where _spawn also stubs it).
        patcher = mock.patch(
            "tools.mcp.select.select",
            side_effect=lambda rlist, wlist, xlist, timeout: (rlist, [], []),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_initialize_then_tools_list(self) -> None:
        tools = [
            {"name": "browser_navigate", "description": "nav", "inputSchema": {"type": "object"}}
        ]
        proc, client = _spawn(
            [
                json.dumps(INIT_OK),
                json.dumps({"jsonrpc": "2.0", "id": 2, "result": {"tools": tools}}),
            ]
        )

        self.assertEqual(client.list_tools(), tools)
        sent = "".join(proc.stdin.writes)
        self.assertIn('"method": "initialize"', sent)
        self.assertIn('"method": "notifications/initialized"', sent)
        self.assertIn('"method": "tools/list"', sent)

    def test_call_returns_the_result(self) -> None:
        result = {"content": [{"type": "text", "text": "hello"}], "isError": False}
        _proc, client = _spawn(
            [
                json.dumps(INIT_OK),
                json.dumps({"jsonrpc": "2.0", "id": 2, "result": result}),
            ]
        )

        self.assertEqual(client.call("browser_navigate", {"url": "https://x"}), result)

    def test_error_response_raises_mcp_error(self) -> None:
        _proc, client = _spawn(
            [
                json.dumps(INIT_OK),
                json.dumps({"jsonrpc": "2.0", "id": 2, "error": {"code": -1, "message": "boom"}}),
            ]
        )

        with self.assertRaises(McpError):
            client.call("browser_navigate", {})

    def test_initialize_error_raises(self) -> None:
        proc = _FakeProcess(
            [json.dumps({"jsonrpc": "2.0", "id": 1, "error": {"code": -1, "message": "no"}})]
        )
        with mock.patch("tools.mcp.subprocess.Popen", return_value=proc), mock.patch(
            "tools.mcp.select.select", return_value=([proc.stdout], [], [])
        ):
            with self.assertRaises(McpError):
                McpClient(["npx", "foo"])

    def test_skips_idless_notifications_before_matching_id(self) -> None:
        tools = [{"name": "t", "description": "", "inputSchema": {"type": "object"}}]
        _proc, client = _spawn(
            [
                json.dumps(INIT_OK),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/logging", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "result": {"tools": tools}}),
            ]
        )

        self.assertEqual(client.list_tools(), tools)

    def test_close_terminates_the_process(self) -> None:
        proc, client = _spawn([json.dumps(INIT_OK)])

        client.close()

        self.assertTrue(proc.terminated)

    def test_close_signals_the_process_group_when_a_pid_exists(self) -> None:
        proc, client = _spawn([json.dumps(INIT_OK)])
        proc.pid = 4242

        with mock.patch("tools.mcp.os.getpgid", return_value=4242) as getpgid, mock.patch(
            "tools.mcp.os.killpg"
        ) as killpg:
            client.close()

        getpgid.assert_called_once_with(4242)
        killpg.assert_called_once_with(4242, signal.SIGTERM)
        # The group signal handled it; the direct terminate() fallback stays unused.
        self.assertFalse(proc.terminated)


if __name__ == "__main__":
    unittest.main()
