"""Tests for the synchronous stdio MCP client: scripted fakes plus a few real child processes."""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

from tests import support
from tools.mcp import McpClient, McpError
from core.cancel import CancelScope


class _ScriptedPipe:
    """A fake binary pipe: read() pops scripted chunks; write() records bytes."""

    def __init__(self, lines: list[str]) -> None:
        # MCP messages are newline-delimited; scripted messages without one get it.
        self._chunks = [
            (line if line.endswith("\n") else line + "\n").encode("utf-8")
            for line in lines
        ]
        self.writes: list[bytes] = []

    def read(self, _size: int) -> bytes:
        return self._chunks.pop(0) if self._chunks else b""

    def write(self, data: bytes) -> None:
        self.writes.append(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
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


def _was_stopped(proc: _FakeProcess) -> bool:
    """A fake with no pid is stopped by ``terminate()`` on POSIX and by ``kill()`` on Windows."""
    return proc.killed if support.IS_WINDOWS else proc.terminated


INIT_OK = {
    "jsonrpc": "2.0",
    "id": 1,
    "result": {"capabilities": {}, "serverInfo": {"name": "playwright", "version": "1.0"}},
}


def _spawn(stdout_lines: list[str]) -> tuple[_FakeProcess, McpClient]:
    """Build an McpClient against a scripted fake process (readiness is stubbed)."""
    proc = _FakeProcess(stdout_lines)
    with mock.patch("tools.mcp.processes.spawn", return_value=proc), mock.patch(
        "tools.mcp.wait_readable", return_value=True
    ):
        client = McpClient(["npx", "--yes", "@playwright/mcp@0.0.86"])
    return proc, client


class McpClientTests(unittest.TestCase):
    def setUp(self) -> None:
        # The _ScriptedPipe has fileno() == -1, so keep the readiness wait stubbed for
        # the whole test (not just during construction, where _spawn also stubs it).
        patcher = mock.patch("tools.mcp.wait_readable", return_value=True)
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
        sent = b"".join(proc.stdin.writes).decode("utf-8")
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

    def test_initialize_error_raises_and_closes_the_server(self) -> None:
        proc = _FakeProcess(
            [json.dumps({"jsonrpc": "2.0", "id": 1, "error": {"code": -1, "message": "no"}})]
        )
        with mock.patch("tools.mcp.processes.spawn", return_value=proc), mock.patch(
            "tools.mcp.wait_readable", return_value=True
        ):
            with self.assertRaises(McpError):
                McpClient(["npx", "foo"])

        # A failed handshake must not leave the server running with no owner.
        self.assertTrue(_was_stopped(proc))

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

    def test_a_buffered_second_message_does_not_need_a_readiness_wait(self) -> None:
        # A response that arrives in the same OS read as a notification stays in
        # the client's own buffer; it must not be hidden behind the readiness wait.
        tools = [{"name": "t", "description": "", "inputSchema": {"type": "object"}}]
        two_messages = (
            json.dumps(INIT_OK)
            + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 2, "result": {"tools": tools}})
            + "\n"
        )
        _proc, client = _spawn([two_messages])

        with mock.patch("tools.mcp.wait_readable", side_effect=AssertionError("wait called")):
            self.assertEqual(client.list_tools(), tools)

    def test_popen_uses_devnull_stderr_and_the_given_cwd(self) -> None:
        proc = _FakeProcess([json.dumps(INIT_OK)])
        with mock.patch("tools.mcp.processes.spawn", return_value=proc) as spawn, mock.patch(
            "tools.mcp.wait_readable", return_value=True
        ):
            McpClient(["npx"], cwd="/tmp/agent")

        kwargs = spawn.call_args.kwargs
        self.assertIs(kwargs["stderr"], subprocess.DEVNULL)
        self.assertEqual(kwargs["cwd"], "/tmp/agent")
        self.assertEqual(kwargs["bufsize"], 0)
        self.assertIsNone(kwargs["env"])

    def test_extra_environment_is_layered_over_the_inherited_one(self) -> None:
        proc = _FakeProcess([json.dumps(INIT_OK)])
        with mock.patch("tools.mcp.processes.spawn", return_value=proc) as spawn, mock.patch(
            "tools.mcp.wait_readable", return_value=True
        ):
            McpClient(["cua-driver", "mcp"], env={"CUA_FLAG": "1"})

        environment = spawn.call_args.kwargs["env"]
        self.assertEqual(environment["CUA_FLAG"], "1")
        self.assertIn("PATH", {name.upper() for name in environment})

    def test_close_terminates_the_process(self) -> None:
        proc, client = _spawn([json.dumps(INIT_OK)])

        client.close()

        self.assertTrue(_was_stopped(proc))

    @unittest.skipIf(support.IS_WINDOWS, "POSIX process groups")
    def test_close_signals_the_process_group_when_a_pid_exists(self) -> None:
        proc, client = _spawn([json.dumps(INIT_OK)])
        proc.pid = 4242

        with mock.patch("core.processes.os.getpgid", return_value=4242) as getpgid, mock.patch(
            "core.processes.os.killpg"
        ) as killpg:
            client.close()

        getpgid.assert_called_once_with(4242)
        killpg.assert_called_once_with(4242, signal.SIGTERM)
        # The group signal handled it; the direct terminate() fallback stays unused.
        self.assertFalse(proc.terminated)

    def test_a_run_stop_kills_the_server_during_a_blocked_call(self) -> None:
        scope = CancelScope()
        proc = _FakeProcess([json.dumps(INIT_OK)])
        with mock.patch("tools.mcp.processes.spawn", return_value=proc), mock.patch(
            "tools.mcp.wait_readable", return_value=True
        ):
            client = McpClient(["npx"], cancel=scope)

        scope.cancel()

        # No pid on the fake: the group signal cannot resolve, so the fallback kill runs.
        self.assertTrue(proc.killed)
        client.close()  # idempotent after the cancel kill

    def test_close_unregisters_from_the_scope(self) -> None:
        scope = CancelScope()
        proc = _FakeProcess([json.dumps(INIT_OK)])
        with mock.patch("tools.mcp.processes.spawn", return_value=proc), mock.patch(
            "tools.mcp.wait_readable", return_value=True
        ):
            client = McpClient(["npx"], cancel=scope)

        client.close()
        proc.killed = False
        scope.cancel()

        self.assertFalse(proc.killed)


_ECHO_SERVER = """\
import json, sys
for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message:
        continue
    method = message["method"]
    if method == "initialize":
        result = {"capabilities": {}}
    elif method == "tools/list":
        result = {"tools": [{"name": "echo", "description": "", "inputSchema": {"type": "object"}}]}
    else:
        result = {"content": [{"type": "text", "text": json.dumps(message["params"]["arguments"])}]}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}) + "\\n")
    sys.stdout.flush()
"""


class RealProcessTests(unittest.TestCase):
    """The client against a real child process, so pipes and teardown are exercised for real."""

    def setUp(self) -> None:
        self._tmp = support.temp_dir()
        self.addCleanup(self._tmp.cleanup)
        self.script = Path(self._tmp.name) / "server.py"
        self.script.write_text(_ECHO_SERVER, encoding="utf-8")

    def test_a_round_trip_over_real_pipes(self) -> None:
        client = McpClient([sys.executable, str(self.script)], timeout=20)
        self.addCleanup(client.close)

        self.assertEqual([tool["name"] for tool in client.list_tools()], ["echo"])
        result = client.call("echo", {"value": "héllo → 日本"})
        self.assertEqual(json.loads(result["content"][0]["text"]), {"value": "héllo → 日本"})

    def test_close_ends_the_server(self) -> None:
        client = McpClient([sys.executable, str(self.script)], timeout=20)
        pid = client._proc.pid  # noqa: SLF001

        client.close()

        self.assertFalse(support.pid_alive(pid))

    def test_a_silent_server_times_out_and_closes(self) -> None:
        silent = Path(self._tmp.name) / "silent.py"
        silent.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")

        with self.assertRaises(McpError):
            McpClient([sys.executable, str(silent)], timeout=1.0)

    def test_a_run_stop_kills_a_server_that_is_blocked(self) -> None:
        scope = CancelScope()
        client = McpClient([sys.executable, str(self.script)], timeout=20, cancel=scope)
        pid = client._proc.pid  # noqa: SLF001

        scope.cancel()

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and support.pid_alive(pid):
            time.sleep(0.05)
        self.assertFalse(support.pid_alive(pid))
        client.close()


if __name__ == "__main__":
    unittest.main()
