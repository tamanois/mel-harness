"""Synchronous MCP tests with mocked pipes and real local subprocesses; no network."""

from __future__ import annotations

import json
import tempfile
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

from tools.mcp import McpClient, McpError
from tools.execution.processes import process_identity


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

    def write(self, data: bytes) -> int:
        self.writes.append(data)
        return len(data)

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


INIT_OK = {
    "jsonrpc": "2.0",
    "id": 1,
    "result": {"capabilities": {}, "serverInfo": {"name": "playwright", "version": "1.0"}},
}


def _spawn(stdout_lines: list[str]) -> tuple[_FakeProcess, McpClient]:
    """Build an McpClient against scripted binary pipes."""
    proc = _FakeProcess(stdout_lines)
    with mock.patch("tools.mcp.spawn_process", return_value=proc):
        client = McpClient(["npx", "--yes", "@playwright/mcp@0.0.86"])
    return proc, client


class McpIntegrationTests(unittest.TestCase):
    def _client(self, script: str, timeout: float = 2) -> McpClient:
        client = McpClient([sys.executable, "-u", "-c", script], timeout=timeout)
        self.addCleanup(client.close)
        return client

    def _assert_closed(self, client: McpClient) -> None:
        self.assertFalse(client.alive)
        self.assertIsNotNone(client._proc.poll())
        self.assertFalse(client._reader.is_alive())
        self.assertFalse(client._writer.is_alive())

    def test_worker_start_failures_close_owned_process_without_joining_unstarted_workers(self) -> None:
        from tools import mcp as module

        start_worker = module.threading.Thread.start
        join_worker = module.threading.Thread.join
        spawn_owned = module.spawn_process
        script = (
            "import subprocess, sys, threading\n"
            "child = subprocess.Popen([sys.executable, '-c', "
            "'import threading; threading.Event().wait()'], "
            "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            "print(child.pid, flush=True)\n"
            "threading.Event().wait()\n"
        )
        for failed_start in (1, 2):
            with self.subTest(failed_start=failed_start):
                failure = RuntimeError("injected worker start failure")
                started_workers = []
                child_pids = []

                def start(worker):
                    if len(started_workers) + 1 == failed_start:
                        raise failure
                    start_worker(worker)
                    started_workers.append(worker)

                def spawn(*args, **kwargs):
                    process = spawn_owned(*args, **kwargs)
                    self.addCleanup(module.close_process, process)
                    ready = module.threading.Thread(
                        target=lambda: child_pids.append(int(process.stdout.readline())), daemon=True)
                    start_worker(ready)
                    join_worker(ready, timeout=2)
                    self.assertFalse(ready.is_alive(), "local child did not report readiness")
                    self.assertEqual(len(child_pids), 1)
                    self.assertIsNotNone(process_identity(child_pids[0]))
                    return process

                with mock.patch.object(module, "spawn_process", side_effect=spawn), \
                        mock.patch.object(module.threading.Thread, "start", autospec=True,
                                          side_effect=start) as starts, \
                        mock.patch.object(module.threading.Thread, "join", autospec=True,
                                          side_effect=join_worker) as joins, \
                        mock.patch.object(module, "terminate_process_tree",
                                          wraps=module.terminate_process_tree) as terminate, \
                        mock.patch.object(module, "close_process", wraps=module.close_process) as release, \
                        mock.patch.object(module.McpClient, "_initialize") as initialize, \
                        mock.patch.object(module.McpClient, "close", autospec=True,
                                          side_effect=module.McpClient.close) as close:
                    with self.assertRaises(RuntimeError) as raised:
                        self._client(script)

                self.assertIs(raised.exception, failure)
                self.assertEqual(starts.call_count, failed_start)
                close.assert_called_once()
                client = close.call_args.args[0]
                terminate.assert_called_once_with(client._proc, force=True)
                release.assert_called_once_with(client._proc)
                initialize.assert_not_called()
                self.assertEqual(joins.call_args_list,
                                 [mock.call(worker, timeout=1) for worker in started_workers])
                self.assertTrue(client._proc._closed)
                self.assertIsNone(process_identity(client._proc.pid))
                self.assertIsNone(process_identity(child_pids[0]))
                self.assertTrue(client._proc.stdin.closed)
                self.assertTrue(client._proc.stdout.closed)
                self._assert_closed(client)

    def test_handshake_eof_timeout_and_oversized_frame_cleanup(self) -> None:
        scripts = [
            "import sys; sys.exit(0)",
            "import sys; sys.stdin.read()",
            "import sys; sys.stdout.write('x' * 4097); sys.stdout.flush(); sys.stdin.read()",
            "import sys; sys.stdout.write('{}'); sys.stdout.flush()",
        ]
        from tools import mcp as module

        for script in scripts:
            with self.subTest(script=script), mock.patch.object(module, "_MAX_FRAME", 4096), \
                    mock.patch.object(module.McpClient, "close", autospec=True,
                                      side_effect=module.McpClient.close) as close:
                with self.assertRaises(McpError):
                    self._client(script, timeout=0.5)
                self._assert_closed(close.call_args.args[0])

    def test_notifications_do_not_extend_request_deadline(self) -> None:
        script = '''
import json, sys, threading
request = json.loads(sys.stdin.readline())
print(json.dumps({'id': request['id'], 'result': {}}), flush=True)
sys.stdin.readline()
sys.stdin.readline()
while True:
    print(json.dumps({'method': 'notifications/progress'}), flush=True)
    threading.Event().wait(0.01)
'''
        client = self._client(script, timeout=0.5)
        started = time.monotonic()
        with self.assertRaises(McpError):
            client.list_tools()
        self.assertLess(time.monotonic() - started, 3)
        self._assert_closed(client)

    def test_post_handshake_bad_frames_close_transport(self) -> None:
        from tools import mcp as module

        for frame in ("not-json\\n", "[]\\n", "x" * 4097, "{}"):
            with self.subTest(frame=frame[:20]):
                script = f'''
import json, sys
request = json.loads(sys.stdin.readline())
print(json.dumps({{'id': request['id'], 'result': {{}}}}), flush=True)
sys.stdin.readline()
sys.stdin.readline()
sys.stdout.write({frame!r}.replace('\\\\n', '\\n'))
sys.stdout.flush()
'''
                with mock.patch.object(module, "_MAX_FRAME", 4096):
                    client = self._client(script)
                    with self.assertRaises(McpError):
                        client.list_tools()
                self._assert_closed(client)

    def test_blocked_large_write_is_bounded_and_workers_close(self) -> None:
        script = '''
import json, sys
request = json.loads(sys.stdin.readline())
print(json.dumps({'id': request['id'], 'result': {}}), flush=True)
sys.stdin.readline()
import threading
threading.Event().wait()
'''
        client = self._client(script, timeout=0.5)
        with self.assertRaises(McpError):
            client.call("large", {"data": "x" * 1000000})
        self._assert_closed(client)

    def test_fragmented_unicode_and_unsupported_server_request(self) -> None:
        script = '''
import json, sys
for line in sys.stdin:
    request = json.loads(line)
    if 'method' not in request or 'id' not in request:
        continue
    if request['method'] == 'tools/call':
        print(json.dumps({'id': 'server', 'method': 'unsupported'}), flush=True)
        reply = json.loads(sys.stdin.readline())
        result = {'content': [{'type': 'text', 'text': chr(233)}], 'code': reply['error']['code']}
    else:
        result = {'tools': []}
    data = (json.dumps({'id': request['id'], 'result': result}, ensure_ascii=False) + '\\n').encode()
    for byte in data:
        sys.stdout.buffer.write(bytes([byte]))
        sys.stdout.buffer.flush()
'''
        client = self._client(script)
        result = client.call("local", {})
        self.assertEqual(result["content"][0]["text"], chr(233))
        self.assertEqual(result["code"], -32601)
        client.close()
        self._assert_closed(client)

    def test_owned_descendant_closes_after_launcher_exits(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            marker = Path(root) / "child.json"
            child = "import threading; threading.Event().wait()"
            script = f'''
import json, subprocess, sys
child = subprocess.Popen([sys.executable, '-c', {child!r}], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
with open({str(marker)!r}, 'w') as output:
    json.dump(child.pid, output)
for line in sys.stdin:
    request = json.loads(line)
    if 'id' in request:
        print(json.dumps({{'id': request['id'], 'result': {{'tools': []}}}}), flush=True)
        if request['method'] == 'tools/list':
            break
'''
            client = self._client(script)
            self.assertEqual(client.list_tools(), [])
            pid = json.loads(marker.read_text())
            self.assertIsNotNone(process_identity(pid))
            client._proc.wait(timeout=2)
            client.close()
            self.assertIsNone(process_identity(pid))
            self._assert_closed(client)

    def test_local_server_round_trip(self) -> None:
        script = """
import json, sys
for line in sys.stdin:
    request = json.loads(line)
    if 'id' not in request:
        continue
    result = {'tools': []} if request['method'] == 'tools/list' else {}
    print(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': result}), flush=True)
"""
        client = McpClient([sys.executable, "-u", "-c", script], timeout=2)
        try:
            self.assertEqual(client.list_tools(), [])
        finally:
            client.close()
        self.assertIsNotNone(client._proc.poll())


class McpClientTests(unittest.TestCase):
    def setUp(self) -> None:
        for name, action in (("terminate_process_tree", lambda proc, **kwargs: proc.terminate()),
                             ("close_process", lambda proc: None)):
            patcher = mock.patch("tools.mcp." + name, side_effect=action)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _spawn(self, lines: list[str]) -> tuple[_FakeProcess, McpClient]:
        proc, client = _spawn(lines)
        self.addCleanup(client.close)
        return proc, client

    def test_invalid_timeouts_do_not_spawn(self) -> None:
        for timeout in (0, -1, float("inf"), float("nan")):
            with self.subTest(timeout=timeout), mock.patch("tools.mcp.spawn_process") as spawn:
                with self.assertRaises(ValueError):
                    McpClient([sys.executable], timeout=timeout)
                spawn.assert_not_called()

    def test_initialize_then_tools_list(self) -> None:
        tools = [
            {"name": "browser_navigate", "description": "nav", "inputSchema": {"type": "object"}}
        ]
        proc, client = self._spawn(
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
        _proc, client = self._spawn(
            [
                json.dumps(INIT_OK),
                json.dumps({"jsonrpc": "2.0", "id": 2, "result": result}),
            ]
        )

        self.assertEqual(client.call("browser_navigate", {"url": "https://x"}), result)

    def test_error_response_raises_mcp_error(self) -> None:
        _proc, client = self._spawn(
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
        with mock.patch("tools.mcp.spawn_process", return_value=proc):
            with self.assertRaises(McpError):
                McpClient(["npx", "foo"])

        # A failed handshake must not leave the server running with no owner.
        self.assertTrue(proc.terminated)

    def test_skips_idless_notifications_before_matching_id(self) -> None:
        tools = [{"name": "t", "description": "", "inputSchema": {"type": "object"}}]
        _proc, client = self._spawn(
            [
                json.dumps(INIT_OK),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/logging", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "result": {"tools": tools}}),
            ]
        )

        self.assertEqual(client.list_tools(), tools)

    def test_a_buffered_second_message_does_not_need_select(self) -> None:
        # A response that arrives in the same OS read as a notification stays in
        # the client's own buffer; it must not be hidden behind select().
        tools = [{"name": "t", "description": "", "inputSchema": {"type": "object"}}]
        two_messages = (
            json.dumps(INIT_OK)
            + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 2, "result": {"tools": tools}})
            + "\n"
        )
        _proc, client = self._spawn([two_messages])

        self.assertEqual(client.list_tools(), tools)
        client.close()

    def test_popen_uses_devnull_stderr_and_the_given_cwd(self) -> None:
        proc = _FakeProcess([json.dumps(INIT_OK)])
        with mock.patch("tools.mcp.spawn_process", return_value=proc) as popen:
            client = McpClient(["npx"], cwd="/tmp/agent")
        client.close()

        kwargs = popen.call_args.kwargs
        self.assertIs(kwargs["stderr"], subprocess.DEVNULL)
        self.assertEqual(kwargs["cwd"], "/tmp/agent")
        self.assertEqual(kwargs["bufsize"], 0)

    def test_close_terminates_the_process(self) -> None:
        proc, client = self._spawn([json.dumps(INIT_OK)])

        client.close()

        self.assertTrue(proc.terminated)

    def test_close_uses_shared_process_cleanup_once(self) -> None:
        proc, client = self._spawn([json.dumps(INIT_OK)])
        with mock.patch("tools.mcp.terminate_process_tree") as terminate, mock.patch(
            "tools.mcp.close_process"
        ) as close:
            client.close()
            client.close()
        terminate.assert_called_once_with(proc, force=True)
        close.assert_called_once_with(proc)


if __name__ == "__main__":
    unittest.main()
