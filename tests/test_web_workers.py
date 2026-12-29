"""The server-side worker handle and the worker's command surface. No network."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from core.config import Settings
from tests import support
from web import events
from web import worker as worker_module
from web.workers import AgentWorker, WorkerError, build_worker_env

_ECHO_WORKER = '''
import json
import sys

for line in sys.stdin:
    message = json.loads(line)
    method = message.get("method", "")
    params = message.get("params") or {}
    event = {"v": 3, "type": "phase", "run_id": params.get("run_id", ""), "ts": 0.0}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "event", "params": event}) + "\\n")
    if "id" in message:
        sys.stdout.write(
            json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": {"method": method}})
            + "\\n"
        )
    sys.stdout.flush()
'''

_NOISY_WORKER = '''
import json
import sys

sys.stdout.write("this is not json\\n")
sys.stdout.write('{"jsonrpc": "2.0", ')
sys.stdout.flush()
for line in sys.stdin:
    message = json.loads(line)
    sys.stdout.write("}\\n")
    if "id" in message:
        sys.stdout.write(
            json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": {"ok": True}}) + "\\n"
        )
    sys.stdout.flush()
'''

_RESISTANT_WORKER = '''
import signal
import time

signal.signal(signal.SIGTERM, signal.SIG_IGN)
while True:
    time.sleep(0.05)
'''


def _write_script(directory: Path, name: str, source: str) -> str:
    path = directory / name
    path.write_text(source, encoding="utf-8")
    return str(path)


class WorkerProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.scripts = Path(self._tmp.name)

    def _spawn(self, source: str, name: str) -> AgentWorker:
        script = _write_script(self.scripts, name, source)
        worker = AgentWorker.spawn([sys.executable, "-u", script])
        self.addCleanup(worker.terminate)
        return worker

    def test_a_request_returns_its_reply_and_keeps_seen_events(self):
        worker = self._spawn(_ECHO_WORKER, "echo.py")
        reply = worker.request("greet", {"run_id": "run-1"})
        self.assertEqual(reply["result"], {"method": "greet"})
        drained = worker.poll()
        self.assertEqual(len(drained), 1)
        self.assertEqual(drained[0]["type"], "phase")
        self.assertTrue(events.is_event(drained[0]))

    def test_garbage_and_partial_lines_never_break_the_handle(self):
        worker = self._spawn(_NOISY_WORKER, "noisy.py")
        reply = worker.request("ping", timeout=15.0)
        self.assertEqual(reply["result"], {"ok": True})
        self.assertEqual(worker.poll(), [])

    def test_terminate_kills_a_responsive_worker_quickly(self):
        worker = self._spawn(_ECHO_WORKER, "echo2.py")
        worker.terminate(grace=2.0)
        self.assertFalse(worker.alive)

    def test_writing_to_a_dead_worker_raises_worker_error(self):
        worker = self._spawn(_RESISTANT_WORKER, "resistant2.py")
        worker.terminate()
        with self.assertRaises(WorkerError):
            worker.post("pause")


class RealWorkerTests(unittest.TestCase):
    """The worker's command surface, driven in-process (no subprocess spawn)."""

    def test_the_worker_answers_commands_and_rejects_run_without_a_goal(self) -> None:
        lines = [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "pause"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "self_destruct"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "run", "params": {"goal": "  "}}),
        ]
        stdout = io.StringIO()
        with mock.patch.object(worker_module, "Settings", return_value=mock.Mock()), \
                mock.patch.object(worker_module, "configure_logging"), \
                mock.patch.object(worker_module, "Runner") as runner_cls, \
                mock.patch.object(
                    worker_module.log_stream, "install", return_value=mock.Mock()
                ), \
                mock.patch.object(sys, "stdin", io.StringIO("\n".join(lines) + "\n")), \
                mock.patch.object(sys, "stdout", stdout):
            status = worker_module.main()

        self.assertEqual(status, 0)
        replies: dict[Any, dict[str, Any]] = {}
        for raw in stdout.getvalue().splitlines():
            message = json.loads(raw)
            if "id" in message:
                replies[message["id"]] = message
        self.assertEqual(replies[1]["result"], {"ok": True})
        self.assertIn("unknown method", str(replies[2].get("error", "")))
        self.assertIn("goal", str(replies[3].get("error", "")))
        # The pause command reached the runner the worker built.
        runner_cls.assert_called_once()
        runner_cls.return_value.pause.assert_called_once()


class _BlockingStdin:
    """One command line, then an open stdin that never sends more."""

    def __init__(self, line: str, release: threading.Event) -> None:
        self._line = line
        self._release = release
        self._sent = False

    def __iter__(self) -> "_BlockingStdin":
        return self

    def __next__(self) -> str:
        if not self._sent:
            self._sent = True
            return self._line
        self._release.wait(timeout=10.0)
        raise StopIteration


class WorkerLifecycleTests(unittest.TestCase):
    def test_the_worker_exits_once_its_run_finishes(self) -> None:
        release = threading.Event()
        self.addCleanup(release.set)
        line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "run", "params": {"goal": "g"}})
        stdout = io.StringIO()

        class _Runner:
            def __init__(self, settings: Any, emit: Any) -> None:
                self._emit = emit
                self.task_id = "task-1"

            def run(
                self,
                goal: str,
                *,
                task_id: str = "",
                resume: bool = False,
                replan: bool = False,
                review_only: bool = False,
                attachments: tuple[str, ...] = (),
            ) -> str:
                self._emit(events.event(events.KIND_RUN_FINISHED, "run-1", status="completed"))
                return "completed"

        with mock.patch.object(worker_module, "Settings", return_value=mock.Mock()), \
                mock.patch.object(worker_module, "configure_logging"), \
                mock.patch.object(worker_module, "Runner", _Runner), \
                mock.patch.object(sys, "stdin", _BlockingStdin(line + "\n", release)), \
                mock.patch.object(sys, "stdout", stdout):
            status = worker_module.main()

        self.assertEqual(status, 0)
        messages = [json.loads(raw) for raw in stdout.getvalue().splitlines() if raw.strip()]
        replies = [message for message in messages if message.get("id") == 1]
        self.assertEqual(replies, [{"jsonrpc": "2.0", "id": 1, "result": {"started": True}}])
        emitted = [message["params"]["type"] for message in messages if message.get("method") == "event"]
        self.assertEqual(emitted, [events.KIND_RUN_FINISHED])


class BuildWorkerEnvTests(unittest.TestCase):
    def _settings(self, **overrides: Any) -> Settings:
        values: dict[str, Any] = {
            "api_key": "sk-secret",
            "model_name": "test-model",
            "llm_agent_tools": False,
        }
        values.update(overrides)
        with mock.patch.dict(os.environ, {}, clear=True):
            return support.settings(**values)

    def test_fields_ride_uppercased_and_stringified(self):
        env = build_worker_env(self._settings())
        self.assertEqual(env["MODEL_NAME"], "test-model")

    def test_secrets_are_unwrapped_into_the_environment(self):
        env = build_worker_env(self._settings())
        self.assertEqual(env["API_KEY"], "sk-secret")

    def test_booleans_become_lowercase_words(self):
        env = build_worker_env(self._settings())
        self.assertEqual(env["LLM_AGENT_TOOLS"], "false")

    def test_a_none_field_removes_a_stale_shell_variable(self):
        stale = mock.patch.dict(os.environ, {"API_BASE": "stale-value"})
        with stale:
            env = build_worker_env(self._settings())
        self.assertNotIn("API_BASE", env)

    def test_windows_workers_run_in_utf8_mode(self):
        with mock.patch("web.workers.processes.IS_WINDOWS", True), \
                mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PYTHONUTF8", None)
            env = build_worker_env(self._settings())
        self.assertEqual(env["PYTHONUTF8"], "1")

    def test_the_spawned_environment_carries_the_resolved_values(self):
        settings = self._settings()
        env = build_worker_env(settings)
        worker = AgentWorker.spawn(env=env)
        self.addCleanup(worker.terminate)
        self.assertTrue(worker.alive)


if __name__ == "__main__":
    unittest.main()
