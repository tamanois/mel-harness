"""The worker's log bridge: line formatting, log events, per-run tee file. No network."""

from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path
from typing import Any

from agents.tasks import RUNS_DIR, RUNTIME_DIR, TASKS_DIR
from web import events, log_stream


def _record(message: str, level: int = logging.INFO, name: str = "agent.runner") -> logging.LogRecord:
    return logging.LogRecord(name, level, __file__, 1, message, None, None)


class FormatRecordTests(unittest.TestCase):
    def test_carries_time_level_logger_and_message(self):
        line = log_stream.format_record(_record("hello there", logging.WARNING))
        self.assertIn("WARNING", line)
        self.assertIn("agent.runner", line)
        self.assertTrue(line.endswith("hello there"))

    def test_overlong_lines_are_truncated(self):
        line = log_stream.format_record(_record("x" * (log_stream.MAX_LINE_CHARS + 10)))
        self.assertEqual(line.count("x"), log_stream.MAX_LINE_CHARS)
        self.assertTrue(line.endswith("…"))

    def test_critical_maps_to_error(self):
        self.assertEqual(log_stream._LEVELS[logging.CRITICAL], "error")


class BridgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tasks_root = Path(self._tmp.name)
        self.emitted: list[dict[str, Any]] = []

    def _bridge(self, **kwargs: Any) -> log_stream.RunLogBridge:
        return log_stream.RunLogBridge(self.emitted.append, tasks_root=self.tasks_root, **kwargs)

    def test_records_become_log_events(self):
        bridge = self._bridge()
        bridge.emit(_record("run started"))
        bridge.emit(_record("bad thing", logging.ERROR))
        self.assertEqual([payload["type"] for payload in self.emitted], [events.KIND_LOG] * 2)
        self.assertEqual(self.emitted[0]["level"], "info")
        self.assertEqual(self.emitted[0]["logger"], "agent.runner")
        self.assertEqual(self.emitted[1]["level"], "error")

    def test_note_run_tees_lines_only_until_close(self):
        bridge = self._bridge()
        bridge.note_run("task-1", "run-1")
        bridge.emit(_record("tee'd this"))
        bridge.close_run()
        bridge.emit(_record("after close"))
        log_file = self.tasks_root / TASKS_DIR / "task-1" / RUNTIME_DIR / RUNS_DIR / "run-1.log"
        text = log_file.read_text(encoding="utf-8")
        self.assertIn("tee'd this", text)
        self.assertNotIn("after close", text)

    def test_a_bridge_without_a_root_only_emits(self):
        bridge = log_stream.RunLogBridge(self.emitted.append)
        bridge.emit(_record("still emits"))
        self.assertEqual(len(self.emitted), 1)
        self.assertIn("still emits", self.emitted[0]["text"])

    def test_it_never_tees_its_own_failures(self):
        bridge = self._bridge()
        bridge.emit(_record("internal", name=log_stream.__name__))
        self.assertEqual(self.emitted, [])

    def test_install_routes_root_logger_records_and_detaches_cleanly(self):
        bridge = log_stream.install(self.emitted.append, tasks_root=self.tasks_root)
        root = logging.getLogger()
        try:
            # WARNING so the root logger's default level does not gate it.
            logging.getLogger("agent.test-bridge").warning("via root")
        finally:
            root.removeHandler(bridge)
            bridge.close_run()
        self.assertEqual([payload["type"] for payload in self.emitted], [events.KIND_LOG])


if __name__ == "__main__":
    unittest.main()