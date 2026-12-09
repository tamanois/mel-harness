"""Run banner tests: every run in a shared daily log file is bracketed (no network)."""

from __future__ import annotations

import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import run_log


class RunLogTests(unittest.TestCase):
    def test_header_and_footer_share_the_run_id_and_show_the_prompt(self) -> None:
        logger = logging.getLogger("test.run_log.banner")
        with self.assertLogs(logger, level="INFO") as logs:
            banner = run_log.start_run(
                logger,
                label="agent goal",
                prompt="find five promising stocks",
                fields={"model": "openai/test", "max_agent_loop": 200},
            )
            run_log.finish_run(
                logger,
                banner,
                status="completed",
                fields={"iterations": 3, "tool_calls": 4},
            )

        text = "\n".join(logs.output)
        self.assertEqual(text.count(banner.run_id), 2)
        self.assertIn("label=agent goal", text)
        self.assertIn("prompt: find five promising stocks", text)
        self.assertIn("model=openai/test max_agent_loop=200", text)
        self.assertIn("status=completed", text)
        self.assertIn("elapsed=", text)
        self.assertIn("iterations=3 tool_calls=4", text)

    def test_each_run_gets_a_unique_short_id(self) -> None:
        logger = logging.getLogger("test.run_log.ids")
        with self.assertLogs(logger, level="INFO"):
            first = run_log.start_run(logger, label="first")
            second = run_log.start_run(logger, label="second")

        self.assertEqual(len(first.run_id), 6)
        self.assertNotEqual(first.run_id, second.run_id)

    def test_elapsed_ms_is_non_negative(self) -> None:
        logger = logging.getLogger("test.run_log.elapsed")
        with self.assertLogs(logger, level="INFO"):
            banner = run_log.start_run(logger, label="timed")
        self.assertGreaterEqual(run_log.elapsed_ms(banner), 0.0)


class RunRecordTests(unittest.TestCase):
    """The per-invocation record survives the log file and names the run and its phases."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        # Any record left active by a failing assertion would leak into the next test.
        self.addCleanup(lambda: run_log.finish_record(None, status="aborted"))

    def test_start_record_is_running_and_finish_sets_the_status(self) -> None:
        record = run_log.start_record(
            self.directory, task_id="t1", label="agent", prompt="find stocks"
        )

        data = json.loads(record.path.read_text(encoding="utf-8"))
        self.assertEqual(data["run_id"], record.run_id)
        self.assertEqual(data["task_id"], "t1")
        self.assertEqual(data["prompt"], "find stocks")
        self.assertEqual(data["status"], "running")
        self.assertEqual(data["phases"], [])

        run_log.finish_record(record, status="completed", fields={"plan_file": "p.md"})

        data = json.loads(record.path.read_text(encoding="utf-8"))
        self.assertEqual(data["status"], "completed")
        self.assertEqual(data["fields"]["plan_file"], "p.md")
        self.assertIsNotNone(data["elapsed_ms"])
        self.assertTrue(data["finished_at"])

    def test_banners_share_the_active_record_id_and_append_a_phase(self) -> None:
        record = run_log.start_record(self.directory, task_id="t1", label="agent")
        logger = logging.getLogger("test.run_log.record")

        with self.assertLogs(logger, level="INFO"):
            banner = run_log.start_run(logger, label="goal", prompt="go")
            self.assertEqual(banner.run_id, record.run_id)
            run_log.finish_run(
                logger, banner, status="completed", fields={"iterations": 2}
            )

        data = json.loads(record.path.read_text(encoding="utf-8"))
        self.assertEqual(len(data["phases"]), 1)
        self.assertEqual(data["phases"][0]["name"], "goal")
        self.assertEqual(data["phases"][0]["status"], "completed")
        self.assertEqual(data["phases"][0]["fields"]["iterations"], 2)
        run_log.finish_record(record, status="completed")

    def test_latest_record_reports_a_dead_running_record_as_aborted(self) -> None:
        record = run_log.start_record(self.directory, task_id="t1", label="agent")

        latest = run_log.latest_record(self.directory)

        assert latest is not None
        self.assertEqual(latest["run_id"], record.run_id)
        self.assertEqual(latest["status"], "aborted")
        run_log.finish_record(record, status="completed")

    def test_latest_record_is_none_without_a_directory(self) -> None:
        self.assertIsNone(run_log.latest_record(self.directory / "missing"))
        self.assertIsNone(run_log.read_record(self.directory / "missing.json"))

    def test_failed_replace_keeps_record_and_cleans_temporary(self) -> None:
        record = run_log.start_record(self.directory, run_id="abc")
        original = record.path.read_bytes()
        with mock.patch("tools.files.operations.os.replace", side_effect=OSError("sharing violation")):
            run_log.finish_record(record, status="completed")
        self.assertEqual(record.path.read_bytes(), original)
        self.assertEqual(list(self.directory.glob("*.tmp")), [])

    def test_record_rejects_unsafe_run_ids(self) -> None:
        for run_id in ("../escape", r"..\escape", "NUL", "name.", "name ", "C:relative"):
            with self.subTest(run_id=run_id), self.assertRaises(ValueError):
                run_log.start_record(self.directory, run_id=run_id)


if __name__ == "__main__":
    unittest.main()
