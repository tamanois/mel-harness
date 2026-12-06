"""Tests for the background-job registry. Real short processes, no network."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

from tools.execution.jobs import JobRegistry
from tools.files.paths import PathSandbox


class JobRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.sandbox = PathSandbox(self.root)
        self.registry = JobRegistry(self.root)
        self.addCleanup(self.registry.stop_all)

    def _start(self, command: str) -> str:
        _, cwd = self.sandbox.resolve(".")
        result = self.registry.start(command, "test", ".", cwd)
        return str(result["job_id"])

    def _read_until_done(self, job_id: str, *, timeout: float = 10.0) -> str:
        chunks: list[str] = []
        offset = 0
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = self.registry.read(
                job_id,
                offset,
                1,
                default_timeout=5,
                max_output_chars=10_000,
            )
            chunks.append(str(result["output"]))
            offset = int(result["next_offset"])
            if not result["running"]:
                return "".join(chunks)
        self.fail(f"job {job_id} did not finish within {timeout}s")

    def test_start_then_read_reports_output_and_exit_code(self) -> None:
        job_id = self._start(f"{sys.executable} -c \"print('hello')\"")

        output = self._read_until_done(job_id)
        result = self.registry.read(
            job_id, 0, 0, default_timeout=5, max_output_chars=10_000
        )

        self.assertEqual(output, "hello\n")
        self.assertFalse(result["running"])
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["next_offset"], len("hello\n"))

    def test_read_does_not_repeat_old_output(self) -> None:
        job_id = self._start(
            f"{sys.executable} -c \"print('first'); import time; time.sleep(0.3); print('second')\""
        )

        first = self.registry.read(
            job_id, 0, 5, default_timeout=5, max_output_chars=100
        )
        second = self.registry.read(
            job_id,
            int(first["next_offset"]),
            5,
            default_timeout=5,
            max_output_chars=100,
        )

        joined = str(first["output"]) + str(second["output"])
        self.assertIn("first", joined)
        self.assertIn("second", joined)
        self.assertGreaterEqual(int(second["next_offset"]), int(first["next_offset"]))

    def test_log_cap_reports_dropped_bytes(self) -> None:
        registry = JobRegistry(self.root, max_log_bytes=5)
        self.addCleanup(registry.stop_all)
        _, cwd = self.sandbox.resolve(".")
        job_id = str(
            registry.start(f"{sys.executable} -c \"print('abcdefghij')\"", "test", ".", cwd)[
                "job_id"
            ]
        )

        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            result = registry.read(
                job_id, 0, 1, default_timeout=5, max_output_chars=10_000
            )
            if not result["running"]:
                break
        else:
            self.fail("job did not finish")

        self.assertEqual(result["output"], "ghij\n")
        self.assertEqual(result["dropped"], 6)
        self.assertEqual(result["next_offset"], 11)

    def test_stop_kills_grandchildren(self) -> None:
        job_id = self._start("sleep 30 & wait")
        pid = int(self.registry._jobs[job_id].process.pid)  # noqa: SLF001

        result = self.registry.stop(job_id, force=True)

        self.assertTrue(result["stopped"])
        self.assertFalse(result["running"])
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                os.killpg(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.05)
        self.fail("process group survived stop_command")

    def test_stop_all_kills_running_jobs(self) -> None:
        job_id = self._start("sleep 30")
        process = self.registry._jobs[job_id].process  # noqa: SLF001

        self.registry.stop_all()

        self.assertFalse(self.registry._jobs)  # noqa: SLF001
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and process.poll() is None:
            time.sleep(0.05)
        self.assertIsNotNone(process.poll())

    def test_unknown_job_id_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.registry.read("nope", 0, 0, default_timeout=5, max_output_chars=100)
        with self.assertRaises(ValueError):
            self.registry.stop("nope")

    def test_cleanup_stale_kills_a_recorded_job(self) -> None:
        job_id = self._start("sleep 30")
        process = self.registry._jobs[job_id].process  # noqa: SLF001

        second = JobRegistry(self.root)
        second.cleanup_stale()

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if process.poll() is not None:
                break
            time.sleep(0.05)
        self.assertIsNotNone(process.poll(), "stale cleanup did not kill the job")


if __name__ == "__main__":
    unittest.main()
