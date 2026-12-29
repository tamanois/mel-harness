"""Tests for the background-job registry. Real short processes, no network."""

from __future__ import annotations

import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from tests import support
from tools.execution.jobs import JobRegistry, _pid_matches
from tools.files.paths import PathSandbox
from core.cancel import CancelScope


def _print(*chunks: str, pause: float = 0.0) -> str:
    """A portable command that writes each chunk (with a newline), optionally pausing between."""
    steps = []
    for index, chunk in enumerate(chunks):
        if index and pause:
            steps.append(f"time.sleep({pause})")
        steps.append(f"w.write(b'{chunk}\\n'); w.flush()")
    return support.python_command(
        "import sys, time; w = sys.stdout.buffer; " + "; ".join(steps)
    )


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
        job_id = self._start(_print("hello"))

        output = self._read_until_done(job_id)
        result = self.registry.read(
            job_id, 0, 0, default_timeout=5, max_output_chars=10_000
        )

        self.assertEqual(output, "hello\n")
        self.assertFalse(result["running"])
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["next_offset"], len("hello\n"))

    def test_read_does_not_repeat_old_output(self) -> None:
        job_id = self._start(_print("first", "second", pause=0.3))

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
        job_id = str(registry.start(_print("abcdefghij"), "test", ".", cwd)["job_id"])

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
        script = self.root / "spawn_grandchild.py"
        pid_file = self.root / "grandchild.pid"
        script.write_text(
            "import subprocess, sys, time, pathlib\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "pathlib.Path(sys.argv[1]).write_text(str(child.pid))\n"
            "time.sleep(60)\n",
            encoding="utf-8",
        )
        job_id = self._start(support.python_script_command(script, pid_file))
        deadline = time.monotonic() + 10
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(pid_file.exists(), "the grandchild never started")
        time.sleep(0.2)
        grandchild = int(pid_file.read_text(encoding="utf-8"))
        self.assertTrue(support.pid_alive(grandchild))

        result = self.registry.stop(job_id, force=True)

        self.assertTrue(result["stopped"])
        self.assertFalse(result["running"])
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and support.pid_alive(grandchild):
            time.sleep(0.05)
        self.assertFalse(support.pid_alive(grandchild), "the grandchild survived stop")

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

    @unittest.skipIf(support.IS_WINDOWS, "Windows job objects need no stale sweep")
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

    @unittest.skipUnless(support.IS_WINDOWS, "Windows job objects")
    def test_cleanup_stale_only_removes_records_on_windows(self) -> None:
        job_id = self._start("sleep 30")
        process = self.registry._jobs[job_id].process  # noqa: SLF001

        JobRegistry(self.root).cleanup_stale()

        self.assertIsNone(process.poll(), "a live job of this owner must not be killed")

    def test_a_run_stop_cancels_the_registry_jobs(self) -> None:
        scope = CancelScope()
        registry = JobRegistry(self.root, cancel=scope)
        self.addCleanup(registry.stop_all)
        _, cwd = self.sandbox.resolve(".")
        job_id = str(registry.start("sleep 30", "test", ".", cwd)["job_id"])
        process = registry._jobs[job_id].process  # noqa: SLF001

        scope.cancel()

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and process.poll() is None:
            time.sleep(0.05)
        self.assertIsNotNone(process.poll(), "cancel did not kill the background job")

    def test_a_finished_job_unregisters_its_kill(self) -> None:
        scope = CancelScope()
        registry = JobRegistry(self.root, cancel=scope)
        _, cwd = self.sandbox.resolve(".")
        job_id = str(registry.start("exit 0", "test", ".", cwd)["job_id"])
        process = registry._jobs[job_id].process  # noqa: SLF001
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and process.poll() is None:
            time.sleep(0.05)

        registry.read(job_id, 0, 0, default_timeout=5, max_output_chars=100)

        self.assertIsNone(registry._jobs[job_id].unregister)  # noqa: SLF001

    @unittest.skipIf(support.IS_WINDOWS, "reads /proc")
    def test_pid_matches_survives_bash_exec_ing_the_command(self) -> None:
        process = subprocess.Popen(["/bin/bash", "-c", "sleep 30"])

        def stop() -> None:
            if process.poll() is None:
                process.kill()
            process.wait()

        self.addCleanup(stop)
        # bash -c execs the last simple command, so the cmdline becomes sleep + 30.
        time.sleep(0.1)

        self.assertTrue(_pid_matches(process.pid, "sleep 30"))
        self.assertFalse(_pid_matches(process.pid, "sleep 31"))


if __name__ == "__main__":
    unittest.main()
