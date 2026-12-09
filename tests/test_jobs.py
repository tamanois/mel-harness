"""Tests for the background-job registry. Real short processes, no network."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from tools.execution import jobs as jobs_module
from tools.execution.jobs import JOBS_DIR, JobRegistry
from tools.execution.processes import process_identity
from tools.execution.shell import ShellSpec, resolve_shell
from tools.files.paths import PathSandbox


def _python(code: str, shell: ShellSpec | None = None) -> str:
    selected = shell or resolve_shell()
    arguments = [sys.executable, "-u", "-c", code]
    if selected.dialect == "powershell":
        return "& " + " ".join("'" + argument.replace("'", "''") + "'" for argument in arguments)
    return " ".join(shlex.quote(argument) for argument in arguments)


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

    def _read_until_done(self, job_id: str, *, timeout: float = 10.0, offset: int = 0) -> str:
        chunks: list[str] = []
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
            if not result["running"] and not result["has_more"]:
                return "".join(chunks)
        self.fail(f"job {job_id} did not finish within {timeout}s")

    def test_start_then_read_reports_output_and_exit_code(self) -> None:
        job_id = self._start(_python("print('hello')"))

        output = self._read_until_done(job_id)
        result = self.registry.read(
            job_id, 0, 0, default_timeout=5, max_output_chars=10_000
        )

        expected = "hello" + os.linesep
        self.assertIn(expected, output)
        self.assertFalse(result["running"])
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["next_offset"], len(output.encode()))

    def test_read_does_not_repeat_old_output(self) -> None:
        job_id = self._start(
            _python("print('first'); print('second')")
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
        joined += self._read_until_done(job_id, offset=int(second["next_offset"]))
        self.assertIn("first", joined)
        self.assertIn("second", joined)
        self.assertGreaterEqual(int(second["next_offset"]), int(first["next_offset"]))

    def test_log_cap_reports_dropped_bytes(self) -> None:
        registry = JobRegistry(self.root, max_log_bytes=5, shell=ShellSpec(sys.executable, "bash"))
        self.addCleanup(registry.stop_all)
        _, cwd = self.sandbox.resolve(".")
        job_id = str(
            registry.start("import os; os.write(1, b'abcdefghij\\n')", "test", ".", cwd)[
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
        self._check_descendants(leader_exits=False, stop_all=False)

    def test_stop_closes_descendants_after_leader_exit(self) -> None:
        self._check_descendants(leader_exits=True, stop_all=False)

    def test_stop_all_closes_descendants_after_leader_exit(self) -> None:
        self._check_descendants(leader_exits=True, stop_all=True)

    def _wait_for(self, predicate, message: str, timeout: float = 10) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            threading.Event().wait(0.02)
        self.fail(message)

    def _check_descendants(self, *, leader_exits: bool, stop_all: bool) -> None:
        child_code = "import threading; threading.Event().wait()"
        code = (
            "import subprocess, sys, pathlib, threading; "
            f"child = subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
            "pathlib.Path('child.pid').write_text(str(child.pid)); "
            + ("" if leader_exits else "threading.Event().wait()")
        )
        job_id = self._start(_python(code))
        job = self.registry._jobs[job_id]
        marker = self.root / "child.pid"
        self._wait_for(lambda: marker.exists() and bool(marker.read_text()), "child did not start")
        child_pid = int(marker.read_text())
        self.assertIsNotNone(process_identity(child_pid))
        if leader_exits:
            self._wait_for(lambda: job.process.poll() is not None, "launcher did not exit")
        if stop_all:
            self.registry.stop_all()
        else:
            result = self.registry.stop(job_id, force=True)
            self.assertTrue(result["stopped"])
            self.assertFalse(result["running"])
            self.registry.stop(job_id)
        self._wait_for(lambda: process_identity(child_pid) is None, "descendant survived stop")
        self.assertFalse(job.writer.is_alive())
        self.assertTrue(job.process.stdout.closed)

    def test_stop_all_kills_running_jobs(self) -> None:
        job_id = self._start(_python("import threading; threading.Event().wait()"))
        process = self.registry._jobs[job_id].process  # noqa: SLF001

        self.registry.stop_all()

        self.assertFalse(self.registry._jobs)  # noqa: SLF001
        self.assertIsNotNone(process.poll())

    def test_unknown_job_id_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.registry.read("nope", 0, 0, default_timeout=5, max_output_chars=100)
        with self.assertRaises(ValueError):
            self.registry.stop("nope")

    def test_cleanup_stale_preserves_a_live_owner_job(self) -> None:
        job_id = self._start(_python("import threading; threading.Event().wait()"))
        process = self.registry._jobs[job_id].process  # noqa: SLF001

        second = JobRegistry(self.root)
        second.cleanup_stale()

        self.assertIsNone(process.poll(), "cleanup killed a live owner's job")
        self.assertTrue(self.registry._jobs[job_id].directory.is_dir())

    def test_shell_spec_is_used_without_re_resolving(self) -> None:
        shell = resolve_shell()
        registry = JobRegistry(self.root, shell=shell)
        self.addCleanup(registry.stop_all)
        self.assertIs(registry.shell, shell)
        result = registry.start(_python("print('selected')", shell), "test", ".", self.root)
        job = registry._jobs[result["job_id"]]
        self.assertEqual(job.process.args, shell.argv(job.command))

    def test_log_is_bounded_without_reads_and_offsets_remain_logical(self) -> None:
        registry = JobRegistry(self.root, max_log_bytes=1024, shell=ShellSpec(sys.executable, "bash"))
        self.addCleanup(registry.stop_all)
        code = "import os; [os.write(1, b'0123456789' * 1000) for unused in range(100)]"
        job_id = registry.start(code, "test", ".", self.root)["job_id"]
        job = registry._jobs[job_id]
        self._wait_for(lambda: job.drained, "writer did not drain")
        self.assertEqual(job.log_path.stat().st_size, 1024)
        self.assertEqual(job.written, 1_000_000)
        first = registry.read(job_id, 0, 0, default_timeout=5, max_output_chars=100)
        self.assertEqual(first["dropped"], 1_000_000 - 1024)
        self.assertEqual(first["next_offset"], first["dropped"] + 100)
        self.assertTrue(first["has_more"])
        self.assertTrue(first["truncated"])
        second = registry.read(job_id, first["next_offset"], 0, default_timeout=5, max_output_chars=0)
        self.assertEqual(second["dropped"], 0)
        self.assertEqual(second["next_offset"], 1_000_000)
        self.assertFalse(second["has_more"])
        tail = (b'0123456789' * 103)[-1024:]
        self.assertEqual((first["output"] + second["output"]).encode(), tail)

    def test_raw_crlf_and_unicode_offsets_are_bytes(self) -> None:
        registry = JobRegistry(self.root, shell=ShellSpec(sys.executable, "bash"))
        self.addCleanup(registry.stop_all)
        code = "import os; os.write(1, bytes([195, 169, 13, 10]))"
        job_id = registry.start(code, "test", ".", self.root)["job_id"]
        self._wait_for(lambda: registry._jobs[job_id].drained, "writer did not drain")
        result = registry.read(job_id, 0, 0, default_timeout=5, max_output_chars=2)
        self.assertEqual(result["output"], "\u00e9")
        self.assertEqual(result["next_offset"], 2)
        result = registry.read(job_id, 2, 0, default_timeout=5, max_output_chars=2)
        self.assertEqual(result["output"], "\r\n")
        self.assertEqual(result["next_offset"], 4)

    def test_metadata_failure_closes_spawned_process_and_writer(self) -> None:
        original = Path.write_text
        spawned = []
        spawn = jobs_module.spawn_process

        def capture(*args, **kwargs):
            process = spawn(*args, **kwargs)
            spawned.append(process)
            return process

        def fail(path, *args, **kwargs):
            if path.name == "pid":
                raise OSError("metadata failed")
            return original(path, *args, **kwargs)

        with mock.patch.object(jobs_module, "spawn_process", side_effect=capture), mock.patch.object(Path, "write_text", fail):
            with self.assertRaisesRegex(ValueError, "metadata failed"):
                self._start(_python("import threading; threading.Event().wait()"))
        self.assertEqual(len(spawned), 1)
        self.assertIsNotNone(spawned[0].poll())
        self.assertTrue(spawned[0].stdout.closed)
        self.assertFalse(self.registry._jobs)
        self.assertEqual(list((self.root / JOBS_DIR).iterdir()), [])

    def test_spawn_failure_removes_partial_metadata(self) -> None:
        with mock.patch.object(jobs_module, "spawn_process", side_effect=OSError("launch failed")):
            with self.assertRaisesRegex(ValueError, "launch failed"):
                self._start("unused")
        self.assertEqual(list((self.root / JOBS_DIR).iterdir()), [])

    def _stale_record(self, *, child_birth="child-birth") -> Path:
        directory = self.root / JOBS_DIR / "stale"
        directory.mkdir()
        (directory / "metadata.json").write_text(json.dumps({
            "owner_pid": 123456, "owner_birth": "owner-birth",
            "child_pid": 234567, "child_birth": child_birth,
        }))
        (directory / "command").write_text("recorded command")
        return directory

    def test_stale_cleanup_never_signals_reused_child_pid(self) -> None:
        directory = self._stale_record()
        with mock.patch.object(jobs_module, "process_identity", side_effect=lambda pid: None if pid == 123456 else "reused"), mock.patch.object(jobs_module, "_pid_alive", return_value=False), mock.patch.object(jobs_module.os, "killpg", create=True) as kill:
            self.registry.cleanup_stale()
        kill.assert_not_called()
        self.assertFalse(directory.exists())

    def test_stale_cleanup_preserves_unverifiable_live_owner(self) -> None:
        directory = self._stale_record()
        with mock.patch.object(jobs_module, "process_identity", return_value=None), mock.patch.object(jobs_module, "_pid_alive", return_value=True):
            self.registry.cleanup_stale()
        self.assertTrue(directory.exists())

    def test_stale_cleanup_signals_only_verified_linux_child(self) -> None:
        directory = self._stale_record()
        with mock.patch.object(jobs_module.os, "name", "posix"), mock.patch.object(jobs_module, "process_identity", side_effect=lambda pid: None if pid == 123456 else "child-birth"), mock.patch.object(jobs_module, "_pid_alive", return_value=False), mock.patch.object(jobs_module.os, "getpgid", return_value=234567, create=True), mock.patch.object(jobs_module.os, "killpg", create=True) as kill, mock.patch.object(jobs_module.signal, "SIGKILL", 9, create=True):
            self.registry.cleanup_stale()
        kill.assert_called_once_with(234567, 9)
        self.assertFalse(directory.exists())

    def test_legacy_records_are_not_claimed_by_second_registry(self) -> None:
        directory = self.root / JOBS_DIR / "legacy"
        directory.mkdir()
        (directory / "pid").write_text(str(os.getpid()))
        self.registry.cleanup_stale()
        self.assertTrue(directory.exists())

    def test_owner_death_cleanup(self) -> None:
        command = _python("import threading; threading.Event().wait()")
        code = (
            "import os; from pathlib import Path; from tools.execution.jobs import JobRegistry; "
            f"registry = JobRegistry({str(self.root)!r}); "
            f"registry.start({command!r}, 'test', '.', Path({str(self.root)!r})); "
            "os._exit(0)"
        )
        owner = subprocess.Popen([sys.executable, "-c", code], cwd=str(Path(__file__).resolve().parents[1]))
        self.addCleanup(lambda: owner.kill() if owner.poll() is None else None)
        self.assertEqual(owner.wait(timeout=15), 0)
        directory = next((self.root / JOBS_DIR).iterdir())
        metadata = json.loads((directory / "metadata.json").read_text())
        child_pid = metadata["child_pid"]
        self.registry.cleanup_stale()
        self._wait_for(lambda: process_identity(child_pid) is None, "stale child survived")
        self.assertFalse(directory.exists())

    def test_invalid_offsets_and_waits(self) -> None:
        job_id = self._start(_python("print('done')"))
        for offset, wait in [(-1, 0), (0, -1)]:
            with self.assertRaises(ValueError):
                self.registry.read(job_id, offset, wait, default_timeout=5, max_output_chars=100)

    def test_nonzero_exit_and_stderr_are_preserved(self) -> None:
        job_id = self._start(_python("import sys; print('failed', file=sys.stderr); sys.exit(7)"))
        output = self._read_until_done(job_id)
        self.assertIn("failed", output)
        result = self.registry.read(job_id, 0, 0, default_timeout=5, max_output_chars=0)
        self.assertEqual(result["exit_code"], 7)

    def test_stop_all_closes_other_jobs_after_one_failure(self) -> None:
        first_id = self._start(_python("import threading; threading.Event().wait()"))
        second_id = self._start(_python("import threading; threading.Event().wait()"))
        first = self.registry._jobs[first_id]
        second = self.registry._jobs[second_id]
        close = self.registry._close

        def fail(job, *, force):
            if job is first:
                raise ValueError("close failed")
            return close(job, force=force)

        with mock.patch.object(self.registry, "_close", side_effect=fail):
            with self.assertRaisesRegex(ValueError, "close failed"):
                self.registry.stop_all()
        self.assertIsNotNone(second.process.poll())
        self.assertFalse(second.writer.is_alive())
        self.assertIn(first_id, self.registry._jobs)
        self.registry.stop_all()

    def test_stale_cleanup_does_not_signal_nonleader(self) -> None:
        directory = self._stale_record()
        with mock.patch.object(jobs_module.os, "name", "posix"), mock.patch.object(jobs_module, "process_identity", side_effect=lambda pid: None if pid == 123456 else "child-birth"), mock.patch.object(jobs_module, "_pid_alive", return_value=False), mock.patch.object(jobs_module.os, "getpgid", return_value=345678, create=True), mock.patch.object(jobs_module.os, "killpg", create=True) as kill:
            self.registry.cleanup_stale()
        kill.assert_not_called()
        self.assertFalse(directory.exists())


if __name__ == "__main__":
    unittest.main()
