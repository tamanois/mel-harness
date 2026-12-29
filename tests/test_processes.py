"""Tests for the cross-platform process layer: ownership, pipe waits and launcher parsing."""

from __future__ import annotations

import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

from core import pipes, processes
from tests import support


def _wait_until(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


class SpawnTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = support.temp_dir()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _spawn_tree(self) -> tuple[processes.OwnedProcess, int]:
        """A python parent that starts a sleeping grandchild and reports its pid."""
        script = self.root / "tree.py"
        pid_file = self.root / "child.pid"
        script.write_text(
            "import subprocess, sys, time, pathlib\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "pathlib.Path(sys.argv[1]).write_text(str(child.pid))\n"
            "time.sleep(60)\n",
            encoding="utf-8",
        )
        process = processes.spawn(
            [sys.executable, str(script), str(pid_file)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.addCleanup(processes.release, process)
        self.addCleanup(processes.kill_tree, process)
        self.assertTrue(_wait_until(pid_file.exists), "the grandchild never started")
        time.sleep(0.2)
        return process, int(pid_file.read_text(encoding="utf-8"))

    def test_kill_tree_ends_the_leader_and_its_descendants(self) -> None:
        process, grandchild = self._spawn_tree()
        self.assertTrue(support.pid_alive(grandchild))

        processes.kill_tree(process)

        self.assertTrue(_wait_until(lambda: process.poll() is not None))
        self.assertTrue(_wait_until(lambda: not support.pid_alive(grandchild)))

    def test_terminate_stops_a_tree_that_ignores_nothing(self) -> None:
        process, grandchild = self._spawn_tree()

        processes.terminate(process, grace=5, reap=5)

        self.assertIsNotNone(process.poll())
        self.assertTrue(_wait_until(lambda: not support.pid_alive(grandchild)))

    @unittest.skipUnless(support.IS_WINDOWS, "Windows job objects")
    def test_release_kills_a_descendant_that_outlived_its_launcher(self) -> None:
        script = self.root / "detach.py"
        pid_file = self.root / "detached.pid"
        script.write_text(
            "import subprocess, sys, pathlib\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "pathlib.Path(sys.argv[1]).write_text(str(child.pid))\n",
            encoding="utf-8",
        )
        process = processes.spawn(
            [sys.executable, str(script), str(pid_file)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        process.wait(timeout=10)
        self.assertTrue(_wait_until(pid_file.exists))
        orphan = int(pid_file.read_text(encoding="utf-8"))
        self.assertTrue(support.pid_alive(orphan), "the descendant should outlive its launcher")

        process.release()

        self.assertTrue(_wait_until(lambda: not support.pid_alive(orphan)))

    @unittest.skipUnless(support.IS_WINDOWS, "Windows job objects")
    def test_a_windows_child_is_contained_before_it_runs(self) -> None:
        with mock.patch("core.winproc.Job.assign_and_resume") as assign:
            process = processes.spawn(
                [sys.executable, "-c", "pass"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self.addCleanup(process.wait)
            self.addCleanup(process.kill)
        assign.assert_called_once_with(process.pid)

    @unittest.skipIf(support.IS_WINDOWS, "POSIX sessions")
    def test_posix_children_start_in_their_own_session(self) -> None:
        with mock.patch.object(processes.subprocess, "Popen") as popen:
            processes.spawn(["true"])

        self.assertTrue(popen.call_args.kwargs["start_new_session"])

    def test_a_shell_string_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            processes.spawn(["echo"], shell=True)

    @unittest.skipIf(support.IS_WINDOWS, "POSIX signals")
    def test_terminate_escalates_when_sigterm_is_ignored(self) -> None:
        script = self.root / "stubborn.py"
        ready = self.root / "ready.txt"
        script.write_text(
            "import signal, sys, time, pathlib\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "pathlib.Path(sys.argv[1]).write_text('1')\n"
            "time.sleep(60)\n",
            encoding="utf-8",
        )
        process = processes.spawn(
            [sys.executable, str(script), str(ready)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.addCleanup(processes.kill_tree, process)
        self.assertTrue(_wait_until(ready.exists))

        processes.terminate(process, grace=0.5, reap=5)

        self.assertEqual(process.poll(), -signal.SIGKILL)

    @unittest.skipIf(support.IS_WINDOWS, "POSIX process groups")
    def test_a_process_without_a_pid_falls_back_to_a_single_terminate(self) -> None:
        class _Bare:
            terminated = False

            def terminate(self) -> None:
                self.terminated = True

            def wait(self, timeout: float | None = None) -> int:
                return 0

        bare = _Bare()
        processes.terminate(bare, grace=0.1, reap=0.1)

        self.assertTrue(bare.terminated)


class SplitCommandTests(unittest.TestCase):
    @unittest.skipIf(support.IS_WINDOWS, "POSIX quoting")
    def test_posix_uses_shlex_and_leaves_env_words_alone(self) -> None:
        argv, environment = processes.split_command("env FOO=1 'a b' c")

        self.assertEqual(argv, ["env", "FOO=1", "a b", "c"])
        self.assertEqual(environment, {})

    @unittest.skipUnless(support.IS_WINDOWS, "Windows quoting")
    def test_windows_keeps_backslashes_and_quoted_paths(self) -> None:
        argv, environment = processes.split_command(r'"C:\Program Files\tool\tool.exe" --flag x\y')

        self.assertEqual(argv, [r"C:\Program Files\tool\tool.exe", "--flag", r"x\y"])
        self.assertEqual(environment, {})

    @unittest.skipUnless(support.IS_WINDOWS, "Windows has no env program")
    def test_windows_turns_an_env_prefix_into_environment_variables(self) -> None:
        argv, environment = processes.split_command("env A=1 B=two cmd /c echo hi")

        self.assertEqual(environment, {"A": "1", "B": "two"})
        self.assertTrue(argv[0].lower().endswith("cmd.exe") or argv[0].lower() == "cmd")
        self.assertEqual(argv[1:], ["/c", "echo", "hi"])

    @unittest.skipUnless(support.IS_WINDOWS, "Windows PATHEXT")
    def test_windows_resolves_the_launcher_through_pathext(self) -> None:
        argv, _ = processes.split_command("cmd /c exit 0")

        self.assertTrue(Path(argv[0]).is_absolute())

    @unittest.skipUnless(support.IS_WINDOWS, "Windows quoting")
    def test_windows_assignments_only_leave_nothing_to_run(self) -> None:
        self.assertEqual(processes.split_command("FOO=bar env BAZ=1")[0], [])


class WaitReadableTests(unittest.TestCase):
    def _child(self, code: str) -> subprocess.Popen:
        process = subprocess.Popen(
            [sys.executable, "-u", "-c", code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.stdin.close)
        return process

    def test_a_silent_pipe_times_out_and_a_written_one_is_ready(self) -> None:
        process = self._child(
            "import sys, time; sys.stdin.readline(); "
            "sys.stdout.buffer.write(b'hi\\n'); sys.stdout.buffer.flush(); time.sleep(30)"
        )

        started = time.monotonic()
        self.assertFalse(pipes.wait_readable(process.stdout, 0.3))
        self.assertGreaterEqual(time.monotonic() - started, 0.25)

        process.stdin.write(b"go\n")
        process.stdin.flush()
        self.assertTrue(pipes.wait_readable(process.stdout, 10))
        self.assertEqual(process.stdout.read(3), b"hi\n")

    def test_end_of_stream_counts_as_readable(self) -> None:
        process = self._child("pass")
        process.wait(timeout=10)

        self.assertTrue(pipes.wait_readable(process.stdout, 5))
        self.assertEqual(process.stdout.read(10), b"")

    def test_a_zero_timeout_polls_once(self) -> None:
        process = self._child("import time; time.sleep(30)")

        self.assertFalse(pipes.wait_readable(process.stdout, 0))


class ShellCommandWiringTests(unittest.TestCase):
    """``kill_tree`` and ``release`` tolerate things that are not owned processes."""

    def test_release_ignores_a_plain_popen(self) -> None:
        process = mock.Mock()

        processes.release(process)

        process.release.assert_not_called()

    def test_kill_group_is_a_noop_on_windows(self) -> None:
        with mock.patch.object(processes, "IS_WINDOWS", True), \
                mock.patch.object(processes.os, "killpg", create=True) as killpg:
            processes.kill_group(1234)

        killpg.assert_not_called()


if __name__ == "__main__":
    unittest.main()
