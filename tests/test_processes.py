import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from tools.execution.processes import OwnedProcess, close_process, process_identity, spawn_process, terminate_process_tree


class ProcessTests(unittest.TestCase):
    def test_posix_spawn_uses_new_session(self):
        with mock.patch("tools.execution.processes.os.name", "posix"), \
             mock.patch("tools.execution.processes.subprocess.Popen") as popen:
            process = spawn_process(["/bin/bash", "-c", "echo test"], start_new_session=False)
        self.assertIs(process._process, popen.return_value)
        self.assertTrue(popen.call_args.kwargs["start_new_session"])

    def test_posix_termination_targets_group_after_launcher_exit(self):
        launcher = mock.Mock(pid=4321)
        launcher.poll.return_value = 0
        launcher.stdout.closed = False
        process = OwnedProcess(launcher)
        with mock.patch("tools.execution.processes.os.name", "posix"), \
             mock.patch("tools.execution.processes.signal.SIGKILL", 9, create=True), \
             mock.patch("tools.execution.processes.os.killpg", create=True) as killpg:
            close_process(process)
            close_process(process)
        killpg.assert_called_once_with(4321, 9)
        launcher.wait.assert_called_once_with(timeout=5)
        launcher.stdout.close.assert_called_once()

    def test_real_process_and_pipes(self):
        process = spawn_process([sys.executable, "-c", "print('hello')"], stdout=subprocess.PIPE)
        self.addCleanup(close_process, process)
        self.assertEqual(process.communicate(timeout=5)[0].strip(), b"hello")
        self.assertEqual(process.returncode, 0)

    def test_tree_survives_leader_exit_until_close(self):
        script = "import subprocess,sys; p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);print(p.pid,flush=True)"
        process = spawn_process([sys.executable, "-c", script], stdout=subprocess.PIPE)
        self.addCleanup(close_process, process)
        pid = int(process.stdout.readline())
        process.wait(timeout=5)
        self.assertIsNotNone(process_identity(pid))
        terminate_process_tree(process)
        self._assert_dead(pid)
        close_process(process)
        close_process(process)

    def _assert_dead(self, pid):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if process_identity(pid) is None:
                return
        self.fail(f"descendant {pid} survived")

    @unittest.skipUnless(os.name == "nt", "Windows Job Object ownership")
    def test_abrupt_owner_death_kills_descendant(self):
        child = (
            "import subprocess,sys,time;"
            "process=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);"
            "print(process.pid,flush=True);time.sleep(60)"
        )
        owner_script = (
            "from tools.execution.processes import spawn_process;import sys,subprocess,time;"
            "process=spawn_process([sys.executable,'-c',sys.argv[1]],stdout=subprocess.PIPE);"
            "print(process.stdout.readline().decode().strip(),flush=True);time.sleep(60)"
        )
        owner = subprocess.Popen([sys.executable, "-c", owner_script, child], stdout=subprocess.PIPE)
        try:
            pid = int(owner.stdout.readline())
            self.assertIsNotNone(process_identity(pid))
        finally:
            owner.kill()
            owner.wait(timeout=5)
            owner.stdout.close()
        self._assert_dead(pid)

    @unittest.skipUnless(os.name == "nt", "Windows suspended assignment")
    def test_assignment_failure_never_runs_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "ran"
            script = "from pathlib import Path;import sys;Path(sys.argv[1]).touch()"
            with mock.patch("tools.execution.windows.assign_process", side_effect=OSError("denied")):
                with self.assertRaises(OSError):
                    spawn_process([sys.executable, "-c", script, str(marker)])
            self.assertFalse(marker.exists())

    @unittest.skipUnless(os.name == "nt", "Windows suspended assignment")
    def test_assignment_failure_closes_job_even_if_reaping_fails(self):
        process = mock.Mock()
        process.wait.side_effect = subprocess.TimeoutExpired("child", 5)
        with mock.patch("tools.execution.windows.JobHandle") as job_type, \
             mock.patch("tools.execution.processes.subprocess.Popen", return_value=process), \
             mock.patch("tools.execution.windows.assign_process", side_effect=OSError("denied")):
            with self.assertRaisesRegex(OSError, "denied"):
                spawn_process([sys.executable, "-c", "pass"])
        job_type.return_value.Close.assert_called_once()
        process.kill.assert_called_once()
        process.stdout.close.assert_called_once()